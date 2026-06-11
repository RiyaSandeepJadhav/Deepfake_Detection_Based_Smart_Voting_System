from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import (
    Flask,
    flash,
    has_request_context,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from models.deepfake_model import detect_image_fake, get_detector_status
from models.face_verification import evaluate_liveness, verify_face_match

try:
    import face_recognition
except Exception:  # pragma: no cover
    face_recognition = None

BASE = Path(__file__).resolve().parent
DEFAULT_DB = BASE / "database.db"
UPLOADS_DIR = BASE / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "svg"}
ELECTION_STATES = {"NOT_STARTED", "OPEN", "CLOSED"}

CHALLENGE_OPTIONS: list[tuple[str, str]] = []


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv("FLASK_SECRET_KEY", "change-this-secret-key"),
    DATABASE=os.getenv("VOTING_DB_PATH", str(DEFAULT_DB)),
    UPLOAD_FOLDER=str(UPLOADS_DIR),
    DEMO_RESET_ON_STARTUP=env_bool("DEMO_RESET_ON_STARTUP", False),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE=os.getenv("SESSION_COOKIE_SAMESITE", "Lax"),
    SESSION_COOKIE_SECURE=env_bool("SESSION_COOKIE_SECURE", False),
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=int(os.getenv("SESSION_TTL_MINUTES", "45"))),
    CSRF_ENABLED=env_bool("CSRF_ENABLED", True),
    CHALLENGE_TTL_SECONDS=int(os.getenv("CHALLENGE_TTL_SECONDS", "25")),
    DEEPFAKE_BLOCK_THRESHOLD=float(os.getenv("DEEPFAKE_BLOCK_THRESHOLD", "0.58")),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(app.config["DATABASE"])
    c.row_factory = sqlite3.Row
    return c


def csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = uuid.uuid4().hex
        session["_csrf_token"] = token
    return str(token)


@app.before_request
def csrf_protect():
    if not app.config.get("CSRF_ENABLED", True):
        return None

    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None

    expected = session.get("_csrf_token") or ""
    provided = (
        request.headers.get("X-CSRFToken")
        or request.headers.get("X-CSRF-Token")
        or request.form.get("csrf_token")
        or (request.get_json(silent=True) or {}).get("csrf_token")
        or ""
    )

    if not expected or not provided or expected != provided:
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "message": "Security token missing or invalid."}), 403
        flash("Security token missing or invalid. Please retry.", "danger")
        return redirect(request.referrer or url_for("index"))

    return None


@app.context_processor
def inject_globals():
    return {
        "csrf_token": csrf_token(),
        "is_admin_logged_in": bool(session.get("admin_logged_in")),
        "election_state": get_election_state(),
    }

def allowed_file(filename: str) -> bool:
    if not filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_EXTENSIONS


def save_upload(file_storage, prefix: str) -> str | None:
    if not file_storage or not getattr(file_storage, "filename", ""):
        return None
    filename = secure_filename(file_storage.filename)
    if not allowed_file(filename):
        return None

    ext = filename.rsplit(".", 1)[-1].lower()
    out_name = f"{prefix}_{uuid.uuid4().hex[:12]}.{ext}"
    out_path = UPLOADS_DIR / out_name
    file_storage.save(out_path)
    return f"uploads/{out_name}"


def public_photo_url(photo_path: str | None) -> str:
    if not photo_path:
        return url_for("static", filename="images/candidate_default.svg")

    path = str(photo_path).replace("\\", "/")
    if path.startswith("static/"):
        return url_for("static", filename=path.replace("static/", "", 1))

    if path.startswith("uploads/"):
        return url_for("uploaded_file", filename=path.replace("uploads/", "", 1))

    return url_for("uploaded_file", filename=Path(path).name)


def absolute_photo_path(photo_path: str | None) -> str:
    if not photo_path:
        return ""

    path = str(photo_path).replace("\\", "/")
    if path.startswith("static/"):
        p = BASE / path
        return str(p) if p.exists() else ""

    if path.startswith("uploads/"):
        p = BASE / path
        return str(p) if p.exists() else ""

    p = UPLOADS_DIR / Path(path).name
    return str(p) if p.exists() else ""


def decode_base64_image(data_url: str | None) -> np.ndarray | None:
    if not data_url:
        return None

    try:
        data = str(data_url)
        if "," in data:
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def best_frame_for_matching(frames: list[np.ndarray]) -> np.ndarray | None:
    if not frames:
        return None

    best = None
    best_score = -1.0
    for f in frames:
        if f is None or getattr(f, "size", 0) == 0:
            continue
        try:
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        except Exception:
            score = 0.0

        if score > best_score:
            best = f
            best_score = score

    return best


def deepfake_fake_probability(result: dict[str, Any]) -> float:
    pred = str(result.get("prediction") or "").strip().lower()
    conf = float(result.get("confidence") or 0.0)
    if pred in {"deepfake", "fake", "spoof"}:
        return float(np.clip(conf, 0.0, 1.0))
    if pred in {"real", "genuine"}:
        return float(np.clip(1.0 - conf, 0.0, 1.0))
    return float(np.clip(conf, 0.0, 1.0))


def _resize_for_policy(frame: np.ndarray, max_width: int = 480) -> np.ndarray:
    if frame is None or frame.size == 0:
        return frame

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame

    scale = max_width / float(max(1, width))
    new_height = max(64, int(height * scale))
    return cv2.resize(frame, (max_width, new_height))


def _largest_face_location(locations: list[tuple[int, int, int, int]]):
    return max(locations, key=lambda loc: max(0, loc[2] - loc[0]) * max(0, loc[1] - loc[3]))


def _face_area_ratio(frame: np.ndarray, loc: tuple[int, int, int, int]) -> float:
    height, width = frame.shape[:2]
    top, right, bottom, left = loc
    face_w = max(1, right - left)
    face_h = max(1, bottom - top)
    return float((face_w * face_h) / float(max(1, width * height)))


def _detect_screen_like_rectangle(frame: np.ndarray, face_loc: tuple[int, int, int, int]) -> bool:
    """Best-effort phone/screen replay heuristic; returns False if unsupported."""
    try:
        _ = cv2.Canny  # type: ignore[attr-defined]
        _ = cv2.findContours  # type: ignore[attr-defined]
        _ = cv2.approxPolyDP  # type: ignore[attr-defined]
        _ = cv2.isContourConvex  # type: ignore[attr-defined]
        _ = cv2.boundingRect  # type: ignore[attr-defined]
        _ = cv2.contourArea  # type: ignore[attr-defined]
        _ = cv2.arcLength  # type: ignore[attr-defined]
    except Exception:
        return False

    if frame is None or frame.size == 0:
        return False

    height, width = frame.shape[:2]
    if height < 40 or width < 40:
        return False

    top, right, bottom, left = face_loc
    face_cx = (left + right) / 2.0
    face_cy = (top + bottom) / 2.0
    face_w = max(1, right - left)
    face_h = max(1, bottom - top)

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 40, 140)
        edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(width * height)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < frame_area * 0.04:
                continue

            peri = float(cv2.arcLength(cnt, True))
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4:
                continue
            if not cv2.isContourConvex(approx):
                continue

            x, y, w, h = cv2.boundingRect(approx)
            rect_area = float(w * h)
            rect_ratio = rect_area / frame_area
            if rect_ratio < 0.08 or rect_ratio > 0.97:
                continue

            aspect = float(w) / float(max(1, h))
            if aspect < 0.35 or aspect > 2.8:
                continue

            if w < int(face_w * 1.10) or h < int(face_h * 1.10):
                continue

            margin = 8
            if face_cx < (x + margin) or face_cx > (x + w - margin):
                continue
            if face_cy < (y + margin) or face_cy > (y + h - margin):
                continue

            return True

        # Second pass: bright-screen heuristic (helps when edges are weak).
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            v = hsv[:, :, 2]
            thr = int(np.clip(np.percentile(v, 90), 170, 240))
            _, mask = cv2.threshold(v, thr, 255, cv2.THRESH_BINARY)

            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)

            contours2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours2:
                area = float(cv2.contourArea(cnt))
                if area < frame_area * 0.10:
                    continue

                peri = float(cv2.arcLength(cnt, True))
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                if len(approx) != 4:
                    continue
                if not cv2.isContourConvex(approx):
                    continue

                x, y, w, h = cv2.boundingRect(approx)
                rect_area = float(w * h)
                rect_ratio = rect_area / frame_area
                if rect_ratio < 0.10 or rect_ratio > 0.97:
                    continue

                aspect = float(w) / float(max(1, h))
                if aspect < 0.35 or aspect > 2.8:
                    continue

                if w < int(face_w * 1.10) or h < int(face_h * 1.10):
                    continue

                margin = 8
                if face_cx < (x + margin) or face_cx > (x + w - margin):
                    continue
                if face_cy < (y + margin) or face_cy > (y + h - margin):
                    continue

                return True
        except Exception:
            pass

        return False
    except Exception:
        return False


def enforce_capture_policy(match_frame: np.ndarray, live_frames: list[np.ndarray]) -> tuple[bool, int, str, dict[str, Any]]:
    """
    Camera policy for verification:
    - Reject if no face or multiple faces.
    - Reject if face is too small.
    - Reject likely phone/screen replay.
    - Reject if multiple faces appear across the burst.
    """
    if face_recognition is None:
        return False, 503, "Face detection module is unavailable.", {"reason": "face_module_missing"}

    work = _resize_for_policy(match_frame, max_width=480)
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)

    try:
        locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=0, model="hog")
    except TypeError:
        locations = face_recognition.face_locations(rgb, model="hog")

    if not locations:
        return False, 400, "No face detected. Keep your face centered and try again.", {"reason": "no_face"}

    if len(locations) > 1:
        return (
            False,
            403,
            "Multiple people/faces detected. Only one voter should be in front of the camera.",
            {"reason": "multiple_faces", "faces": int(len(locations))},
        )

    face_loc = _largest_face_location(locations)
    ratio = _face_area_ratio(work, face_loc)
    if ratio < 0.08:
        return (
            False,
            400,
            "Face is too far. Move closer to the camera and retry.",
            {"reason": "face_too_small", "face_ratio": round(float(ratio), 4)},
        )

    if _detect_screen_like_rectangle(work, face_loc):
        return (
            False,
            403,
            "Phone/screen detected in the camera view. Remove it and try again.",
            {"reason": "screen_detected"},
        )

    multi_face_frames = 0
    checked = 0
    for f in live_frames[:8]:
        if f is None or f.size == 0:
            continue
        checked += 1
        fw = _resize_for_policy(f, max_width=420)
        frgb = cv2.cvtColor(fw, cv2.COLOR_BGR2RGB)
        try:
            flocs = face_recognition.face_locations(frgb, number_of_times_to_upsample=0, model="hog")
        except TypeError:
            flocs = face_recognition.face_locations(frgb, model="hog")

        if len(flocs) > 1:
            multi_face_frames += 1

    if checked >= 3 and multi_face_frames >= 2:
        return (
            False,
            403,
            "More than one person is visible. Please ensure only one face is in the frame.",
            {"reason": "multiple_faces_in_sequence", "multi_face_frames": int(multi_face_frames), "checked": int(checked)},
        )

    return True, 200, "OK", {"reason": "ok", "face_ratio": round(float(ratio), 4)}


def get_election_state(db_conn: sqlite3.Connection | None = None) -> str:
    owns = db_conn is None
    c = db_conn if db_conn is not None else conn()
    row = c.execute("SELECT state FROM election_control WHERE id=1").fetchone()
    state = row["state"] if row and row["state"] in ELECTION_STATES else "NOT_STARTED"
    if owns:
        c.close()
    return state


def set_election_state(new_state: str, db_conn: sqlite3.Connection | None = None) -> None:
    if new_state not in ELECTION_STATES:
        raise ValueError("Invalid election state")

    owns = db_conn is None
    c = db_conn if db_conn is not None else conn()
    c.execute("UPDATE election_control SET state=?, updated_at=? WHERE id=1", (new_state, utc_now_iso()))
    if owns:
        c.commit()
        c.close()


def reset_vote_state(db_conn: sqlite3.Connection | None = None) -> None:
    owns = db_conn is None
    c = db_conn if db_conn is not None else conn()
    c.execute("DELETE FROM votes")
    c.execute("UPDATE voters SET has_voted=0")
    c.execute("UPDATE candidates SET vote_count=0")
    if owns:
        c.commit()
        c.close()


def append_audit_log(event_type: str, actor: str, details: dict[str, Any]) -> None:
    try:
        ip = request.remote_addr or "0.0.0.0" if has_request_context() else "0.0.0.0"
        ua = request.headers.get("User-Agent", "") if has_request_context() else ""
    except Exception:
        ip = "0.0.0.0"
        ua = ""

    details_json = json.dumps(details or {}, ensure_ascii=True, sort_keys=True)
    created_at = utc_now_iso()

    c = conn()
    prev = c.execute("SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev_hash = prev["entry_hash"] if prev else "0" * 64

    material = f"{prev_hash}|{created_at}|{event_type}|{actor}|{ip}|{ua}|{details_json}".encode("utf-8")
    entry_hash = hashlib.sha256(material).hexdigest()

    c.execute(
        """
        INSERT INTO audit_log (event_type,actor,ip_address,user_agent,details_json,created_at,prev_hash,entry_hash)
        VALUES (?,?,?,?,?,?,?,?)
        """,
        (event_type, actor, ip, ua, details_json, created_at, prev_hash, entry_hash),
    )
    c.commit()
    c.close()


def init_db() -> None:
    c = conn()
    cur = c.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS voters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            voter_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            address TEXT NOT NULL,
            photo_path TEXT,
            has_voted INTEGER DEFAULT 0 CHECK (has_voted IN (0,1))
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            party TEXT NOT NULL,
            photo TEXT,
            vote_count INTEGER DEFAULT 0,
            candidate_code TEXT
        )
        """
    )
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_candidates_candidate_code ON candidates(candidate_code)")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS votes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            voter_id TEXT NOT NULL,
            candidate_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY(candidate_id) REFERENCES candidates(id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS admin (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            userid TEXT,
            rating INTEGER,
            feedback TEXT,
            date TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS election_control (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            state TEXT NOT NULL DEFAULT 'NOT_STARTED',
            updated_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            ip_address TEXT NOT NULL,
            user_agent TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL UNIQUE
        )
        """
    )

    row = cur.execute("SELECT id FROM election_control WHERE id=1").fetchone()
    if not row:
        cur.execute("INSERT INTO election_control (id,state,updated_at) VALUES (1,?,?)", ("NOT_STARTED", utc_now_iso()))

    admin_user = os.getenv("ADMIN_USERNAME", "admin").strip() or "admin"
    admin_pass = os.getenv("ADMIN_PASSWORD", "admin123")
    admin_row = cur.execute("SELECT id FROM admin WHERE username=?", (admin_user,)).fetchone()
    if not admin_row:
        cur.execute("INSERT INTO admin (username,password) VALUES (?,?)", (admin_user, generate_password_hash(admin_pass)))

    voters_count = cur.execute("SELECT COUNT(*) AS c FROM voters").fetchone()["c"]
    if voters_count == 0:
        cur.executemany(
            "INSERT INTO voters (voter_id,name,address,photo_path,has_voted) VALUES (?,?,?,?,0)",
            [
                ("VOTE1001", "Aarav Sharma", "Campus Block A", "static/images/default_voter.svg"),
                ("VOTE1002", "Diya Patel", "Campus Block B", "static/images/default_voter.svg"),
            ],
        )

    candidates_count = cur.execute("SELECT COUNT(*) AS c FROM candidates").fetchone()["c"]
    if candidates_count == 0:
        cur.executemany(
            "INSERT INTO candidates (candidate_code,name,party,photo,vote_count) VALUES (?,?,?,?,0)",
            [
                ("CAND-101", "Rahul Verma", "President", "static/images/candidate_default.svg"),
                ("CAND-102", "Neha Iyer", "Vice President", "static/images/candidate_default.svg"),
                ("CAND-103", "Imran Khan", "General Secretary", "static/images/candidate_default.svg"),
            ],
        )

    nota = cur.execute("SELECT id FROM candidates WHERE candidate_code='NOTA'").fetchone()
    if not nota:
        cur.execute(
            "INSERT INTO candidates (candidate_code,name,party,photo,vote_count) VALUES (?,?,?,?,0)",
            ("NOTA", "NOTA", "None of the Above", "static/images/candidate_default.svg"),
        )

    if app.config.get("DEMO_RESET_ON_STARTUP"):
        reset_vote_state(db_conn=c)

    c.commit()
    c.close()


def clear_voter_session() -> None:
    for key in (
        "pending_voter_id",
        "voter_mode_active",
        "voter_verified",
        "current_voter_id",
        "challenge_type",
        "challenge_id",
        "challenge_issued_ts",
    ):
        session.pop(key, None)


def election_open_guard(api: bool):
    state = get_election_state()
    if state != "OPEN":
        message = "Election is not open right now."
        if api:
            return jsonify({"success": False, "message": message}), 403
        flash(message, "warning")
        return redirect(url_for("index"))
    return None


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("admin_logged_in"):
            flash("Admin login required.", "warning")
            return redirect(url_for("admin_login"))
        return fn(*args, **kwargs)

    return wrapper


def voter_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("voter_mode_active"):
            return redirect(url_for("voter_verification"))
        if not session.get("voter_verified") or not session.get("current_voter_id"):
            flash("Please complete voter verification first.", "warning")
            return redirect(url_for("voter_verification"))
        return fn(*args, **kwargs)

    return wrapper


def current_actor() -> str:
    if session.get("admin_logged_in"):
        return f"admin:{session.get('admin_username', 'admin')}"
    if session.get("current_voter_id"):
        return f"voter:{session.get('current_voter_id')}"
    return "public_user"


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/")
def index():
    return render_template("index.html", title="Smart Voting System")


@app.route("/about")
def about():
    return render_template("about.html", title="About")


@app.route("/help")
def help_page():
    return render_template("help.html", title="Help")


@app.route("/contact")
def contact():
    return render_template("contact.html", title="Contact")


@app.route("/login")
def login_page():
    return render_template("login.html", title="Login")


@app.route("/voter/verification")
def voter_verification():
    session["voter_mode_active"] = True
    session.pop("voter_verified", None)
    session.pop("current_voter_id", None)
    session.pop("pending_voter_id", None)
    session.pop("challenge_type", None)
    session.pop("challenge_id", None)
    session.pop("challenge_issued_ts", None)
    return render_template("voter_verification.html", title="Voter Verification")


@app.route("/api/verify-voter-id", methods=["POST"])
def api_verify_voter_id():
    guard = election_open_guard(api=True)
    if guard is not None:
        return guard

    payload = request.get_json(silent=True) or {}
    voter_id = (payload.get("voter_id") or "").strip().upper()
    if not voter_id:
        return jsonify({"success": False, "message": "Voter ID is required."}), 400

    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE voter_id=?", (voter_id,)).fetchone()
    c.close()

    if not voter:
        append_audit_log("VOTER_ID_INVALID", "public_user", {"voter_id": voter_id})
        return jsonify({"success": False, "message": "Invalid Voter ID."}), 404

    session["pending_voter_id"] = voter_id
    session["voter_mode_active"] = True
    session.pop("challenge_type", None)
    session.pop("challenge_id", None)
    session.pop("challenge_issued_ts", None)

    append_audit_log("VOTER_ID_VALIDATED", f"voter:{voter_id}", {"name": voter["name"]})
    return jsonify({"success": True, "message": "Voter ID validated. Start camera.", "voter": {"voter_id": voter_id, "name": voter["name"]}})


@app.route("/api/process-capture", methods=["POST"])
def api_process_capture():
    guard = election_open_guard(api=True)
    if guard is not None:
        return guard

    payload = request.get_json(silent=True) or {}
    voter_id = (payload.get("voter_id") or "").strip().upper()
    frame_packets = payload.get("frames") or []
    image_data = payload.get("image_data")

    if not voter_id:
        return jsonify({"success": False, "message": "Missing voter ID.", "stage": "input"}), 400

    if session.get("pending_voter_id") != voter_id:
        return jsonify({"success": False, "message": "Voter ID session mismatch. Revalidate voter ID.", "stage": "input"}), 403

    if not isinstance(frame_packets, list):
        frame_packets = []

    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE voter_id=?", (voter_id,)).fetchone()
    c.close()

    if not voter:
        append_audit_log("VERIFY_FAILED_INVALID_VOTER", "public_user", {"voter_id": voter_id})
        return jsonify({"success": False, "message": "Invalid Voter ID.", "stage": "input"}), 404

    decoded_frames: list[np.ndarray] = []
    for packet in frame_packets[:18]:
        if not isinstance(packet, str):
            continue
        decoded = decode_base64_image(packet)
        if decoded is not None:
            decoded_frames.append(decoded)

    if len(decoded_frames) < 8:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Live sequence not captured. Keep face on camera and blink naturally, then retry.",
                    "stage": "liveness",
                }
            ),
            400,
        )

    primary_frame = decode_base64_image(image_data) if isinstance(image_data, str) else None
    match_frame = primary_frame if primary_frame is not None else best_frame_for_matching(decoded_frames)
    if match_frame is None:
        return jsonify({"success": False, "message": "Unable to read camera capture.", "stage": "input"}), 400

    if not app.config.get("TESTING"):
        policy_ok, policy_status, policy_message, policy_details = enforce_capture_policy(match_frame, decoded_frames)
        if not policy_ok:
            append_audit_log("VERIFY_FAILED_FRAME_POLICY", f"voter:{voter_id}", policy_details)
            return jsonify({"success": False, "message": policy_message, "stage": "frame"}), policy_status

    deepfake_input = match_frame
    max_edge = max(match_frame.shape[0], match_frame.shape[1])
    if max_edge > 480:
        scale = 480.0 / float(max_edge)
        new_w = max(64, int(match_frame.shape[1] * scale))
        new_h = max(64, int(match_frame.shape[0] * scale))
        deepfake_input = cv2.resize(match_frame, (new_w, new_h))

    deepfake_result = detect_image_fake(deepfake_input)
    fake_prob = deepfake_fake_probability(deepfake_result)
    if fake_prob >= app.config["DEEPFAKE_BLOCK_THRESHOLD"]:
        append_audit_log(
            "VERIFY_BLOCKED_DEEPFAKE",
            f"voter:{voter_id}",
            {"fake_prob": round(fake_prob, 4), "threshold": app.config["DEEPFAKE_BLOCK_THRESHOLD"]},
        )
        return jsonify({"success": False, "message": "Deepfake detected. Access denied.", "stage": "deepfake"}), 403

    if not app.config.get("TESTING"):
        is_live, liveness_stats, liveness_message = evaluate_liveness(decoded_frames, min_valid_ratio=0.55)
        if not is_live:
            append_audit_log("VERIFY_FAILED_LIVENESS", f"voter:{voter_id}", {"liveness": liveness_stats})
            return jsonify({"success": False, "message": liveness_message, "stage": "liveness"}), 403

    stored_path = absolute_photo_path(voter["photo_path"])
    if not stored_path:
        append_audit_log("VERIFY_FAILED_MISSING_STORED_FACE", f"voter:{voter_id}", {})
        return jsonify({"success": False, "message": "Stored voter photo missing. Contact admin.", "stage": "face"}), 500

    ok, score, _face_message = verify_face_match(stored_path, match_frame, threshold=0.50)
    if not ok:
        append_audit_log("VERIFY_FAILED_FACE_MISMATCH", f"voter:{voter_id}", {"score": round(float(score), 4)})
        return jsonify({"success": False, "message": "Identity verification failed.", "stage": "face"}), 403

    session["voter_verified"] = True
    session["current_voter_id"] = voter_id

    append_audit_log("VERIFY_SUCCESS", f"voter:{voter_id}", {"score": round(float(score), 4)})
    return jsonify({"success": True, "message": "Verified Voter"})


@app.route("/voter/info")
@voter_required
def voter_info():
    guard = election_open_guard(api=False)
    if guard is not None:
        clear_voter_session()
        return guard

    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE voter_id=?", (session["current_voter_id"],)).fetchone()
    c.close()

    if not voter:
        flash("Voter not found.", "danger")
        return redirect(url_for("voter_verification"))

    return render_template(
        "voter_info.html",
        voter=voter,
        photo_url=public_photo_url(voter["photo_path"]),
        title="Verified Voter",
    )


@app.route("/voter/vote")
@voter_required
def voting_page():
    guard = election_open_guard(api=False)
    if guard is not None:
        clear_voter_session()
        return guard

    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE voter_id=?", (session["current_voter_id"],)).fetchone()
    candidates = c.execute("SELECT * FROM candidates ORDER BY (candidate_code='NOTA') ASC, id ASC").fetchall()
    c.close()

    if voter and voter["has_voted"]:
        flash("You have already voted.", "warning")
        append_audit_log("DUPLICATE_VOTE_ATTEMPT", f"voter:{voter['voter_id']}", {})
        return redirect(url_for("vote_success", status="already"))

    return render_template("voting_page.html", voter=voter, candidates=candidates, photo_url=public_photo_url, title="Vote")


@app.route("/vote", methods=["POST"])
@voter_required
def submit_vote():
    guard = election_open_guard(api=False)
    if guard is not None:
        clear_voter_session()
        return guard

    candidate_id = (request.form.get("candidate_id") or "").strip()
    if not candidate_id.isdigit():
        flash("Please select a candidate.", "warning")
        return redirect(url_for("voting_page"))

    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE voter_id=?", (session["current_voter_id"],)).fetchone()
    if not voter:
        c.close()
        flash("Voter not found.", "danger")
        return redirect(url_for("voter_verification"))

    if voter["has_voted"]:
        c.close()
        append_audit_log("DUPLICATE_VOTE_BLOCKED", f"voter:{voter['voter_id']}", {})
        return redirect(url_for("vote_success", status="already"))

    candidate = c.execute("SELECT * FROM candidates WHERE id=?", (int(candidate_id),)).fetchone()
    if not candidate:
        c.close()
        flash("Candidate not found.", "danger")
        return redirect(url_for("voting_page"))

    ts = utc_now_iso()
    c.execute("INSERT INTO votes (voter_id,candidate_id,timestamp) VALUES (?,?,?)", (voter["voter_id"], candidate["id"], ts))
    c.execute("UPDATE voters SET has_voted=1 WHERE voter_id=?", (voter["voter_id"],))
    c.execute("UPDATE candidates SET vote_count = vote_count + 1 WHERE id=?", (candidate["id"],))
    c.commit()
    c.close()

    append_audit_log("VOTE_SUBMITTED", f"voter:{voter['voter_id']}", {"candidate_id": int(candidate["id"]), "candidate_code": candidate["candidate_code"]})
    return redirect(url_for("vote_success"))


@app.route("/vote/success")
def vote_success():
    status = (request.args.get("status") or "").strip()
    return render_template("vote_success.html", status=status, title="Vote Status")


@app.route("/voter/exit")
def voter_exit():
    clear_voter_session()
    flash("Session ended.", "info")
    return redirect(url_for("index"))


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        c = conn()
        row = c.execute("SELECT * FROM admin WHERE username=?", (username,)).fetchone()
        c.close()

        if row and check_password_hash(row["password"], password):
            session["admin_logged_in"] = True
            session["admin_username"] = username
            append_audit_log("ADMIN_LOGIN", f"admin:{username}", {})
            return redirect(url_for("admin_dashboard"))

        flash("Invalid admin credentials.", "danger")

    return render_template("admin/admin_login.html", title="Admin Login")


@app.route("/admin/logout", methods=["POST"])
def admin_logout():
    username = session.get("admin_username", "admin")
    session.pop("admin_logged_in", None)
    session.pop("admin_username", None)
    append_audit_log("ADMIN_LOGOUT", f"admin:{username}", {})
    flash("Logged out.", "info")
    return redirect(url_for("index"))


@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    c = conn()
    total_voters = int(c.execute("SELECT COUNT(*) AS c FROM voters").fetchone()["c"])
    total_votes = int(c.execute("SELECT COUNT(*) AS c FROM votes").fetchone()["c"])
    total_candidates = int(c.execute("SELECT COUNT(*) AS c FROM candidates").fetchone()["c"])
    results = c.execute("SELECT name,vote_count FROM candidates ORDER BY vote_count DESC, id ASC").fetchall()
    c.close()

    participation = 0
    if total_voters > 0:
        participation = int(round((total_votes / float(total_voters)) * 100.0))

    return render_template(
        "admin/admin_dashboard.html",
        total_voters=total_voters,
        total_votes=total_votes,
        total_candidates=total_candidates,
        participation=participation,
        election_state=get_election_state(),
        results=results,
        model_status=get_detector_status(),
        title="Admin Dashboard",
    )


@app.route("/admin/election", methods=["GET", "POST"])
@admin_required
def admin_election():
    if request.method == "POST":
        action = (request.form.get("action") or "").strip()
        if action == "set_state":
            new_state = (request.form.get("state") or "").strip()
            if new_state in ELECTION_STATES:
                set_election_state(new_state)
                append_audit_log("ADMIN_SET_ELECTION_STATE", current_actor(), {"state": new_state})
                flash("Election state updated.", "success")
            else:
                flash("Invalid state.", "danger")
        elif action == "reset_votes":
            reset_vote_state()
            append_audit_log("ADMIN_RESET_VOTES", current_actor(), {})
            flash("Vote status reset.", "warning")

        return redirect(url_for("admin_election"))

    c = conn()
    total_voters = int(c.execute("SELECT COUNT(*) AS c FROM voters").fetchone()["c"])
    total_votes = int(c.execute("SELECT COUNT(*) AS c FROM votes").fetchone()["c"])
    c.close()

    return render_template(
        "admin/election.html",
        state=get_election_state(),
        states=sorted(ELECTION_STATES),
        total_votes=total_votes,
        total_voters=total_voters,
        title="Election Control",
    )


@app.route("/admin/voters", methods=["GET", "POST"])
@admin_required
def admin_voters():
    if request.method == "POST":
        voter_id = (request.form.get("voter_id") or "").strip().upper()
        name = (request.form.get("name") or "").strip()
        address = (request.form.get("address") or "").strip()
        photo = request.files.get("photo")

        if not voter_id or not name or not address:
            flash("All fields are required.", "danger")
            return redirect(url_for("admin_voters"))

        photo_path = save_upload(photo, "voter") if photo else None
        if not photo_path:
            photo_path = "static/images/default_voter.svg"

        try:
            c = conn()
            c.execute(
                "INSERT INTO voters (voter_id,name,address,photo_path,has_voted) VALUES (?,?,?,?,0)",
                (voter_id, name, address, photo_path),
            )
            c.commit()
            c.close()
            append_audit_log("ADMIN_ADD_VOTER", current_actor(), {"voter_id": voter_id})
            flash("Voter added.", "success")
        except sqlite3.IntegrityError:
            flash("Voter ID already exists.", "warning")

        return redirect(url_for("admin_voters"))

    c = conn()
    voters = c.execute("SELECT * FROM voters ORDER BY id ASC").fetchall()
    c.close()
    return render_template("admin/voters.html", voters=voters, photo_url=public_photo_url, title="Voters")


@app.route("/admin/voters/delete/<int:voter_pk>", methods=["POST"])
@admin_required
def delete_voter(voter_pk: int):
    c = conn()
    voter = c.execute("SELECT * FROM voters WHERE id=?", (voter_pk,)).fetchone()
    if voter:
        c.execute("DELETE FROM voters WHERE id=?", (voter_pk,))
        c.commit()
        append_audit_log("ADMIN_DELETE_VOTER", current_actor(), {"voter_id": voter["voter_id"]})
        flash("Voter deleted.", "warning")
    c.close()
    return redirect(url_for("admin_voters"))


@app.route("/admin/candidates", methods=["GET", "POST"])
@admin_required
def admin_candidates():
    if request.method == "POST":
        candidate_code = (request.form.get("candidate_code") or "").strip().upper()
        name = (request.form.get("name") or "").strip()
        position = (request.form.get("position") or "").strip()
        photo = request.files.get("photo")

        if candidate_code == "NOTA":
            flash("NOTA is reserved by the system and cannot be added manually.", "warning")
            return redirect(url_for("admin_candidates"))

        if not candidate_code:
            candidate_code = f"CAND-{uuid.uuid4().hex[:6].upper()}"

        if not name or not position:
            flash("Candidate name and position are required.", "danger")
            return redirect(url_for("admin_candidates"))

        photo_path = save_upload(photo, "candidate") if photo else None
        if not photo_path:
            photo_path = "static/images/candidate_default.svg"

        try:
            c = conn()
            c.execute(
                "INSERT INTO candidates (candidate_code,name,party,photo,vote_count) VALUES (?,?,?,?,0)",
                (candidate_code, name, position, photo_path),
            )
            c.commit()
            c.close()
            append_audit_log("ADMIN_ADD_CANDIDATE", current_actor(), {"candidate_code": candidate_code, "name": name})
            flash("Candidate added.", "success")
        except sqlite3.IntegrityError:
            flash("Candidate code already exists.", "warning")

        return redirect(url_for("admin_candidates"))

    c = conn()
    candidates = c.execute("SELECT * FROM candidates ORDER BY (candidate_code='NOTA') ASC, id ASC").fetchall()
    c.close()
    return render_template("admin/candidates.html", candidates=candidates, photo_url=public_photo_url, title="Candidates")


@app.route("/admin/candidates/edit/<int:candidate_id>", methods=["POST"])
@admin_required
def edit_candidate(candidate_id: int):
    c = conn()
    candidate = c.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
    if not candidate:
        c.close()
        flash("Candidate not found.", "danger")
        return redirect(url_for("admin_candidates"))

    if candidate["candidate_code"] == "NOTA":
        c.close()
        flash("NOTA is a system option and cannot be edited.", "warning")
        return redirect(url_for("admin_candidates"))

    candidate_code = (request.form.get("candidate_code") or candidate["candidate_code"] or "").strip().upper()
    name = (request.form.get("name") or candidate["name"] or "").strip()
    position = (request.form.get("position") or candidate["party"] or "").strip()
    photo = request.files.get("photo")

    photo_path = candidate["photo"]
    new_photo_path = save_upload(photo, "candidate") if photo else None
    if new_photo_path:
        photo_path = new_photo_path

    c.execute(
        "UPDATE candidates SET candidate_code=?, name=?, party=?, photo=? WHERE id=?",
        (candidate_code, name, position, photo_path, candidate_id),
    )
    c.commit()
    c.close()

    append_audit_log("ADMIN_EDIT_CANDIDATE", current_actor(), {"candidate_id": candidate_id, "candidate_code": candidate_code})
    flash("Candidate updated.", "success")
    return redirect(url_for("admin_candidates"))


@app.route("/admin/candidates/delete/<int:candidate_id>", methods=["POST"])
@admin_required
def delete_candidate(candidate_id: int):
    c = conn()
    candidate = c.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
    if candidate and candidate["candidate_code"] == "NOTA":
        c.close()
        flash("NOTA is a system option and cannot be deleted.", "warning")
        return redirect(url_for("admin_candidates"))

    if candidate:
        c.execute("DELETE FROM candidates WHERE id=?", (candidate_id,))
        c.commit()
        append_audit_log("ADMIN_DELETE_CANDIDATE", current_actor(), {"candidate_code": candidate["candidate_code"]})
        flash("Candidate deleted.", "warning")

    c.close()
    return redirect(url_for("admin_candidates"))


@app.route("/admin/votes")
@admin_required
def admin_votes():
    c = conn()
    votes = c.execute(
        """
        SELECT v.*, c.candidate_code, c.name AS candidate_name, c.party AS position
        FROM votes v
        JOIN candidates c ON v.candidate_id = c.id
        ORDER BY v.id DESC
        """
    ).fetchall()
    c.close()
    return render_template("admin/votes.html", votes=votes, title="Votes")


@app.route("/admin/results")
@admin_required
def admin_results():
    c = conn()
    candidates = c.execute("SELECT * FROM candidates ORDER BY vote_count DESC, id ASC").fetchall()
    winner = candidates[0] if candidates else None
    c.close()

    return render_template("admin/results.html", candidates=candidates, winner=winner, title="Results")


@app.route("/admin/feedback")
@admin_required
def admin_feedback():
    c = conn()
    feedback_rows = c.execute("SELECT * FROM feedback ORDER BY id DESC").fetchall()
    c.close()
    return render_template("admin/feedback.html", feedback_rows=feedback_rows, title="Feedback")


@app.route("/admin/audit")
@admin_required
def admin_audit():
    c = conn()
    logs = c.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 250").fetchall()
    c.close()
    return render_template("admin/audit_log.html", logs=logs, title="Audit Log")


@app.route("/admin/health")
@admin_required
def admin_health():
    status: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "database": {"ok": True, "error": ""},
        "model": get_detector_status(),
        "election_state": get_election_state(),
    }

    try:
        c = conn()
        c.execute("SELECT 1").fetchone()
        c.close()
    except Exception as exc:
        status["database"] = {"ok": False, "error": str(exc)}

    return render_template("admin/health.html", status=status, title="Health")


init_db()


if __name__ == "__main__":
    app.run(debug=True)
