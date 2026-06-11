
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

# Lightweight stubs so tests can run without full CV stack installed.
if "cv2" not in sys.modules:
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.COLOR_BGR2GRAY = 0
    cv2_stub.COLOR_BGR2HSV = 1
    cv2_stub.CV_64F = 0
    cv2_stub.IMREAD_COLOR = 1
    cv2_stub.cvtColor = lambda img, _code: img
    cv2_stub.Laplacian = lambda _img, _dtype: np.array([[1.0]], dtype=np.float32)
    cv2_stub.imdecode = lambda _arr, _flag: np.zeros((64, 64, 3), dtype=np.uint8)
    cv2_stub.absdiff = lambda a, b: np.abs(a - b)

    def _resize(img, size):
        channels = 1 if img.ndim == 2 else img.shape[2]
        if channels == 1:
            return np.zeros((size[1], size[0]), dtype=np.uint8)
        return np.zeros((size[1], size[0], channels), dtype=np.uint8)

    cv2_stub.resize = _resize

    class _DummyCap:
        def isOpened(self):
            return False

        def read(self):
            return False, None

        def release(self):
            return None

    cv2_stub.VideoCapture = lambda _path: _DummyCap()
    sys.modules["cv2"] = cv2_stub

if "face_recognition" not in sys.modules:
    fr_stub = types.ModuleType("face_recognition")
    fr_stub.load_image_file = lambda _path: np.zeros((64, 64, 3), dtype=np.uint8)
    fr_stub.face_locations = lambda _img, model="hog": []
    fr_stub.face_encodings = lambda _img, known_face_locations=None: []
    fr_stub.face_distance = lambda _known, _live: np.array([1.0], dtype=np.float32)
    fr_stub.face_landmarks = lambda _img, _locs=None: []
    sys.modules["face_recognition"] = fr_stub

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as voting_app


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test.db"
    voting_app.app.config["TESTING"] = True
    voting_app.app.config["DATABASE"] = str(db_path)
    voting_app.app.config["DEMO_RESET_ON_STARTUP"] = False
    voting_app.init_db()

    with voting_app.app.test_client() as test_client:
        with test_client.session_transaction() as sess:
            sess["_csrf_token"] = "test-csrf-token"
        yield test_client


def csrf_headers() -> dict[str, str]:
    return {"X-CSRFToken": "test-csrf-token"}


def test_election_state_blocks_verification(client):
    c = voting_app.conn()
    voting_app.set_election_state("NOT_STARTED", db_conn=c)
    c.commit()
    c.close()

    blocked = client.post("/api/verify-voter-id", json={"voter_id": "VOTE1001"}, headers=csrf_headers())
    assert blocked.status_code == 403

    c = voting_app.conn()
    voting_app.set_election_state("OPEN", db_conn=c)
    c.commit()
    c.close()

    allowed = client.post("/api/verify-voter-id", json={"voter_id": "VOTE1001"}, headers=csrf_headers())
    assert allowed.status_code == 200

def test_deepfake_rejection_path(client, monkeypatch):
    c = voting_app.conn()
    voting_app.set_election_state("OPEN", db_conn=c)
    c.commit()
    c.close()

    ok = client.post("/api/verify-voter-id", json={"voter_id": "VOTE1001"}, headers=csrf_headers())
    assert ok.status_code == 200

    monkeypatch.setattr(voting_app, "detect_image_fake", lambda _frame: {"prediction": "Deepfake", "confidence": 0.99})
    monkeypatch.setattr(
        voting_app,
        "get_detector_status",
        lambda: {"trained_weights": True, "model_loaded": True, "loaded_source": "test", "threshold": 0.55},
    )
    monkeypatch.setattr(voting_app, "decode_base64_image", lambda _packet: np.zeros((120, 120, 3), dtype=np.uint8))

    payload = {
        "voter_id": "VOTE1001",
        "frames": ["frame"] * 10,
    }
    response = client.post("/api/process-capture", json=payload, headers=csrf_headers())

    assert response.status_code == 403
    assert response.get_json()["stage"] == "deepfake"


def test_duplicate_vote_prevented(client):
    c = voting_app.conn()
    voting_app.set_election_state("OPEN", db_conn=c)
    c.commit()
    c.close()

    with client.session_transaction() as sess:
        sess["voter_mode_active"] = True
        sess["voter_verified"] = True
        sess["current_voter_id"] = "VOTE1001"

    first = client.post(
        "/vote",
        data={"candidate_id": "1", "csrf_token": "test-csrf-token"},
        follow_redirects=False,
    )
    assert first.status_code == 302
    assert "/vote/success" in first.headers["Location"]

    with client.session_transaction() as sess:
        sess["voter_mode_active"] = True
        sess["voter_verified"] = True
        sess["current_voter_id"] = "VOTE1001"

    second = client.post(
        "/vote",
        data={"candidate_id": "1", "csrf_token": "test-csrf-token"},
        follow_redirects=False,
    )
    assert second.status_code == 302
    assert "status=already" in second.headers["Location"]


def test_admin_login(client):
    response = client.post(
        "/admin/login",
        data={"username": "admin", "password": "admin123", "csrf_token": "test-csrf-token"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/admin/dashboard" in response.headers["Location"]
