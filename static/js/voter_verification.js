const voterIdInput = document.getElementById("voterIdInput");
const validateVoterBtn = document.getElementById("validateVoterBtn");
const startCameraBtn = document.getElementById("startCameraBtn");
const captureBtn = document.getElementById("captureBtn");
const verifyBtn = document.getElementById("verifyBtn");
const statusBox = document.getElementById("statusBox");
const loaderWrap = document.getElementById("loaderWrap");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const capturedPreview = document.getElementById("capturedPreview");

let stream = null;
let imageData = null;
let voterId = null;

function csrfToken() {
  return document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";
}

function setStatus(message, level = "info") {
  statusBox.textContent = `Status: ${message}`;
  statusBox.classList.remove("border-success", "border-danger", "border-warning", "border-info");
  statusBox.classList.add(`border-${level}`);
}

function describeCameraError(error) {
  const errorName = error?.name || "UnknownError";

  const messages = {
    NotAllowedError: "Camera access denied. Allow camera in browser Site Settings and Windows privacy settings.",
    PermissionDeniedError: "Camera access denied. Allow camera permission in browser settings.",
    NotFoundError: "No camera device found. Connect a webcam and try again.",
    DevicesNotFoundError: "No camera device found. Connect a webcam and try again.",
    NotReadableError: "Camera is busy. Close Zoom/Meet/Teams/Camera app and retry.",
    TrackStartError: "Camera is busy. Close other apps using camera and retry.",
    OverconstrainedError: "Camera constraints are unsupported on this device.",
    ConstraintNotSatisfiedError: "Camera constraints are unsupported on this device.",
    SecurityError: "Browser blocked camera for security. Use http://localhost:5000 or HTTPS.",
    AbortError: "Camera access was interrupted. Retry once.",
    TypeError: "Camera API unavailable in this context. Use a modern browser from localhost.",
  };

  const base = messages[errorName] || "Camera permission denied or unavailable.";
  const detail = error?.message ? ` (${error.message})` : "";
  return `${base} [${errorName}]${detail}`;
}

function isSupportedBrowserContext() {
  const hasApi = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  const host = window.location.hostname;
  const secureHost = host === "localhost" || host === "127.0.0.1";
  const secureContextOk = window.isSecureContext || secureHost;

  return { hasApi, secureContextOk };
}

async function hasVideoInputDevice() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.some((d) => d.kind === "videoinput");
  } catch {
    return true;
  }
}

async function openCameraStream() {
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 960 },
        height: { ideal: 540 },
        facingMode: "user",
      },
      audio: false,
    });
  } catch (err) {
    if (err?.name === "OverconstrainedError" || err?.name === "ConstraintNotSatisfiedError") {
      return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    throw err;
  }
}

async function postJSON(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-CSRFToken": csrfToken(),
    },
    body: JSON.stringify(payload),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.message || "Request failed");
    err.data = data;
    err.status = res.status;
    throw err;
  }
  return data;
}

function captureCurrentFrame() {
  if (!stream) return null;

  const ctx = canvas.getContext("2d");
  const sourceW = video.videoWidth || 640;
  const sourceH = video.videoHeight || 480;
  const maxWidth = 640;

  let targetW = sourceW;
  let targetH = sourceH;
  if (sourceW > maxWidth) {
    const scale = maxWidth / sourceW;
    targetW = Math.max(320, Math.round(sourceW * scale));
    targetH = Math.max(240, Math.round(sourceH * scale));
  }

  canvas.width = targetW;
  canvas.height = targetH;
  ctx.drawImage(video, 0, 0, targetW, targetH);
  return canvas.toDataURL("image/jpeg", 0.78);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function captureBurstFrames(count = 18, intervalMs = 80) {
  const frames = [];
  for (let i = 0; i < count; i += 1) {
    const frame = captureCurrentFrame();
    if (frame) frames.push(frame);
    await sleep(intervalMs);
  }
  return frames;
}

validateVoterBtn?.addEventListener("click", async () => {
  const inputId = voterIdInput.value.trim().toUpperCase();
  if (!inputId) return setStatus("Please enter Voter ID.", "warning");

  try {
    const data = await postJSON("/api/verify-voter-id", { voter_id: inputId });
    voterId = data.voter.voter_id;
    startCameraBtn.disabled = false;
    setStatus("Voter ID validated. Click Start Camera.", "success");
  } catch (e) {
    setStatus(e.message || "Voter ID validation failed.", "danger");
    startCameraBtn.disabled = true;
    captureBtn.disabled = true;
    verifyBtn.disabled = true;
  }
});

startCameraBtn?.addEventListener("click", async () => {
  if (!voterId) return setStatus("Validate voter ID first.", "warning");

  const { hasApi, secureContextOk } = isSupportedBrowserContext();
  if (!hasApi) {
    return setStatus("Browser does not support camera API. Use latest Chrome/Edge/Firefox.", "danger");
  }

  if (!secureContextOk) {
    return setStatus("Camera requires secure context. Open project from http://localhost:5000.", "danger");
  }

  const hasVideo = await hasVideoInputDevice();
  if (!hasVideo) {
    setStatus("No camera found from device scan. Trying direct camera access...", "warning");
  }

  try {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }

    stream = await openCameraStream();
    video.srcObject = stream;
    captureBtn.disabled = false;
    verifyBtn.disabled = false;
    imageData = null;
    capturedPreview.classList.add("d-none");
    setStatus("Camera started. Keep only your face in the frame, then click Verify.", "success");
  } catch (error) {
    setStatus(describeCameraError(error), "danger");
  }
});

captureBtn?.addEventListener("click", () => {
  if (!stream) return setStatus("Start camera first.", "warning");

  imageData = captureCurrentFrame();
  if (!imageData) return setStatus("Unable to capture image. Retry.", "danger");

  capturedPreview.src = imageData;
  capturedPreview.classList.remove("d-none");
  verifyBtn.disabled = false;
  setStatus("Preview captured. Click Verify.", "info");
});

verifyBtn?.addEventListener("click", async () => {
  if (!voterId) return setStatus("Validate voter ID first.", "warning");
  if (!stream) return setStatus("Start camera first.", "warning");

  loaderWrap.classList.remove("d-none");
  verifyBtn.disabled = true;

  try {
    setStatus("Capturing live frames...", "info");

    const snapshot = captureCurrentFrame();
    if (!snapshot) {
      throw new Error("Unable to capture live frame. Retry.");
    }

    // Silent liveness: capture a short burst without asking the voter to do a random challenge.
    const frames = await captureBurstFrames(18, 80);
    if (frames.length < 6) {
      throw new Error("Live sequence not captured. Keep your face visible and blink naturally, then retry.");
    }

    setStatus("Running deepfake + face verification...", "info");
    const data = await postJSON("/api/process-capture", {
      voter_id: voterId,
      image_data: snapshot,
      frames,
    });

    setStatus(`${data.message}. Redirecting...`, "success");
    setTimeout(() => {
      window.location.href = "/voter/info";
    }, 450);
  } catch (e) {
    console.debug("verification_error", e?.data || {});
    setStatus(e.message || "Verification failed.", "danger");
    verifyBtn.disabled = false;
  } finally {
    loaderWrap.classList.add("d-none");
  }
});

voterIdInput?.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    validateVoterBtn.click();
  }
});

window.addEventListener("beforeunload", () => {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }
});
