const $ = (id) => document.getElementById(id);

const uploadPreview = $("upload-preview");
const uploadPreviewWrap = $("upload-preview-wrap");
let uploadPreviewUrl = null;

const camera = {
  stream: null,
  ws: null,
  timer: null,
  heartbeat: null,
  lastMessage: 0,
  canvas: null,
  context: null,
};

function setHealth(ok, text) {
  const health = $("health");
  health.classList.toggle("ok", ok);
  health.classList.toggle("bad", !ok);
  $("health-text").textContent = text;
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    if (!response.ok) {
      setHealth(false, data.detail || "модель недоступна");
      return;
    }
    const rgb = data.rgb ? " + RGB" : "";
    setHealth(true, `${data.skeleton}${rgb}, ${data.classes} классов`);
  } catch (error) {
    setHealth(false, "сервис недоступен");
  }
}

function renderTopK(container, items) {
  container.replaceChildren();
  if (!items || !items.length) {
    return;
  }
  for (const item of items) {
    const prob = Math.max(0, Math.min(1, Number(item.prob) || 0));
    const row = document.createElement("div");
    row.className = "result";

    const label = document.createElement("span");
    label.className = "label";
    label.textContent = item.word;

    const value = document.createElement("span");
    value.className = "prob";
    value.textContent = `${(prob * 100).toFixed(1)}%`;

    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${prob * 100}%`;
    track.append(fill);

    row.append(label, value, track);
    container.append(row);
  }
}

function setMeta(element, data) {
  const parts = [];
  if (typeof data.latency_ms === "number") parts.push(`latency ${data.latency_ms.toFixed(1)} ms`);
  if (data.mode) parts.push(`mode ${data.mode}`);
  if (typeof data.hands_detected === "boolean") {
    parts.push(data.hands_detected ? "руки найдены" : "руки не найдены");
  }
  element.textContent = parts.join(" · ");
}

function clearUploadPreview() {
  if (uploadPreviewUrl) {
    URL.revokeObjectURL(uploadPreviewUrl);
    uploadPreviewUrl = null;
  }
  uploadPreview.pause();
  uploadPreview.removeAttribute("src");
  uploadPreview.load();
  uploadPreviewWrap.hidden = true;
}

function setUploadPreview(file) {
  clearUploadPreview();
  if (!file) return;
  uploadPreviewUrl = URL.createObjectURL(file);
  uploadPreview.src = uploadPreviewUrl;
  uploadPreview.currentTime = 0;
  uploadPreviewWrap.hidden = false;
  uploadPreview.play().catch(() => {});
}

function clearUploadResult() {
  $("upload-status").textContent = "";
  $("upload-truth").textContent = "";
  $("upload-truth").className = "truth";
  $("upload-result").replaceChildren();
  $("upload-meta").textContent = "";
}

function renderGroundTruth(data) {
  const element = $("upload-truth");
  element.className = "truth";
  if (!data.ground_truth) {
    element.textContent = "Правильный ответ: нет в аннотациях";
    return;
  }
  let text = `Правильный ответ: ${data.ground_truth}`;
  if (data.top1_correct === true) {
    text += " — совпало";
    element.classList.add("ok");
  } else if (data.top1_correct === false) {
    text += " — не совпало";
    element.classList.add("bad");
  }
  element.textContent = text;
}

$("file").addEventListener("change", () => {
  clearUploadResult();
  setUploadPreview($("file").files[0]);
});

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (!file) return;

  const button = $("upload-btn");
  button.disabled = true;
  clearUploadResult();
  $("upload-status").textContent = "обработка…";

  const form = new FormData();
  form.append("file", file);
  form.append("mode", $("file-mode").value);
  form.append("top_k", "5");

  try {
    const response = await fetch("/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || response.statusText);
    }
    renderTopK($("upload-result"), data.top_k);
    renderGroundTruth(data);
    setMeta($("upload-meta"), data);
    $("upload-status").textContent = data.hands_detected
      ? "руки обнаружены"
      : "руки не обнаружены";
  } catch (error) {
    $("upload-status").textContent = `ошибка: ${error.message}`;
  } finally {
    button.disabled = false;
  }
});

function stopSending() {
  if (camera.timer !== null) {
    clearInterval(camera.timer);
    camera.timer = null;
  }
  if (camera.heartbeat !== null) {
    clearInterval(camera.heartbeat);
    camera.heartbeat = null;
  }
}

function stopCamera(closeSocket = true) {
  stopSending();
  if (camera.ws) {
    const socket = camera.ws;
    camera.ws = null;
    socket.onclose = null;
    socket.onerror = null;
    if (closeSocket) {
      socket.close();
    }
  }
  if (camera.stream) {
    for (const track of camera.stream.getTracks()) {
      track.stop();
    }
    camera.stream = null;
  }
  $("video").srcObject = null;
  $("cam-start").disabled = false;
  $("cam-stop").disabled = true;
  $("stream-status").textContent = "камера выключена";
  $("stream-word").textContent = "";
  $("stream-result").replaceChildren();
  $("stream-meta").textContent = "";
}

function sendFrames() {
  const video = $("video");
  if (!camera.ws || camera.ws.readyState !== WebSocket.OPEN || !video.videoWidth) {
    return;
  }
  if (!camera.canvas) {
    camera.canvas = document.createElement("canvas");
    camera.context = camera.canvas.getContext("2d");
  }
  const maxSide = 480;
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  camera.canvas.width = Math.round(video.videoWidth * scale);
  camera.canvas.height = Math.round(video.videoHeight * scale);
  camera.context.drawImage(video, 0, 0, camera.canvas.width, camera.canvas.height);
  camera.canvas.toBlob(
    (blob) => {
      if (blob && camera.ws && camera.ws.readyState === WebSocket.OPEN) {
        try {
          camera.ws.send(blob);
        } catch (error) {
          camera.ws.close();
        }
      }
    },
    "image/jpeg",
    0.75,
  );
}

async function startCamera() {
  const mode = $("stream-mode").value;
  if (!window.isSecureContext) {
    $("stream-status").textContent =
      "камера доступна только по HTTPS или на localhost; при доступе по IP используйте SSH-туннель";
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("stream-status").textContent = "браузер не поддерживает доступ к камере";
    return;
  }

  $("cam-start").disabled = true;
  $("stream-status").textContent = "запрос доступа к камере…";
  try {
    camera.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    $("video").srcObject = camera.stream;
    await $("video").play();
  } catch (error) {
    $("stream-status").textContent = `нет доступа к камере: ${error.message}`;
    stopCamera();
    return;
  }

  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${location.host}/stream?mode=${encodeURIComponent(mode)}`);
  camera.ws = ws;

  ws.onopen = () => {
    $("stream-status").textContent = "камера включена";
    $("cam-stop").disabled = false;
    camera.lastMessage = Date.now();
    camera.timer = setInterval(sendFrames, 100);
    camera.heartbeat = setInterval(() => {
      if (ws.readyState !== WebSocket.OPEN) return;
      if (Date.now() - camera.lastMessage > 45000) {
        ws.close();
        return;
      }
      try {
        ws.send(JSON.stringify({ action: "ping" }));
      } catch (error) {
        ws.close();
      }
    }, 15000);
  };

  ws.onmessage = (event) => {
    camera.lastMessage = Date.now();
    let data;
    try {
      data = JSON.parse(event.data);
    } catch (error) {
      return;
    }
    if (data.status === "pong") {
      return;
    }
    if (data.status === "ready") {
      $("stream-status").textContent = `камера включена · mode ${data.mode}`;
      return;
    }
    if (data.status === "reset") {
      $("stream-word").textContent = "";
      $("stream-result").replaceChildren();
      return;
    }
    if (data.status === "gesture" || data.status === "no_gesture") {
      $("stream-word").textContent = data.status === "gesture" ? data.word : "—";
      renderTopK($("stream-result"), data.top_k);
      setMeta($("stream-meta"), data);
    }
  };

  ws.onclose = () => {
    stopCamera(false);
    $("stream-status").textContent = "соединение закрыто — проверьте SSH-туннель и сервер";
  };

  ws.onerror = () => {
    $("stream-status").textContent = "ошибка WebSocket";
  };
}

$("cam-start").addEventListener("click", startCamera);
$("cam-stop").addEventListener("click", () => stopCamera());
window.addEventListener("pagehide", () => {
  stopCamera();
  clearUploadPreview();
});

checkHealth();
