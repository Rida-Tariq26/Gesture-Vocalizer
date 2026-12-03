const SINGLE_LETTER_RE = /^[^\W\d_]$/u;

const elements = {
  badge: document.getElementById("connection-badge"),
  badgeLabel: document.getElementById("connection-label"),
  form: document.getElementById("send-form"),
  input: document.getElementById("letter-input"),
  errorText: document.getElementById("letter-error"),
  sendBtn: document.getElementById("send-btn"),
  feedbackBanner: document.getElementById("feedback-banner"),
};

const state = {
  socket: null,
  wsConnected: false,
  desktopAccessible: false,
  feedbackTimerId: null,
  pendingCounter: 0,
};

function extractNormalizedLetter(raw) {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  // Take the newest character so users can type over an existing letter smoothly.
  const chars = Array.from(trimmed);
  const candidate = chars[chars.length - 1];
  return candidate.toUpperCase();
}

function isValidLetter(value) {
  return value.length === 1 && SINGLE_LETTER_RE.test(value);
}

function setValidationError(message) {
  elements.errorText.textContent = message;
  elements.input.setAttribute("aria-invalid", message ? "true" : "false");
}

function showFeedback(message, tone = "success") {
  if (state.feedbackTimerId !== null) {
    window.clearTimeout(state.feedbackTimerId);
  }
  elements.feedbackBanner.textContent = message;
  elements.feedbackBanner.dataset.tone = tone;
  elements.feedbackBanner.classList.add("is-visible");

  state.feedbackTimerId = window.setTimeout(() => {
    elements.feedbackBanner.classList.remove("is-visible");
    state.feedbackTimerId = null;
  }, 3200);
}

function updateConnectionUI() {
  if (!state.wsConnected) {
    elements.badge.dataset.status = "disconnected";
    elements.badgeLabel.textContent = "Reconnecting\u2026";
    elements.sendBtn.disabled = true;
    return;
  }

  elements.sendBtn.disabled = false;
  if (state.desktopAccessible) {
    elements.badge.dataset.status = "accessible";
    elements.badgeLabel.textContent = "Desktop Accessible";
  } else {
    elements.badge.dataset.status = "desktop-offline";
    elements.badgeLabel.textContent = "Desktop Offline";
  }
}

function connectMobileSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/mobile`;
  let reconnectDelay = 600;
  let pingIntervalId = null;

  function clearHeartbeat() {
    if (pingIntervalId !== null) {
      window.clearInterval(pingIntervalId);
      pingIntervalId = null;
    }
  }

  function open() {
    const socket = new WebSocket(wsUrl);
    state.socket = socket;

    socket.addEventListener("open", () => {
      reconnectDelay = 600;
      state.wsConnected = true;
      updateConnectionUI();

      clearHeartbeat();
      pingIntervalId = window.setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({ type: "ping" }));
        }
      }, 15000);
    });

    socket.addEventListener("message", (event) => {
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!payload || typeof payload !== "object") return;

      if (payload.type === "presence" || payload.type === "pong") {
        state.desktopAccessible = Boolean(payload.desktopAccessible);
        updateConnectionUI();
      } else if (payload.type === "ack") {
        state.desktopAccessible = Boolean(payload.deliveredToDesktop);
        updateConnectionUI();
        if (payload.deliveredToDesktop) {
          showFeedback(`\u2713 Sent "${payload.letter}" to desktop`, "success");
        } else {
          showFeedback(
            `Sent "${payload.letter}" (open desktop display to view & hear it)`,
            "warning"
          );
        }
      } else if (payload.type === "error") {
        setValidationError(payload.message || "Unable to send letter.");
        showFeedback(payload.message || "Transmission error", "error");
      }
    });

    socket.addEventListener("close", () => {
      clearHeartbeat();
      state.wsConnected = false;
      state.desktopAccessible = false;
      updateConnectionUI();

      window.setTimeout(open, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 1.6, 4000);
    });

    socket.addEventListener("error", () => {
      if (socket.readyState !== WebSocket.CLOSED) {
        socket.close();
      }
    });
  }

  open();
}

function handleInput() {
  const normalized = extractNormalizedLetter(elements.input.value);
  elements.input.value = normalized;
  if (!normalized || isValidLetter(normalized)) {
    setValidationError("");
  }
}

function handleSubmit(event) {
  event.preventDefault();
  const normalized = extractNormalizedLetter(elements.input.value);
  elements.input.value = normalized;

  if (!normalized) {
    setValidationError("Enter a letter before sending.");
    elements.input.focus();
    return;
  }

  if (!isValidLetter(normalized)) {
    setValidationError("Please enter a single letter (A\u2013Z).");
    elements.input.focus();
    return;
  }

  if (!state.wsConnected || !state.socket || state.socket.readyState !== WebSocket.OPEN) {
    showFeedback("Connection lost. Reconnecting to server\u2026", "error");
    return;
  }

  setValidationError("");
  state.pendingCounter += 1;
  state.socket.send(
    JSON.stringify({
      type: "letter",
      letter: normalized,
      clientId: state.pendingCounter,
    })
  );

  // Clear immediately and retain focus so rapid sequential letters feel effortless.
  elements.input.value = "";
  elements.input.focus();
}

function init() {
  updateConnectionUI();
  elements.input.addEventListener("input", handleInput);
  elements.form.addEventListener("submit", handleSubmit);
  connectMobileSocket();
}

init();
