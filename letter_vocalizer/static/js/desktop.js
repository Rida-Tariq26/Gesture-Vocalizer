const STORAGE_KEYS = {
  speechEnabled: "letterVocalizer.speechEnabled",
  volume: "letterVocalizer.volume",
};

const speechSupported =
  typeof window !== "undefined" &&
  "speechSynthesis" in window &&
  typeof SpeechSynthesisUtterance !== "undefined";

const elements = {
  letterCard: document.getElementById("letter-card"),
  letterRing: document.getElementById("letter-ring"),
  letterDisplay: document.getElementById("letter-display"),
  speechIndicator: document.getElementById("speech-indicator"),
  speechStatusText: document.getElementById("speech-status-text"),
  previousLetter: document.getElementById("previous-letter"),
  historyTrail: document.getElementById("history-trail"),
  speechToggle: document.getElementById("speech-toggle"),
  volumeSlider: document.getElementById("volume-slider"),
  volumeOutput: document.getElementById("volume-output"),
  unlockAudioBtn: document.getElementById("unlock-audio-btn"),
};

const state = {
  speechEnabled: readStoredBoolean(STORAGE_KEYS.speechEnabled, true),
  volumePercent: readStoredNumber(STORAGE_KEYS.volume, 90, 0, 100),
  isSpeaking: false,
  preferredVoice: null,
  speechTimerId: null,
};

function readStoredBoolean(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // Ignore storage errors in restricted contexts.
  }
  return fallback;
}

function readStoredNumber(key, fallback, min, max) {
  try {
    const stored = window.localStorage.getItem(key);
    if (stored === null) return fallback;
    const raw = Number(stored);
    if (Number.isFinite(raw)) {
      return Math.min(max, Math.max(min, Math.round(raw)));
    }
  } catch {
    // Ignore storage errors in restricted contexts.
  }
  return fallback;
}

function writeStorage(key, value) {
  try {
    window.localStorage.setItem(key, String(value));
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

function selectPreferredVoice() {
  if (!speechSupported) return;
  const voices = window.speechSynthesis.getVoices();
  if (!voices.length) return;
  state.preferredVoice =
    voices.find((v) => v.lang === "en-US" && v.localService) ||
    voices.find((v) => v.lang === "en-US") ||
    voices.find((v) => v.lang.startsWith("en")) ||
    voices[0];
}

function syncSliderStyling() {
  const slider = elements.volumeSlider;
  const pct = `${state.volumePercent}%`;
  slider.value = String(state.volumePercent);
  slider.style.setProperty("--attr-min", slider.min || "0");
  slider.style.setProperty("--attr-max", slider.max || "100");
  slider.style.setProperty("--control-value", String(state.volumePercent));
  slider.setAttribute("aria-valuetext", pct);
  elements.volumeOutput.textContent = pct;
}

function renderSpeechControls() {
  elements.speechToggle.setAttribute("aria-checked", String(state.speechEnabled));
  syncSliderStyling();
  renderSpeechIndicator();
}

function renderSpeechIndicator() {
  const effectiveMuted = !state.speechEnabled || state.volumePercent === 0;
  elements.letterCard.classList.toggle("is-speaking", state.isSpeaking);
  elements.speechIndicator.classList.toggle("is-speaking", state.isSpeaking);
  elements.speechIndicator.classList.toggle("is-muted", !state.isSpeaking && effectiveMuted);

  if (!speechSupported) {
    elements.speechStatusText.textContent = "Speech Unavailable";
    return;
  }
  if (state.isSpeaking) {
    elements.speechStatusText.textContent = "Speaking";
    return;
  }
  elements.speechStatusText.textContent = effectiveMuted ? "Muted" : "Audio Ready";
}

function setSpeakingState(active) {
  if (state.speechTimerId !== null) {
    window.clearTimeout(state.speechTimerId);
    state.speechTimerId = null;
  }
  state.isSpeaking = active;
  renderSpeechIndicator();
}

function triggerArrivalAnimation() {
  const glyph = elements.letterDisplay;
  const ring = elements.letterRing;
  glyph.classList.remove("is-entering");
  ring.classList.remove("is-pulsing");
  // Force style flush so identical consecutive letters replay smoothly.
  void glyph.offsetWidth;
  glyph.classList.add("is-entering");
  ring.classList.add("is-pulsing");
}

function renderLetterState({ letter, previousLetter, history }, animate = true) {
  const glyph = elements.letterDisplay;
  if (letter) {
    glyph.textContent = letter;
    glyph.classList.remove("is-placeholder");
    glyph.setAttribute("aria-label", `Current letter: ${letter}`);
    if (animate) {
      triggerArrivalAnimation();
    }
  } else {
    glyph.innerHTML = "&mdash;";
    glyph.classList.add("is-placeholder");
    glyph.setAttribute("aria-label", "Current letter: none");
  }

  const prevEl = elements.previousLetter;
  if (previousLetter) {
    prevEl.textContent = previousLetter;
    prevEl.classList.remove("is-empty");
  } else {
    prevEl.innerHTML = "&mdash;";
    prevEl.classList.add("is-empty");
  }

  renderHistoryTrail(Array.isArray(history) ? history : []);
}

function renderHistoryTrail(history) {
  const trail = elements.historyTrail;
  trail.replaceChildren();
  // Show up to 4 earlier letters after current (index 0) and Last Received (index 1).
  const prior = history.slice(2, 6);
  for (const item of prior) {
    const li = document.createElement("li");
    li.className = "history-chip";
    li.textContent = item;
    trail.appendChild(li);
  }
}

function speakLetter(letter) {
  if (!speechSupported || !letter) return;
  if (!state.speechEnabled || state.volumePercent === 0) {
    window.speechSynthesis.cancel();
    setSpeakingState(false);
    return;
  }

  try {
    window.speechSynthesis.cancel();
    window.speechSynthesis.resume();

    const utterance = new SpeechSynthesisUtterance(letter);
    utterance.lang = "en-US";
    utterance.rate = 0.92;
    utterance.pitch = 1.0;
    utterance.volume = state.volumePercent / 100;
    if (state.preferredVoice) {
      utterance.voice = state.preferredVoice;
    }

    utterance.onstart = () => {
      elements.unlockAudioBtn.hidden = true;
      setSpeakingState(true);
    };

    utterance.onend = () => {
      setSpeakingState(false);
    };

    utterance.onerror = (event) => {
      setSpeakingState(false);
      if (event && event.error === "not-allowed") {
        elements.unlockAudioBtn.hidden = false;
      }
    };

    setSpeakingState(true);
    state.speechTimerId = window.setTimeout(() => {
      setSpeakingState(false);
    }, 2400);

    window.speechSynthesis.speak(utterance);
  } catch {
    setSpeakingState(false);
  }
}

function unlockBrowserSpeech() {
  elements.unlockAudioBtn.hidden = true;
  if (!speechSupported) return;
  try {
    window.speechSynthesis.resume();
    const probe = new SpeechSynthesisUtterance("");
    probe.volume = 0;
    window.speechSynthesis.speak(probe);
  } catch {
    // Ignore probe errors.
  }
}

function connectDesktopSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/desktop`;
  let reconnectDelay = 600;
  let socket = null;

  function open() {
    socket = new WebSocket(wsUrl);

    socket.addEventListener("open", () => {
      reconnectDelay = 600;
    });

    socket.addEventListener("message", (event) => {
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!payload || typeof payload !== "object") return;

      if (payload.type === "state") {
        renderLetterState(payload, false);
      } else if (payload.type === "letter") {
        renderLetterState(payload, true);
        speakLetter(payload.letter);
      }
    });

    socket.addEventListener("close", () => {
      window.setTimeout(open, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 1.6, 5000);
    });

    socket.addEventListener("error", () => {
      if (socket && socket.readyState !== WebSocket.CLOSED) {
        socket.close();
      }
    });
  }

  open();
}

function bindEvents() {
  elements.speechToggle.addEventListener("click", () => {
    state.speechEnabled = !state.speechEnabled;
    writeStorage(STORAGE_KEYS.speechEnabled, state.speechEnabled);
    if (!state.speechEnabled && speechSupported) {
      window.speechSynthesis.cancel();
      setSpeakingState(false);
    } else {
      unlockBrowserSpeech();
    }
    renderSpeechControls();
  });

  elements.volumeSlider.addEventListener("input", () => {
    state.volumePercent = Number(elements.volumeSlider.value);
    writeStorage(STORAGE_KEYS.volume, state.volumePercent);
    unlockBrowserSpeech();
    renderSpeechControls();
  });

  elements.unlockAudioBtn.addEventListener("click", () => {
    unlockBrowserSpeech();
    const current = elements.letterDisplay.textContent?.trim();
    if (current && !elements.letterDisplay.classList.contains("is-placeholder")) {
      speakLetter(current);
    }
  });

  window.addEventListener(
    "pointerdown",
    () => {
      if (!elements.unlockAudioBtn.hidden) {
        unlockBrowserSpeech();
      }
    },
    { passive: true }
  );

  if (speechSupported) {
    selectPreferredVoice();
    window.speechSynthesis.addEventListener("voiceschanged", selectPreferredVoice);
  }
}

function init() {
  renderSpeechControls();
  bindEvents();
  connectDesktopSocket();
}

init();
