// Listener — sidebar UI driven by a stateful server.
//
// WebSocket protocol (in):
//   {type:"state",     state:"idle"|"starting"|"live"|"paused"|"stopping"|"finalizing",
//                      label, asr_model, live_diarize, session_id, session_dir,
//                      started_at, sample_rate, chunk_seconds, error, finalizing_ids}
//   {type:"sessions",  items:[{id,label,started_at,duration,n_segments,...}]}
//   {type:"level",     rms, peak, t}
//   {type:"active",    speakers:[...], t}
//   {type:"words",     speaker, words:[{start,end,text}], t}
//   {type:"segment",   segment:{start,end,speaker,text,words}}
//   {type:"toast",     kind, text}
//
// REST (out):
//   POST /api/control/start  body={label,asr_model,live_diarize,num_speakers}
//   POST /api/control/pause | resume | stop
//   GET  /api/sessions, /api/sessions/{id}
//   POST /api/sessions/{id}/reveal     (open in Finder)
//   DELETE /api/sessions/{id}
//
// Color palette mirrors src/listener/output/colors.py — keep in sync.

const PALETTE = [
  "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
  "#0891b2", "#db2777", "#65a30d", "#7c3aed", "#0d9488",
];

function colorFor(speaker) {
  if (!speaker || speaker === "Speaker ?") return "#71717a";
  const m = speaker.match(/\d+/);
  const idx = m ? (parseInt(m[0], 10) % PALETTE.length)
                : ([...speaker].reduce((a, c) => a + c.charCodeAt(0), 0) % PALETTE.length);
  return PALETTE[idx];
}

// ───── Voiceprint sigil ─────────────────────────────────────────────
// Mirror of src/listener/output/voiceprint.py — same shapes, patterns
// and visual axes so the live (hash-fallback) sigil and the post-stop
// (real-embedding) sigil look like the same family of icons.
const SIGIL_SHAPES = ["circle", "hexagon", "triangle", "square", "diamond", "blob"];
const SIGIL_PATTERNS = ["solid", "ring", "dot", "rings2", "rings3", "cross"];

// FNV-1a 32-bit hash → [0,1) float. Used only for the seed-derived sigil
// when no real embedding is available (live segments, etc.).
function _fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
function _hashFloats(seed, n) {
  const out = [];
  let counter = 0;
  while (out.length < n) {
    out.push(_fnv1a(`${seed}|${counter}`) / 0x100000000);
    counter += 1;
  }
  return out;
}
function _specFromSeed(seed) {
  const f = _hashFloats(seed || "fallback", 7);
  return {
    hue:        Math.floor(f[0] * 360) % 360,
    saturation: 35 + (Math.floor(f[1] * 50)),
    lightness:  40 + (Math.floor(f[2] * 25)),
    shape:      SIGIL_SHAPES[Math.floor(f[3] * SIGIL_SHAPES.length) % SIGIL_SHAPES.length],
    pattern:    SIGIL_PATTERNS[Math.floor(f[4] * SIGIL_PATTERNS.length) % SIGIL_PATTERNS.length],
    ring_count: 1 + Math.floor(f[5] * 4) % 4,
    rotation:   Math.floor(f[6] * 360) % 360,
  };
}

function _shapePath(shape, cx, cy, r) {
  if (shape === "circle") return `<circle cx="${cx}" cy="${cy}" r="${r.toFixed(2)}"/>`;
  if (shape === "square") {
    const s = r * 1.7;
    return `<rect x="${(cx - s/2).toFixed(2)}" y="${(cy - s/2).toFixed(2)}" `
         + `width="${s.toFixed(2)}" height="${s.toFixed(2)}" rx="2"/>`;
  }
  if (shape === "diamond") {
    return `<polygon points="${cx},${(cy-r).toFixed(2)} `
         + `${(cx+r).toFixed(2)},${cy} ${cx},${(cy+r).toFixed(2)} `
         + `${(cx-r).toFixed(2)},${cy}"/>`;
  }
  if (shape === "triangle") return _polygon(cx, cy, r, 3, -90);
  if (shape === "hexagon")  return _polygon(cx, cy, r, 6, 0);
  if (shape === "blob") {
    const pts = [];
    for (let i = 0; i < 12; i++) {
      const ang = 2 * Math.PI * i / 12;
      const rr = r * (i % 2 === 0 ? 0.95 : 0.78);
      pts.push(`${(cx + rr*Math.cos(ang)).toFixed(2)},${(cy + rr*Math.sin(ang)).toFixed(2)}`);
    }
    return `<polygon points="${pts.join(" ")}"/>`;
  }
  return `<circle cx="${cx}" cy="${cy}" r="${r.toFixed(2)}"/>`;
}
function _polygon(cx, cy, r, sides, rotationDeg) {
  const pts = [];
  const phi = rotationDeg * Math.PI / 180;
  for (let i = 0; i < sides; i++) {
    const ang = phi + 2 * Math.PI * i / sides;
    pts.push(`${(cx + r*Math.cos(ang)).toFixed(2)},${(cy + r*Math.sin(ang)).toFixed(2)}`);
  }
  return `<polygon points="${pts.join(" ")}"/>`;
}
function _patternPaths(pattern, cx, cy, r, ringCount, rotationDeg) {
  if (pattern === "solid") return "";
  if (pattern === "dot") {
    return `<circle cx="${cx}" cy="${cy}" r="${(r*0.30).toFixed(2)}" `
         + `stroke="none" fill="currentColor"/>`;
  }
  if (pattern === "ring" || pattern === "rings2" || pattern === "rings3") {
    const n = { ring: 1, rings2: 2, rings3: 3 }[pattern];
    let out = "";
    for (let i = 0; i < n; i++) {
      const rr = r * (0.95 - 0.30 * i);
      if (rr <= 1.0) break;
      out += `<circle cx="${cx}" cy="${cy}" r="${rr.toFixed(2)}"/>`;
    }
    return out;
  }
  if (pattern === "cross") {
    const ang = rotationDeg * Math.PI / 180;
    const dx = r * Math.cos(ang), dy = r * Math.sin(ang);
    let out =
      `<line x1="${(cx-dx).toFixed(2)}" y1="${(cy-dy).toFixed(2)}" `
      + `x2="${(cx+dx).toFixed(2)}" y2="${(cy+dy).toFixed(2)}"/>`
      + `<line x1="${(cx-dy).toFixed(2)}" y1="${(cy+dx).toFixed(2)}" `
      + `x2="${(cx+dy).toFixed(2)}" y2="${(cy-dx).toFixed(2)}"/>`;
    for (let i = 1; i < ringCount; i++) {
      const rr = r * (0.95 - 0.25 * i);
      if (rr > 1.0) out += `<circle cx="${cx}" cy="${cy}" r="${rr.toFixed(2)}"/>`;
    }
    return out;
  }
  return "";
}
function renderSigilSvg(spec, size = 18) {
  const cx = size / 2, cy = size / 2, r = size * 0.46;
  const hsl = `hsl(${spec.hue} ${spec.saturation}% ${spec.lightness}%)`;
  const innerL = Math.max(15, spec.lightness - 25);
  const hslInner = `hsl(${spec.hue} ${spec.saturation}% ${innerL}%)`;
  const body = _shapePath(spec.shape, cx, cy, r);
  const inner = _patternPaths(spec.pattern, cx, cy, r * 0.55, spec.ring_count, spec.rotation);
  return `<svg class="sigil" xmlns="http://www.w3.org/2000/svg" `
       + `viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" aria-hidden="true">`
       + `<g fill="${hsl}">${body}</g>`
       + `<g fill="none" stroke="${hslInner}" stroke-width="1.2" stroke-linecap="round">${inner}</g>`
       + `</svg>`;
}

// state.sigils: { sessionId: { speakerLabel: spec } } — populated from
// transcript.json on detail load. Live segments fall back to the seeded
// hash sigil derived from the speaker label.
state.sigils = {};
function sigilSpecFor(speaker, sessionId) {
  const map = sessionId ? state.sigils[sessionId] : null;
  if (map && map[speaker]) return map[speaker];
  return _specFromSeed(speaker || "unknown");
}
function sigilSvgFor(speaker, sessionId, size) {
  return renderSigilSvg(sigilSpecFor(speaker, sessionId), size || 18);
}
function fmtClock(s) {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return `${String(h).padStart(2,"0")}:${String(m).padStart(2,"0")}:${String(sec).padStart(2,"0")}`;
}
function fmtDuration(s) {
  if (!s || s < 60) return `${Math.round(s || 0)}s`;
  const m = Math.floor(s / 60), rem = Math.round(s % 60);
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}
function fmtWhen(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  const now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  const opts = sameDay
    ? { hour: "2-digit", minute: "2-digit" }
    : { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" };
  return d.toLocaleString(undefined, opts);
}
function rmsToDb(r) { return r <= 0 ? -100 : 20 * Math.log10(r); }

const $ = (id) => document.getElementById(id);

// ───── State ──────────────────────────────────────────────────────────
const state = {
  // server view
  server: { state: "idle" },     // last full state snapshot from server
  sessions: [],                  // sessions list
  // UI selection
  selectedId: null,              // which session the user is viewing
  newFormOpen: false,
  // live data (only meaningful when server.state ∈ live/paused)
  liveSegments: [],              // mirror of broadcast segments for the active session
  liveSpeakers: new Map(),       // spk → chip element
  activeSpeakers: new Set(),
  meter: { peak: 0, peakHoldUntil: 0 },
  beat: { value: 0, target: 0 },
  scroll: { stickToBottom: true },
  // connection
  connected: false,
};

// ───── WebSocket ──────────────────────────────────────────────────────
function connect() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/stream`);
  ws.onopen = () => { state.connected = true; renderConnectionStatus(); };
  ws.onmessage = (ev) => {
    try { dispatch(JSON.parse(ev.data)); }
    catch (e) { console.error("bad msg", e, ev.data); }
  };
  ws.onclose = () => {
    state.connected = false;
    renderConnectionStatus();
    setTimeout(connect, 1500);
  };
  ws.onerror = () => { try { ws.close(); } catch (_) {} };
}

function dispatch(msg) {
  switch (msg.type) {
    case "state":    return applyState(msg);
    case "sessions": return applySessions(msg.items || []);
    case "level":    return applyLevel(msg);
    case "active":   return applyActive(msg);
    case "words":    return applyWords(msg);
    case "segment":  return applySegment(msg);
    case "toast":    return showToast(msg.kind, msg.text);
    case "ping":     return; // server heartbeat — ignore
    default: console.debug("unknown", msg);
  }
}

function renderConnectionStatus() {
  // We rely on the status pill in the topbar (and an idle-screen reconnect
  // hint) instead of a popup banner. The banner gets confusing when the WS
  // briefly drops during heavy server work (e.g. pyannote finalization).
  const banner = $("disconnect-banner");
  if (banner) banner.hidden = true;
  renderTopbar();
}

// ───── State application ──────────────────────────────────────────────
function applyState(msg) {
  const prev = state.server || {};
  state.server = msg;

  // When a new session starts, clear the live mirror.
  if (msg.session_id && msg.session_id !== prev.session_id) {
    state.liveSegments = [];
    state.liveSpeakers.clear();
    state.activeSpeakers.clear();
    document.getElementById("live-transcript").innerHTML = "";
    document.getElementById("speakers-list").innerHTML =
      '<span class="speakers-empty">no speakers detected yet</span>';
    document.getElementById("ticker").innerHTML =
      '<span class="ticker-placeholder">waiting for speech…</span>';
  }

  // Auto-select the live session when one starts.
  const live = ["starting", "live", "paused", "stopping", "finalizing"].includes(msg.state);
  if (live && msg.session_id) {
    state.selectedId = msg.session_id;
  }
  // If the previously-active session just transitioned to idle, keep it
  // selected so the user lands on the review view.
  if (!live && prev.session_id && state.selectedId === prev.session_id) {
    // selectedId stays put; review view will pick up the saved files.
  }
  renderAll();
}

function applySessions(items) {
  const prevSel = state.sessions.find(x => x.id === state.selectedId);
  state.sessions = items;
  renderSidebar();
  renderMain();
  // If the currently-viewed session changed (e.g. finalization completed and
  // the transcript is now on disk), refetch its detail to refresh the body.
  const newSel = items.find(x => x.id === state.selectedId);
  if (newSel && state.selectedId && !newSel.active) {
    const finalizingChanged = (prevSel?.finalizing && !newSel.finalizing);
    const segsChanged = (prevSel?.n_segments !== newSel.n_segments);
    if (finalizingChanged || segsChanged || !prevSel) {
      loadSessionDetail(state.selectedId);
    }
  }
}

// ───── Sidebar render ────────────────────────────────────────────────
function renderSidebar() {
  const ul = $("sessions-list");
  ul.innerHTML = "";
  if (!state.sessions.length) {
    const li = document.createElement("li");
    li.className = "sessions-empty";
    li.textContent = "no sessions yet";
    ul.appendChild(li);
    return;
  }
  for (const s of state.sessions) {
    const li = document.createElement("li");
    li.className = "session-item";
    li.dataset.id = s.id;
    li.dataset.selected = (state.selectedId === s.id) ? "true" : "false";
    li.dataset.active = s.active ? "true" : "false";
    li.dataset.finalizing = s.finalizing ? "true" : "false";

    const name = (s.label || "(unlabeled)");
    const when = fmtWhen(s.started_at);
    const dur = fmtDuration(s.duration);
    const meta = [];
    if (s.active) meta.push(`<span class="badge badge-active">live</span>`);
    if (s.finalizing && !s.active) meta.push(`<span class="badge badge-finalizing">finalizing</span>`);
    meta.push(dur);
    if (s.n_segments) meta.push(`${s.n_segments} seg`);
    if (s.n_speakers) meta.push(`${s.n_speakers} spkr`);

    li.innerHTML = `
      <div class="session-row1">
        <span class="session-name"></span>
        <span class="session-when"></span>
      </div>
      <div class="session-row2">${meta.join(" · ")}</div>
    `;
    li.querySelector(".session-name").textContent = name;
    li.querySelector(".session-when").textContent = when;
    li.addEventListener("click", () => selectSession(s.id));
    ul.appendChild(li);
  }
}

function selectSession(id) {
  state.selectedId = id;
  // Close mobile sidebar after selection.
  document.body.dataset.sidebarOpen = "false";
  renderAll();
  // For non-active sessions, fetch full detail (transcript JSON).
  const s = state.sessions.find(x => x.id === id);
  if (s && !s.active) loadSessionDetail(id);
}

async function loadSessionDetail(id) {
  try {
    const r = await fetch(`/api/sessions/${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    if (state.selectedId !== id) return;  // user moved on
    renderReviewFromDetail(data);
  } catch (e) {
    console.warn("detail load failed", e);
    showToast("error", "Couldn't load session");
  }
}

// ───── Main pane render orchestrator ─────────────────────────────────
function renderAll() {
  renderTopbar();
  renderMain();
  renderSidebar();
}

function renderTopbar() {
  const tb = $("topbar");
  const sv = state.server;
  // Show topbar whenever a session is selected or a session is active.
  const showTopbar = !!(state.selectedId || sv.session_id);
  tb.hidden = !showTopbar;
  if (!showTopbar) return;

  const selSession = state.sessions.find(x => x.id === state.selectedId);
  const isLiveCurrent = sv.session_id && sv.session_id === state.selectedId;
  // "Active" here means the clock is still running. Once the server stops
  // capturing audio (stopping/finalizing/idle) we display the recorded
  // duration of the WAV instead of letting wallclock keep ticking.
  const isActiveNow = isLiveCurrent && ["starting", "live", "paused"].includes(sv.state);

  const label = isLiveCurrent ? (sv.label || "(unlabeled)")
                              : (selSession?.label || "(unlabeled)");

  let elapsed = 0;
  if (isActiveNow && sv.started_at) {
    elapsed = (Date.now() - Date.parse(sv.started_at)) / 1000;
  } else if (selSession) {
    elapsed = selSession.duration || 0;
  }

  $("session-label").textContent = label;
  $("session-elapsed").textContent = fmtClock(elapsed);

  const modelEl = $("model-name");
  if (isLiveCurrent && sv.asr_model) {
    modelEl.textContent = sv.asr_model;
    modelEl.hidden = false;
  } else {
    modelEl.hidden = true;
  }

  const diarEl = $("diar-mode");
  if (isLiveCurrent) {
    diarEl.hidden = false;
    diarEl.textContent = sv.live_diarize ? "live diarization" : "diarize on stop";
    diarEl.className = "diar-mode " + (sv.live_diarize ? "diar-live" : "diar-deferred");
  } else {
    diarEl.hidden = true;
  }

  const statusEl = $("status");
  if (!state.connected) {
    statusEl.textContent = "○ disconnected";
    statusEl.className = "status status-disconnected";
  } else if (isLiveCurrent) {
    const map = {
      starting:   ["● starting",   "status-finalizing"],
      live:       ["● live",       "status-live"],
      paused:     ["❚❚ paused",    "status-paused"],
      stopping:   ["■ stopping",   "status-stopping"],
      finalizing: ["… finalizing", "status-finalizing"],
    };
    const [text, cls] = map[sv.state] || ["● live", "status-live"];
    statusEl.textContent = text;
    statusEl.className = "status " + cls;
  } else {
    statusEl.textContent = "saved";
    statusEl.className = "status status-idle";
  }
}

// Tick the elapsed clock once a second.
setInterval(renderTopbar, 1000);

function renderMain() {
  const sv = state.server;
  const isLiveCurrent = sv.session_id && sv.session_id === state.selectedId;
  const showLive = isLiveCurrent && ["starting", "live", "paused"].includes(sv.state);
  const showReview = !!state.selectedId && !showLive;
  const showIdle = !state.selectedId && sv.state === "idle";

  $("idle-screen").hidden  = !showIdle;
  $("live-view").hidden    = !showLive;
  $("review-view").hidden  = !showReview;

  document.body.dataset.paused = (sv.state === "paused") ? "true" : "false";
  $("btn-pause").dataset.paused = (sv.state === "paused") ? "true" : "false";
  $("btn-pause").disabled = !["live", "paused"].includes(sv.state);
  $("btn-stop").disabled  = !["live", "paused"].includes(sv.state);

  // Speakers note (deferred diarization)
  $("speakers-note").hidden = !!sv.live_diarize;

  if (showReview) {
    const sel = state.sessions.find(x => x.id === state.selectedId);
    if (sel) renderReviewFromSummary(sel);
    // Detailed transcript loaded async via loadSessionDetail.
  }
}

// ───── Live data plumbing (level, active, words, segment) ────────────
function applyLevel(msg) {
  const dbRms = rmsToDb(msg.rms);
  const dbPeak = rmsToDb(msg.peak);
  const visRms  = Math.max(0, Math.min(1, (dbRms  + 60) / 60));
  const visPeak = Math.max(0, Math.min(1, (dbPeak + 60) / 60));

  $("meter-bar").style.width = (visRms * 100).toFixed(1) + "%";
  const now = performance.now();
  if (visPeak > state.meter.peak || now > state.meter.peakHoldUntil) {
    state.meter.peak = visPeak;
    state.meter.peakHoldUntil = now + 1200;
    $("meter-peak").style.left = (visPeak * 100).toFixed(1) + "%";
  }
  $("meter-readout").textContent = isFinite(dbPeak) ? `${dbPeak.toFixed(1)} dB` : "—";
  state.beat.target = Math.pow(visRms, 0.7);
}

function animateLoop() {
  const now = performance.now();
  if (now > state.meter.peakHoldUntil && state.meter.peak > 0) {
    state.meter.peak = Math.max(0, state.meter.peak - 0.005);
    $("meter-peak").style.left = (state.meter.peak * 100).toFixed(1) + "%";
  }
  const b = state.beat;
  const k = b.target > b.value ? 0.35 : 0.06;
  b.value += (b.target - b.value) * k;
  b.target *= 0.92;
  document.documentElement.style.setProperty("--beat", b.value.toFixed(3));
  requestAnimationFrame(animateLoop);
}
requestAnimationFrame(animateLoop);

function ensureSpeakerChip(speaker) {
  if (state.liveSpeakers.has(speaker)) return state.liveSpeakers.get(speaker);
  const list = $("speakers-list");
  const placeholder = list.querySelector(".speakers-empty");
  if (placeholder) placeholder.remove();
  const chip = document.createElement("div");
  chip.className = "speaker-chip";
  chip.dataset.active = "false";
  chip.style.setProperty("--speaker", colorFor(speaker));
  chip.innerHTML = `<span class="speaker-dot"></span><span class="speaker-name"></span>`;
  chip.querySelector(".speaker-name").textContent = speaker;
  list.appendChild(chip);
  const entry = { chipEl: chip, color: colorFor(speaker) };
  state.liveSpeakers.set(speaker, entry);
  return entry;
}

function applyActive(msg) {
  const incoming = new Set(msg.speakers || []);
  for (const spk of incoming) ensureSpeakerChip(spk);
  for (const [spk, entry] of state.liveSpeakers) {
    entry.chipEl.dataset.active = incoming.has(spk) ? "true" : "false";
  }
  state.activeSpeakers = incoming;
  updateBeatColor();
}

function updateBeatColor(preferSpeaker) {
  let spk = preferSpeaker;
  if (!spk && state.activeSpeakers.size) spk = [...state.activeSpeakers][0];
  if (!spk && state.liveSpeakers.size)   spk = [...state.liveSpeakers.keys()][0];
  const c = spk ? colorFor(spk) : "#2563eb";
  document.documentElement.style.setProperty("--beat-color", c);
}

function startTickerForSpeaker(speaker) {
  const ticker = $("ticker");
  ticker.innerHTML = "";
  ticker.style.setProperty("--speaker", colorFor(speaker));
  const sp = document.createElement("span");
  sp.className = "ticker-speaker";
  sp.textContent = speaker + ":";
  ticker.appendChild(sp);
}

function applyWords(msg) {
  startTickerForSpeaker(msg.speaker);
  if (msg.speaker && msg.speaker !== "Speaker ?") updateBeatColor(msg.speaker);
  const words = msg.words || [];
  if (!words.length) return;
  const totalAudio = (words[words.length - 1].end - words[0].start) || 1;
  const wallSpan = Math.min(2000, Math.max(400, totalAudio * 250));
  const t0 = words[0].start;
  for (const w of words) {
    const frac = totalAudio > 0 ? (w.start - t0) / totalAudio : 0;
    const delay = Math.max(0, frac * wallSpan);
    setTimeout(() => {
      const span = document.createElement("span");
      span.className = "ticker-word";
      span.textContent = w.text;
      $("ticker").appendChild(span);
      const tk = $("ticker");
      while (tk.children.length > 51) tk.children[1].remove();
    }, delay);
  }
}

function renderSegmentEl(seg, opts) {
  const sessionId = (opts && opts.sessionId) || null;
  const reviewMode = !!(opts && opts.reviewMode);
  const el = document.createElement("article");
  el.className = "segment";
  el.style.setProperty("--speaker", colorFor(seg.speaker));
  el.innerHTML = `
    <div class="meta">
      <span class="sigil-wrap"></span>
      <span class="speaker"></span>
      <button class="speaker-enroll" type="button" hidden
              title="Enroll this voice as a profile">+ name</button>
      <span class="ts"></span>
    </div>
    <div class="text"></div>
  `;
  el.querySelector(".sigil-wrap").innerHTML = sigilSvgFor(seg.speaker, sessionId);
  el.querySelector(".speaker").textContent = seg.speaker;
  el.querySelector(".ts").textContent = fmtClock(seg.start);
  el.querySelector(".text").textContent = seg.text;
  // Enrollment affordance: only in review pane, only for unnamed speakers.
  if (reviewMode && sessionId && /^Speaker \d+$/.test(seg.speaker)) {
    const btn = el.querySelector(".speaker-enroll");
    btn.hidden = false;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      enrollSpeakerFromSegment(sessionId, seg.speaker);
    });
  }
  return el;
}

async function enrollSpeakerFromSegment(sessionId, speakerLabel) {
  const name = window.prompt(
    `Who is ${speakerLabel}?\n\nName they\u2019ll appear under in future sessions:`
  );
  if (!name || !name.trim()) return;
  try {
    await postJson("/api/profiles/from-session", {
      session_id: sessionId,
      speaker_label: speakerLabel,
      name: name.trim(),
    });
    showToast("success",
      `Saved \u201C${name.trim()}\u201D \u2014 future sessions will recognize this voice`);
    // Refresh profile cache so the sidebar updates.
    if (typeof loadProfiles === "function") loadProfiles();
  } catch (e) {
    showToast("error", `Couldn\u2019t enroll: ${e.message}`);
  }
}

// state.profiles: array of profile dicts {id, name, enrolled_at, ...}.
state.profiles = [];
async function loadProfiles() {
  try {
    const r = await fetch("/api/profiles");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    state.profiles = data.items || [];
    renderProfiles();
  } catch (e) {
    console.warn("profiles load failed", e);
  }
}
function renderProfiles() {
  const root = document.getElementById("profiles-list");
  if (!root) return;
  root.innerHTML = "";
  if (!state.profiles.length) {
    root.innerHTML = `<li class="profiles-empty">no profiles yet \u2014
      use \u201C+ name\u201D next to a speaker in a saved session</li>`;
    return;
  }
  for (const p of state.profiles) {
    const li = document.createElement("li");
    li.className = "profile-item";
    li.innerHTML = `
      <span class="profile-name"></span>
      <span class="profile-meta"></span>
      <button class="profile-rename" type="button" title="Rename">✎</button>
      <button class="profile-delete" type="button" title="Delete">×</button>
    `;
    li.querySelector(".profile-name").textContent = p.name;
    const meta = [];
    if (p.match_count) meta.push(`${p.match_count} match${p.match_count===1?"":"es"}`);
    if (p.enrollment_seconds) meta.push(`${Math.round(p.enrollment_seconds)}s enrolled`);
    li.querySelector(".profile-meta").textContent = meta.join(" \u00b7 ");
    li.querySelector(".profile-rename").addEventListener("click", async () => {
      const n = window.prompt("Rename profile", p.name);
      if (!n || !n.trim()) return;
      try {
        const r = await fetch(`/api/profiles/${encodeURIComponent(p.id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: n.trim() }),
        });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        loadProfiles();
      } catch (e) { showToast("error", e.message); }
    });
    li.querySelector(".profile-delete").addEventListener("click", async () => {
      if (!confirm(`Delete profile \u201C${p.name}\u201D?`)) return;
      try {
        const r = await fetch(`/api/profiles/${encodeURIComponent(p.id)}`, { method: "DELETE" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        loadProfiles();
      } catch (e) { showToast("error", e.message); }
    });
    root.appendChild(li);
  }
}

function applySegment(msg) {
  const seg = msg.segment;
  ensureSpeakerChip(seg.speaker);
  state.liveSegments.push(seg);
  $("live-transcript").appendChild(renderSegmentEl(seg));
  scrollLiveIfPinned();
}

// ───── Live transcript scroll handling ──────────────────────────────
function scrollLiveIfPinned() {
  if (!state.scroll.stickToBottom) return;
  const pane = $("live-transcript-pane");
  requestAnimationFrame(() => { pane.scrollTop = pane.scrollHeight; });
}

(function setupLiveScroll() {
  const pane = $("live-transcript-pane");
  if (!pane) return;
  pane.addEventListener("scroll", () => {
    const dist = pane.scrollHeight - pane.scrollTop - pane.clientHeight;
    const atBottom = dist < 24;
    state.scroll.stickToBottom = atBottom;
    $("jump-bottom").hidden = atBottom;
  }, { passive: true });
  $("jump-bottom").addEventListener("click", () => {
    state.scroll.stickToBottom = true;
    pane.scrollTop = pane.scrollHeight;
    $("jump-bottom").hidden = true;
  });
})();

// ───── Review render ────────────────────────────────────────────────
function renderReviewFromSummary(s) {
  $("review-label").textContent = s.label || "(unlabeled)";
  $("review-when").textContent = fmtWhen(s.started_at);
  $("review-duration").textContent = fmtDuration(s.duration);
  const counts = [];
  if (s.n_segments) counts.push(`${s.n_segments} segments`);
  if (s.n_speakers) counts.push(`${s.n_speakers} speakers`);
  $("review-counts").textContent = counts.join(" · ") || "no transcript yet";
  // Only show "diarizing" spinner when the session is genuinely still
  // finalizing AND we don't yet have a transcript (n_segments==0).
  // Once segments exist, the work is done regardless of stale flags.
  const stillFinalizing = !!s.finalizing && (s.n_segments || 0) === 0;
  $("review-finalizing").hidden = !stillFinalizing;

  // Download links — wired up from the file list once detail loads.
  // Until then, hide them all.
  for (const id of ["dl-txt","dl-json","dl-vtt","dl-srt","dl-wav"]) $(id).hidden = true;
}

function renderReviewFromDetail(detail) {
  renderReviewFromSummary(detail);

  // Map of file name → anchor element.
  const linkMap = {
    "transcript.txt":  $("dl-txt"),
    "transcript.json": $("dl-json"),
    "transcript.vtt":  $("dl-vtt"),
    "transcript.srt":  $("dl-srt"),
    "audio.wav":       $("dl-wav"),
  };
  for (const f of (detail.files || [])) {
    const a = linkMap[f.name];
    if (!a) continue;
    a.href = f.url;
    a.download = `${detail.label || detail.id}_${f.name}`;
    a.hidden = false;
  }

  const root = $("review-transcript");
  root.innerHTML = "";
  const tx = detail.transcript;
  if (!tx || !tx.segments || !tx.segments.length) {
    if (detail.finalizing) {
      root.innerHTML = `<p style="color:var(--fg-muted);text-align:center;padding:2rem">
        Diarizing speakers… transcripts will appear here when ready.</p>`;
    } else {
      root.innerHTML = `<p style="color:var(--fg-muted);text-align:center;padding:2rem">
        No transcript saved for this session.</p>`;
    }
    return;
  }
  // Cache per-speaker sigils derived from real embeddings (when present)
  // so renderSegmentEl can paint the same icon used in the title bar.
  if (tx.sigils && detail.id) {
    state.sigils[detail.id] = tx.sigils;
  }
  for (const seg of tx.segments) {
    root.appendChild(renderSegmentEl(seg, { sessionId: detail.id, reviewMode: true }));
  }
}

// ───── Toasts ────────────────────────────────────────────────────────
function showToast(kind, text) {
  const t = document.createElement("div");
  t.className = "toast";
  t.dataset.kind = kind || "info";
  t.textContent = text;
  $("toasts").appendChild(t);
  setTimeout(() => {
    t.style.transition = "opacity 0.3s";
    t.style.opacity = "0";
    setTimeout(() => t.remove(), 320);
  }, 4500);
}

// ───── Controls ─────────────────────────────────────────────────────
async function postJson(path, body) {
  const r = await fetch(path, {
    method: body === undefined ? "POST" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? null : JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = "";
    try { detail = (await r.json()).detail || ""; } catch (_) {}
    throw new Error(`HTTP ${r.status} ${detail}`);
  }
  return r.json();
}

function openNewForm() {
  state.newFormOpen = true;
  $("new-form").hidden = false;
  $("new-label").focus();
  $("btn-new").disabled = true;
}
function closeNewForm() {
  state.newFormOpen = false;
  $("new-form").hidden = true;
  $("btn-new").disabled = false;
}

async function startNewSession(e) {
  e?.preventDefault?.();
  const label = $("new-label").value.trim();
  const asr_model = $("new-model").value;
  const live_diarize = $("new-live-diarize").checked;
  const speakersRaw = $("new-speakers").value.trim();
  const num_speakers = speakersRaw ? Math.max(1, parseInt(speakersRaw, 10) || 0) : null;
  try {
    await postJson("/api/control/start", { label, asr_model, live_diarize, num_speakers });
    closeNewForm();
    showToast("success", "Session started");
  } catch (e) {
    showToast("error", `Couldn't start: ${e.message}`);
  }
}

function togglePause() {
  const sv = state.server;
  if (sv.state === "live")   postJson("/api/control/pause").catch(e => showToast("error", e.message));
  else if (sv.state === "paused") postJson("/api/control/resume").catch(e => showToast("error", e.message));
}

function stopSession() {
  if (!confirm("Stop the session and finalize the transcript?")) return;
  postJson("/api/control/stop").catch(e => showToast("error", e.message));
}

async function revealSession() {
  if (!state.selectedId) return;
  try {
    await postJson(`/api/sessions/${encodeURIComponent(state.selectedId)}/reveal`);
  } catch (e) {
    showToast("error", `Couldn't open: ${e.message}`);
  }
}

async function deleteSession() {
  if (!state.selectedId) return;
  const sel = state.sessions.find(s => s.id === state.selectedId);
  const name = sel?.label || state.selectedId;
  if (!confirm(`Delete session "${name}"? This removes audio.wav and transcripts permanently.`)) return;
  try {
    await fetch(`/api/sessions/${encodeURIComponent(state.selectedId)}`, { method: "DELETE" });
    showToast("success", "Session deleted");
    state.selectedId = null;
    renderAll();
  } catch (e) {
    showToast("error", `Delete failed: ${e.message}`);
  }
}

(function setupControls() {
  $("btn-new").addEventListener("click", openNewForm);
  $("btn-new-idle").addEventListener("click", openNewForm);
  $("btn-cancel-new").addEventListener("click", closeNewForm);
  $("new-form").addEventListener("submit", startNewSession);
  $("btn-pause").addEventListener("click", togglePause);
  $("btn-stop").addEventListener("click", stopSession);
  $("btn-reveal").addEventListener("click", revealSession);
  $("btn-delete").addEventListener("click", deleteSession);

  // Mobile sidebar toggle.
  $("sidebar-toggle").addEventListener("click", () => {
    const open = document.body.dataset.sidebarOpen === "true";
    document.body.dataset.sidebarOpen = open ? "false" : "true";
    $("sidebar-toggle").setAttribute("aria-expanded", open ? "false" : "true");
  });

  // Spacebar = pause toggle (when not focused on input).
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space") return;
    const t = e.target;
    const tag = t && t.tagName ? t.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || (t && t.isContentEditable)) return;
    if (state.newFormOpen) return;
    e.preventDefault();
    togglePause();
  });

  // Escape closes the new-session form.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.newFormOpen) closeNewForm();
  });
})();

connect();
renderAll();
