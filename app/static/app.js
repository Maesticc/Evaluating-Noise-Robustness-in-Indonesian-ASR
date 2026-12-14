// Live Transcribe client: microphone -> WebSocket (16 kHz float32 chunks) -> partial/final transcripts.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmtTime = (sec) => {
  const s = Math.max(0, Math.floor(sec));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
};
const HISTORY_KEY = 'live-transcribe-history';

const state = {
  model: 'whisper', models: [], ws: null, ctx: null, stream: null, node: null,
  recording: false, startedAt: 0, timer: null,
  segments: new Map(),          // id -> {start, text, final, meta}
  lastTranscript: '', levelBuf: new Float32Array(0),
};

function toast(msg) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove('show'), 2600);
}

/* ---------------------------------------------------------------- tabs */
$('tabs').addEventListener('click', (e) => {
  const b = e.target.closest('.tab'); if (!b) return;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === b));
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${b.dataset.view}`));
  if (b.dataset.view === 'history') renderHistory();
});

/* ---------------------------------------------------------------- models */
async function loadModels() {
  try {
    const r = await (await fetch('/api/models')).json();
    state.models = r.models;
    $('device-tag').textContent = `inference lokal · ${r.device}`;
  } catch { state.models = [{ key: 'whisper', label: 'Whisper' }]; }
  const usable = state.models.filter((m) => !m.unavailable);
  if (!usable.some((m) => m.key === state.model) && usable.length) state.model = usable[0].key;
  renderChips();
}
function renderChips() {
  $('model-chips').innerHTML = $('file-model-chips').innerHTML = state.models.map((m) =>
    `<button class="chip ${m.key === state.model ? 'active' : ''} ${m.trained ? 'trained' : ''}" data-key="${m.key}" title="${esc(m.unavailable || (m.trained ? 'Model CNN-BiLSTM-CTC hasil training tim (checkpoint terbaik)' : ''))}"
      ${state.recording || m.unavailable ? 'disabled' : ''}>${esc(m.label)}${m.unavailable ? ' · belum tersedia' : ''}</button>`).join('');
}
['model-chips', 'file-model-chips'].forEach((id) => $(id).addEventListener('click', (e) => {
  const b = e.target.closest('.chip'); if (!b || state.recording) return;
  state.model = b.dataset.key; renderChips();
}));

/* ---------------------------------------------------------------- recording */
$('rec-btn').addEventListener('click', () => {
  if (state.busy) return;                 // model loading or session saving: ignore clicks
  state.recording ? stop() : start();
});

// busy = the button cannot be pressed (model loading, or the last segment is being finished)
function setBusy(on, label) {
  state.busy = on;
  const btn = $('rec-btn');
  btn.classList.toggle('busy', on);
  btn.disabled = on;
  btn.title = on ? (label || 'Tunggu sebentar…') : (state.recording ? 'Berhenti' : 'Mulai merekam');
  if (label) setStatus(label);
}

async function start() {
  setBusy(true, 'Memuat model…');
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: true },
    });
  } catch (err) {
    setBusy(false, 'Idle'); toast('Izin mikrofon ditolak.'); return;
  }
  state.ready = false; state.backlog = [];
  try {
    await startAudio();                   // capture now: speech said while the model loads is kept
  } catch (err) {
    teardownAudio(); setBusy(false, 'Error'); toast('Mikrofon tidak dapat dibuka.'); return;
  }
  setBusy(true, 'Memuat model… boleh mulai bicara');
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  state.ws = ws;
  ws.onopen = () => ws.send(JSON.stringify({ type: 'start', model: state.model, participant: $('participant').value.trim(), task: $('task').value, save_audio: $('save-audio').checked }));
  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
  ws.onclose = () => {
    if (state.ws !== ws) return;          // a newer session owns the button
    if (state.recording || state.busy) { teardownAudio(); setRecording(false); setBusy(false, 'Idle'); toast('Koneksi ke server terputus.'); }
    state.ws = null;
  };
  ws.onerror = () => { setBusy(false, 'Error'); toast('Server tidak dapat dihubungi.'); teardownAudio(); };
}

async function startAudio() {
  // a 16 kHz context lets the browser resample with an anti-aliasing filter (the worklet ratio becomes 1);
  // browsers that cannot connect a microphone to a 16 kHz context fall back to the device rate
  let src;
  try {
    state.ctx = new AudioContext({ sampleRate: 16000 });
    src = state.ctx.createMediaStreamSource(state.stream);
  } catch (err) {
    state.ctx?.close();
    state.ctx = new AudioContext();
    src = state.ctx.createMediaStreamSource(state.stream);
  }
  await state.ctx.audioWorklet.addModule('/static/capture-worklet.js');
  state.node = new AudioWorkletNode(state.ctx, 'capture-processor');
  state.node.port.onmessage = (e) => {
    const chunk = e.data;
    if (state.ready && state.ws && state.ws.readyState === 1) state.ws.send(chunk.buffer);
    else if (state.backlog && state.backlog.length < 600) state.backlog.push(chunk);   // up to 60 s
    pushLevel(chunk);
  };
  src.connect(state.node);
}

function teardownAudio() {
  state.ready = false; state.backlog = [];
  state.node?.disconnect(); state.node = null;
  state.ctx?.close(); state.ctx = null;
  state.stream?.getTracks().forEach((t) => t.stop()); state.stream = null;
}

function stop() {
  // stop the mic and the UI at once; the server finishes the last segment in the background
  teardownAudio();
  setRecording(false);
  setBusy(true, 'Menyelesaikan…');
  state.ws?.send(JSON.stringify({ type: 'stop' }));
}

function setRecording(on) {
  state.recording = on;
  $('rec-btn').classList.toggle('on', on);
  document.body.classList.toggle('recording', on);
  $('live-pill').textContent = on ? 'Mendengarkan' : 'Mic off';
  renderChips();
  clearInterval(state.timer);
  if (on) {
    state.startedAt = performance.now();
    state.timer = setInterval(() => {
      const t = fmtTime((performance.now() - state.startedAt) / 1000);
      $('v-dur').textContent = t; $('dock-time').textContent = t;
    }, 250);
  }
}
function setStatus(s) { $('v-status').textContent = s; }

/* ---------------------------------------------------------------- server events */
async function onEvent(ev) {
  switch (ev.type) {
    case 'loading': setStatus('Memuat model'); break;
    case 'ready':
      resetBoard();
      $('session-name').textContent = ev.label;
      $('device-tag').textContent = `inference lokal · ${ev.device} · load ${ev.load_sec}s · mic ${state.ctx ? state.ctx.sampleRate / 1000 : '?'} kHz`;
      state.ready = true;
      (state.backlog || []).forEach((c) => state.ws?.send(c.buffer));
      state.backlog = [];
      setBusy(false);
      setRecording(true); setStatus('Listening');
      break;
    case 'segment_start': upsertSegment(ev.segment_id, { start: ev.start_sec, text: '', final: false }); setStatus('Speech'); break;
    case 'partial':
      upsertSegment(ev.segment_id, { start: ev.start_sec, text: ev.text, final: false, meta: ev });
      updateVitals(ev); break;
    case 'final':
      upsertSegment(ev.segment_id, { start: ev.start_sec, text: ev.text, final: true, meta: ev });
      updateVitals(ev); setStatus(state.recording ? 'Listening' : 'Idle'); break;
    case 'segment_drop': removeSegment(ev.segment_id); setStatus('Listening'); break;
    case 'summary':
      setRecording(false); setBusy(false, 'Selesai');
      state.lastTranscript = ev.transcript;
      state.lastSessionFile = ev.session_file;
      saveHistory(ev);
      state.ws?.close(); state.ws = null;
      toast(`Sesi tersimpan · ${ev.summary.words} kata`);
      break;
    case 'error':
      setRecording(false); teardownAudio(); setBusy(false, 'Error');
      state.ws?.close(); state.ws = null;
      console.error(ev.message);
      toast(ev.message.length > 160 ? `…${ev.message.slice(-160)}` : ev.message);
      break;
  }
}

function updateVitals(ev) {
  if (ev.first_partial_latency_ms != null) $('v-first').textContent = Math.round(ev.first_partial_latency_ms);
  $('v-proc').textContent = Math.round(ev.proc_ms);
  if (ev.rtf != null) $('v-rtf').textContent = ev.rtf.toFixed(2);
}

/* ---------------------------------------------------------------- timeline */
function resetBoard() {
  state.segments.clear();
  $('track').innerHTML = '';
  $('dock').innerHTML = '';
  ['v-first', 'v-proc', 'v-rtf'].forEach((id) => { $(id).textContent = '–'; });
  $('v-words').textContent = '0'; $('seg-count').textContent = '0';
  renderTranscript();
}

function upsertSegment(id, data) {
  const seg = { ...(state.segments.get(id) || {}), ...data };
  state.segments.set(id, seg);
  let el = document.getElementById(`seg-${id}`);
  if (!el) {
    $('empty')?.remove();
    el = document.createElement('div');
    el.id = `seg-${id}`; el.className = 'seg';
    $('track').appendChild(el);
    const d = document.createElement('button');
    d.className = 'dock-item'; d.id = `dock-${id}`;
    d.onclick = () => el.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    $('dock').appendChild(d);
  }
  el.classList.toggle('partial', !seg.final);
  const m = seg.meta || {};
  const tags = seg.final
    ? [`<span class="tag dark">final</span>`,
       m.final_latency_ms != null ? `<span class="tag">latency ${Math.round(m.final_latency_ms)} ms</span>` : '',
       m.rtf != null ? `<span class="tag">RTF ${m.rtf.toFixed(2)}</span>` : '']
    : [`<span class="tag lime">live</span>`, m.proc_ms != null ? `<span class="tag">update ${Math.round(m.proc_ms)} ms</span>` : ''];
  el.innerHTML = `
    <span class="node"><svg><use href="#i-doc"/></svg></span><span class="stem"></span>
    <div class="seg-meta"><b>${fmtTime(seg.start)}</b>Segmen ${id + 1}${m.audio_sec ? ` · ${m.audio_sec.toFixed(1)} s` : ''}</div>
    <div class="seg-card"><p>${esc(seg.text) || '<span class="muted">…</span>'}</p><div class="seg-foot">${tags.join('')}</div></div>`;
  const dock = $(`dock-${id}`);
  const words = seg.text ? seg.text.split(/\s+/).length : 0;
  dock.className = `dock-item ${seg.final ? '' : 'live'}`;
  dock.innerHTML = `${fmtTime(seg.start)}${words ? `<sup>${words}</sup>` : ''}`;
  $('timeline').scrollLeft = $('timeline').scrollWidth;
  $('dock').scrollLeft = $('dock').scrollWidth;
  renderTranscript();
}

function removeSegment(id) {
  state.segments.delete(id);
  $(`seg-${id}`)?.remove(); $(`dock-${id}`)?.remove();
  renderTranscript();
}

function renderTranscript() {
  const segs = [...state.segments.values()].filter((s) => s.text);
  const finals = segs.filter((s) => s.final);
  $('v-words').textContent = finals.reduce((n, s) => n + s.text.split(/\s+/).length, 0);
  $('seg-count').textContent = finals.length;
  $('transcript').innerHTML = segs.length
    ? segs.map((s) => (s.final ? esc(s.text) : `<span class="partial-text">${esc(s.text)}</span>`)).join(' ')
    : '<span class="muted">Belum ada transkrip.</span>';
  $('transcript').scrollTop = $('transcript').scrollHeight;
}

function currentText() {
  return [...state.segments.values()].filter((s) => s.final && s.text).map((s) => s.text).join(' ');
}
$('btn-copy').onclick = async () => {
  const t = currentText(); if (!t) return toast('Belum ada transkrip.');
  await navigator.clipboard.writeText(t); toast('Transkrip disalin.');
};
$('btn-download').onclick = () => {
  const t = currentText(); if (!t) return toast('Belum ada transkrip.');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([t], { type: 'text/plain' }));
  a.download = `transkrip_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.txt`;
  a.click();
};
$('btn-clear').onclick = () => {
  if (state.recording || state.busy) return toast('Hentikan rekaman dulu.');
  resetBoard();
  $('track').innerHTML = '<div class="empty" id="empty">Tekan tombol <b>●</b> lalu mulai bicara.</div>';
  $('v-dur').textContent = '00:00'; $('dock-time').textContent = '00:00';
  $('session-name').textContent = 'Siap merekam';
  setStatus('Idle');
};

/* ---------------------------------------------------------------- waveform */
function pushLevel(chunk) {
  const keep = 16000 * 3;
  const merged = new Float32Array(Math.min(keep, state.levelBuf.length + chunk.length));
  const old = state.levelBuf.subarray(Math.max(0, state.levelBuf.length - (merged.length - chunk.length)));
  merged.set(old); merged.set(chunk, old.length);
  state.levelBuf = merged;
  let sum = 0; for (const v of chunk) sum += v * v;
  const db = 10 * Math.log10(sum / chunk.length + 1e-12);
  $('level').textContent = `${Math.round(db)} dBFS`;
}

function drawWave() {
  const c = $('wave'); const g = c.getContext('2d');
  const w = (c.width = c.clientWidth * devicePixelRatio); const h = (c.height = 90 * devicePixelRatio);
  g.clearRect(0, 0, w, h);
  const bars = 64; const buf = state.levelBuf; const step = Math.floor(16000 * 3 / bars);
  const bw = w / bars;
  // baseline grid like the reference chart
  g.strokeStyle = '#d6d5cf'; g.lineWidth = 1; g.setLineDash([3, 4]);
  g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke(); g.setLineDash([]);
  for (let i = 0; i < bars; i++) {
    const start = buf.length - (bars - i) * step;
    let peak = 0;
    if (start >= 0) for (let j = start; j < start + step; j += 8) peak = Math.max(peak, Math.abs(buf[j]));
    const amp = Math.min(1, Math.sqrt(peak) * 1.3);
    const bh = Math.max(3, amp * (h - 10));
    g.fillStyle = i > bars - 6 ? '#b9cc2a' : '#e3f55a';
    const x = i * bw + bw * 0.18;
    const y = (h - bh) / 2;
    g.beginPath(); g.roundRect(x, y, bw * 0.64, bh, bw * 0.3); g.fill();
  }
  requestAnimationFrame(drawWave);
}

/* ---------------------------------------------------------------- history */
function loadHistory() { try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; } }
function saveHistory(ev) {
  const h = loadHistory();
  const who = [$('participant').value.trim(), $('task').value].filter(Boolean).join(' · ');
  h.unshift({ id: Date.now(), at: new Date().toLocaleString('id-ID'), model: $('session-name').textContent + (who ? ` · ${who}` : ''),
              transcript: ev.transcript, summary: ev.summary, file: ev.session_file });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(h.slice(0, 50)));
}
function writeHistory(h) { localStorage.setItem(HISTORY_KEY, JSON.stringify(h)); }
const histName = (s) => s.name || s.model;

const histSelected = new Set();
function updateHistSelection() {
  const h = loadHistory();
  [...histSelected].forEach((id) => { if (!h.some((s) => s.id === id)) histSelected.delete(id); });
  const n = histSelected.size;
  $('btn-hist-del-sel').hidden = !n;
  $('hist-sel-label').textContent = `Hapus terpilih (${n})`;
  $('btn-hist-zip').lastChild.textContent = n ? `Download terpilih (${n})` : 'Download semua';
}
function renderHistory() {
  const h = loadHistory();
  $('btn-hist-clear').hidden = !h.length;
  $('btn-hist-zip').hidden = !h.some((s) => s.file);
  $('history-list').innerHTML = h.length ? h.map((s) =>
    `<div class="hist-item" data-id="${s.id}">
       <input type="checkbox" class="hist-check" data-act="select" title="Pilih" ${histSelected.has(s.id) ? 'checked' : ''}>
       <div class="hist-main"><b>${esc(histName(s))}</b>${s.score ? `<span class="hist-badge">WER ${s.score.wer}%</span>` : ''}<small>${esc(s.at)} · ${s.summary?.words ?? 0} kata</small></div>
       <div class="hist-actions">
         <button class="icon-btn" data-act="download" title="Download file sesi (.json)"><svg><use href="#i-down"/></svg></button>
         <button class="icon-btn" data-act="rename" title="Ganti nama"><svg><use href="#i-edit"/></svg></button>
         <button class="icon-btn danger" data-act="delete" title="Hapus dari riwayat"><svg><use href="#i-trash"/></svg></button>
       </div>
     </div>`).join('')
    : '<p class="muted">Belum ada sesi.</p>';
  updateHistSelection();
}
function clearHistoryDetail() {
  $('history-title').textContent = 'Pilih sesi';
  $('history-text').textContent = '';
  $('history-stats').innerHTML = '';
}
function showHistory(s) {
  $('history-title').textContent = `${histName(s)} · ${s.at}`;
  $('history-text').textContent = s.transcript || '(kosong)';
  const sm = s.summary || {};
  const p = (o) => (o ? `${Math.round(o.p50)} ms` : '–');
  const sc = s.score;
  const scoreStats = sc ? [['WER', `${sc.wer}%`, true], ['CER', `${sc.cer}%`, true], ['Substitusi', sc.substitutions],
                           ['Deletion', sc.deletions], ['Insertion', sc.insertions], ['Kata referensi', sc.ref_words]] : [];
  const sessionStats = sm.session_audio_sec === undefined ? [] : [
    ['Durasi audio', `${sm.session_audio_sec} s`], ['Segmen', sm.segments], ['Kata', sm.words],
    ['Latency awal (p50)', p(sm.first_partial_latency_ms)], ['Update (p50)', p(sm.partial_update_proc_ms)],
    ['Latency final (p50)', p(sm.final_latency_ms)], ['RTF rata-rata', sm.rtf_mean ?? '–']];
  $('history-stats').innerHTML = [...scoreStats, ...sessionStats]
    .map(([k, v, hl]) => `<div class="stat ${hl ? 'hl' : ''}"><small>${k}</small><b>${v}</b></div>`).join('')
    + (sc?.reference ? `<div class="stat" style="grid-column:1/-1"><small>Naskah referensi (evaluasi ${esc(sc.at || '')})</small><div class="hist-ref">${esc(sc.reference)}</div></div>` : '')
    + (s.file ? `<div class="stat" style="grid-column:1/-1"><small>File sesi</small><code>${esc(s.file)}</code></div>` : '')
    + `<div class="stat hist-audio" id="history-audio" hidden style="grid-column:1/-1"><small>Rekaman</small></div>`;
  showSessionAudio(s.file);
  state.lastTranscript = s.transcript;
  state.lastSessionFile = s.file;
}
// In-app player for sessions recorded with "Simpan audio" (a compressed MP3 copy; the WAV stays untouched)
async function showSessionAudio(file) {
  const box = $('history-audio');
  if (!box || !file) return;
  const src = `/api/session-audio?file=${encodeURIComponent(file)}`;
  try {
    const res = await fetch(src, { method: 'HEAD' });
    if (!res.ok || $('history-audio') !== box) return;   // no recording, or another session was opened
  } catch { return; }
  const audio = document.createElement('audio');
  audio.controls = true; audio.preload = 'none'; audio.src = src;
  box.appendChild(audio); box.hidden = false;
}
$('history-list').addEventListener('click', (e) => {
  const item = e.target.closest('.hist-item'); if (!item) return;
  const id = Number(item.dataset.id);
  const h = loadHistory();
  const idx = h.findIndex((x) => x.id === id); if (idx < 0) return;
  const act = e.target.closest('[data-act]')?.dataset.act;
  if (act === 'select') {
    if (e.target.checked) histSelected.add(id); else histSelected.delete(id);
    updateHistSelection();
    return;
  }
  if (act === 'rename') {
    const name = prompt('Nama baru untuk sesi ini:', histName(h[idx]));
    if (name === null) return;
    h[idx].name = name.trim() || undefined;
    writeHistory(h); renderHistory();
    const again = document.querySelector(`.hist-item[data-id="${id}"]`);
    again?.classList.add('active'); showHistory(h[idx]);
    return;
  }
  if (act === 'download') { downloadSession(h[idx]); return; }
  if (act === 'delete') {
    if (!confirm(`Hapus "${histName(h[idx])}" dari riwayat?\n\nFile sesi di laptop (output/realtime_sessions) tidak ikut terhapus.`)) return;
    const wasActive = item.classList.contains('active');
    h.splice(idx, 1); histSelected.delete(id); writeHistory(h); renderHistory();
    if (wasActive) clearHistoryDetail();
    toast('Sesi dihapus dari riwayat.');
    return;
  }
  document.querySelectorAll('.hist-item').forEach((x) => x.classList.toggle('active', x === item));
  showHistory(h[idx]);
});
// Save a session JSON: with a folder picker where the browser supports it (Chrome/Edge), else a normal download
async function saveBlob(blob, suggested, type) {
  if (window.showSaveFilePicker) {
    try {
      const handle = await window.showSaveFilePicker({ suggestedName: suggested, types: [type] });
      const w = await handle.createWritable(); await w.write(blob); await w.close();
      return true;
    } catch (err) { if (err.name === 'AbortError') return false; }
  }
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: suggested });
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  return true;
}

async function downloadSession(s) {
  if (!s.file) return toast('Sesi ini tidak punya file sesi.');
  const res = await fetch(`/api/session?file=${encodeURIComponent(s.file)}`);
  if (!res.ok) return toast('File sesi tidak ditemukan di laptop server.');
  const base = s.file.split('/').pop();
  const label = (s.name || '').replace(/[^\w\- ]+/g, '').trim().replace(/\s+/g, '_');
  const suggested = label ? `${base.replace(/\.json$/, '')}_${label}.json` : base;
  if (await saveBlob(await res.blob(), suggested,
                     { description: 'Session JSON', accept: { 'application/json': ['.json'] } })) toast('File sesi disimpan.');
}

$('btn-hist-zip').onclick = async () => {
  const files = loadHistory().filter((s) => !histSelected.size || histSelected.has(s.id)).map((s) => s.file).filter(Boolean);
  if (!files.length) return toast('Tidak ada file sesi.');
  const res = await fetch('/api/sessions-zip', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                  body: JSON.stringify({ files }) });
  if (!res.ok) return toast('File sesi tidak ditemukan di laptop server.');
  const n = Number(res.headers.get('X-Session-Count') || files.length);
  const name = (res.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/)?.[1] || 'sessions.zip';
  if (await saveBlob(await res.blob(), name, { description: 'ZIP', accept: { 'application/zip': ['.zip'] } })) {
    toast(n < files.length ? `${n} dari ${files.length} sesi disimpan (sisanya tidak ada di laptop).` : `${n} sesi disimpan dalam ZIP.`);
  }
};

$('btn-hist-del-sel').onclick = () => {
  const n = histSelected.size; if (!n) return;
  if (!confirm(`Hapus ${n} sesi terpilih dari riwayat?\n\nFile sesi di laptop (output/realtime_sessions) tidak ikut terhapus.`)) return;
  const activeId = Number(document.querySelector('.hist-item.active')?.dataset.id);
  writeHistory(loadHistory().filter((s) => !histSelected.has(s.id)));
  if (histSelected.has(activeId)) clearHistoryDetail();
  histSelected.clear(); renderHistory();
  toast(`${n} sesi dihapus dari riwayat.`);
};

$('btn-hist-clear').onclick = () => {
  if (!confirm('Hapus semua riwayat di browser ini?\n\nFile sesi di laptop (output/realtime_sessions) tidak ikut terhapus.')) return;
  histSelected.clear(); writeHistory([]); renderHistory(); clearHistoryDetail();
  toast('Riwayat dikosongkan.');
};

/* ---------------------------------------------------------------- user-testing fields */
['participant', 'task'].forEach((id) => {
  const el = $(id);
  el.value = localStorage.getItem(`lt-${id}`) || '';
  const mark = () => el.classList.toggle('set', !!el.value);
  mark();
  el.addEventListener('input', () => {
    if (id === 'participant') el.value = el.value.toUpperCase().replace(/[^A-Z0-9_-]/g, '');
    localStorage.setItem(`lt-${id}`, el.value); mark();
  });
});

/* ---------------------------------------------------------------- evaluation */
$('eval-mode').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  document.querySelectorAll('#eval-mode button').forEach((x) => x.classList.toggle('active', x === b));
  $('mode-live').hidden = b.dataset.mode !== 'live';
  $('mode-file').hidden = b.dataset.mode !== 'file';
});

function renderScore(r) {
  $('score-stats').innerHTML = [
    ['WER', `${r.wer}%`, true], ['CER', `${r.cer}%`, true], ['Benar', r.hits], ['Substitusi', r.substitutions],
    ['Deletion', r.deletions], ['Insertion', r.insertions], ['Kata referensi', r.ref_words],
  ].map(([k, v, hl]) => `<div class="stat ${hl ? 'hl' : ''}"><small>${k}</small><b>${v}</b></div>`).join('');
  $('score-align').innerHTML = r.alignment.map((a) => {
    if (a.type === 'equal') return `<span class="w equal">${esc(a.ref)}</span>`;
    if (a.type === 'substitute') return `<span class="w substitute" title="ref: ${esc(a.ref)}">${esc(a.hyp)}</span>`;
    if (a.type === 'delete') return `<span class="w delete">${esc(a.ref)}</span>`;
    return `<span class="w insert">${esc(a.hyp)}</span>`;
  }).join('') + '<div class="legend"><span class="w substitute">substitusi</span><span class="w delete">deletion</span><span class="w insert">insertion</span></div>';
}

// Evaluation results are kept in the history: attached to their session, or as an entry of their own
function keepScore(r, reference, transcript, file, summary, name) {
  const score = { wer: r.wer, cer: r.cer, substitutions: r.substitutions, deletions: r.deletions,
                  insertions: r.insertions, ref_words: r.ref_words, reference, at: new Date().toLocaleString('id-ID') };
  const h = loadHistory();
  const entry = file && h.find((s) => s.file === file);
  if (entry) { entry.score = score; if (summary && !entry.summary) entry.summary = summary; }
  else {
    const who = [$('participant').value.trim(), $('task').value].filter(Boolean).join(' · ');
    h.unshift({ id: Date.now(), at: score.at, model: (name || 'Evaluasi') + (who ? ` · ${who}` : ''), transcript,
                summary: summary || { words: transcript.trim() ? transcript.trim().split(/\s+/).length : 0 }, file, score });
  }
  writeHistory(h.slice(0, 50));
  renderHistory();
}

function clearResult() {
  ['score-stats', 'score-align', 'file-result', 'score-saved'].forEach((id) => { $(id).innerHTML = ''; });
}

$('btn-fill').onclick = () => { $('hyp').value = state.lastTranscript || currentText(); };
$('btn-score').onclick = async () => {
  clearResult();
  const fromSession = state.lastSessionFile && $('hyp').value.trim() === (state.lastTranscript || '').trim();
  const body = { reference: $('ref').value, hypothesis: $('hyp').value, session_file: fromSession ? state.lastSessionFile : null };
  const r = await (await fetch('/api/score', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
  if (r.error) return toast(r.error);
  renderScore(r);
  keepScore(r, body.reference, body.hypothesis, body.session_file);
  $('score-saved').textContent = r.saved_to ? 'tersimpan ke sesi dan riwayat' : 'tersimpan ke riwayat';
};

/* file upload: same streaming pipeline, run on a recording */
const fileInput = $('audio-file');
function showFile() {
  const f = fileInput.files[0];
  $('drop').classList.toggle('has-file', !!f);
  $('drop-text').textContent = f ? `${f.name} · ${(f.size / 1048576).toFixed(1)} MB` : 'Pilih atau seret file ke sini';
}
fileInput.addEventListener('change', showFile);
['dragover', 'dragleave', 'drop'].forEach((t) => $('drop').addEventListener(t, (e) => {
  e.preventDefault();
  $('drop').classList.toggle('over', t === 'dragover');
  if (t === 'drop' && e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; showFile(); }
}));

$('btn-file').onclick = async () => {
  const f = fileInput.files[0];
  if (!f) return toast('Pilih file rekaman dulu.');
  if (state.recording) return toast('Hentikan rekaman live dulu.');
  clearResult();
  const btn = $('btn-file'); btn.disabled = true;
  $('file-result').innerHTML = '<p class="loading">Memproses rekaman… (model dimuat dulu bila belum)</p>';
  const form = new FormData();
  form.append('file', f);
  form.append('model', state.model);
  form.append('reference', $('ref').value);
  form.append('participant', $('participant').value.trim());
  form.append('task', $('task').value);
  try {
    const r = await (await fetch('/api/transcribe-file', { method: 'POST', body: form })).json();
    if (r.error) { $('file-result').innerHTML = ''; return toast(r.error); }
    const s = r.summary;
    const fileSummary = { session_audio_sec: s.audio_sec, segments: s.segments, words: s.words, rtf_mean: s.rtf_total };
    if (r.score && !r.score.error) {
      renderScore(r.score);
      keepScore(r.score, $('ref').value, r.transcript, r.session_file, fileSummary, `${r.model.label} · ${f.name}`);
    } else {
      $('score-stats').innerHTML = '';
      keepScore({}, '', r.transcript, r.session_file, fileSummary, `${r.model.label} · ${f.name}`);
      const h = loadHistory(); delete h[0].score; writeHistory(h); renderHistory();
    }
    $('score-saved').textContent = `${r.model.label} · ${r.model.device}`;
    $('file-result').innerHTML = `
      <div class="stats-grid">
        <div class="stat"><small>Durasi audio</small><b>${s.audio_sec} s</b></div>
        <div class="stat"><small>Waktu proses</small><b>${s.processing_sec} s</b></div>
        <div class="stat"><small>RTF</small><b>${s.rtf_total}</b></div>
        <div class="stat"><small>Segmen</small><b>${s.segments}</b></div>
      </div>
      <div class="file-segs">${r.segments.map((g) => `<div class="file-seg"><b>${fmtTime(g.start_sec)}</b><span>${esc(g.text)}</span></div>`).join('') || '<p class="muted">Tidak ada ucapan terdeteksi.</p>'}</div>
      <p class="hint" style="margin-top:12px">Tersimpan: <code>${esc(r.session_file)}</code></p>`;
    state.lastTranscript = r.transcript;
    $('hyp').value = r.transcript;
  } catch {
    $('file-result').innerHTML = ''; toast('Gagal menghubungi server.');
  } finally { btn.disabled = false; }
};

/* ---------------------------------------------------------------- upload on the Live page */
$('btn-upload-live').onclick = () => {
  if (state.recording) return toast('Hentikan rekaman dulu.');
  $('live-file').click();
};
$('live-file').addEventListener('change', async () => {
  const f = $('live-file').files[0];
  $('live-file').value = '';
  if (!f) return;
  const btn = $('btn-upload-live');
  btn.disabled = true; setBusy(true, 'Memproses');
  resetBoard();
  $('track').innerHTML = `<div class="empty" id="empty">Memproses <b>${esc(f.name)}</b>…</div>`;
  setStatus('Memproses');
  $('session-name').textContent = f.name;
  const form = new FormData();
  form.append('file', f);
  form.append('model', state.model);
  form.append('participant', $('participant').value.trim());
  form.append('task', $('task').value);
  try {
    const r = await (await fetch('/api/transcribe-file', { method: 'POST', body: form })).json();
    if (r.error) throw new Error(r.error);
    $('track').innerHTML = '';
    r.segments.forEach((g, i) => upsertSegment(i, { start: g.start_sec, text: g.text, final: true, meta: { audio_sec: g.audio_sec } }));
    if (!r.segments.length) $('track').innerHTML = '<div class="empty" id="empty">Tidak ada ucapan terdeteksi di file ini.</div>';
    const s = r.summary;
    $('session-name').textContent = `${r.model.label} · ${f.name}`;
    $('v-dur').textContent = fmtTime(s.audio_sec); $('dock-time').textContent = fmtTime(s.audio_sec);
    $('v-rtf').textContent = s.rtf_total.toFixed(2);
    $('v-proc').textContent = s.final_proc_ms ? Math.round(s.final_proc_ms.p50) : '–';
    $('v-first').textContent = '–';
    setStatus('Selesai');
    state.lastTranscript = r.transcript;
    state.lastSessionFile = r.session_file;
    saveHistory({ transcript: r.transcript, session_file: r.session_file,
                  summary: { session_audio_sec: s.audio_sec, segments: s.segments, words: s.words, rtf_mean: s.rtf_total } });
    toast(`Selesai · ${s.words} kata dari ${s.audio_sec} s audio`);
  } catch (err) {
    $('track').innerHTML = '';
    setStatus('Error');
    toast(err.message || 'Gagal memproses file.');
  } finally {
    btn.disabled = false; if (state.busy) setBusy(false);
  }
});

/* ---------------------------------------------------------------- background animation toggle */
(() => {
  const saved = localStorage.getItem('lt-motion');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const apply = (on) => {
    document.body.classList.toggle('still', !on);
    $('motion-label').textContent = `Animasi latar: ${on ? 'on' : 'off'}`;
  };
  let on = saved ? saved === 'on' : !reduce;
  apply(on);
  $('motion-toggle').onclick = () => { on = !on; localStorage.setItem('lt-motion', on ? 'on' : 'off'); apply(on); };
})();

loadModels();
drawWave();
// open a tab directly, e.g. /#eval
document.querySelector(`.tab[data-view="${location.hash.slice(1)}"]`)?.click();