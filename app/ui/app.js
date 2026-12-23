'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let state = null, currentMap = null, selectedJob = null, jobTimer = null;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const data = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}
function toast(msg, ms = 3500) { const t = $('#toast'); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => t.hidden = true, ms); }
function ago(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 90) return 'just now'; if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`; return new Date(ts * 1000).toLocaleDateString();
}
function dur(a, b) { if (!a) return ''; const s = Math.round((b || Date.now() / 1000) - a); return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`; }

// ------------------------------------------------------------ navigation
function show(view) {
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === `view-${view}`));
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('active', b.dataset.view === view || (view === 'viewer' && b.dataset.view === ($('#viewerFrame').getAttribute('src') === '/auto-paths' ? 'routes' : $('#viewerFrame').getAttribute('src')?.startsWith('/heatmaps') ? 'heatmaps' : 'maps')) || (view === 'match' && b.dataset.view === 'scout')));
  if (view === 'jobs') renderJobs();
}
document.querySelectorAll('nav button, [data-go]').forEach(b => b.onclick = () => show(b.dataset.view || b.dataset.go));

async function refresh() {
  state = await api('/api/state');
  const live = state.live || {};
  $('#liveStatus').textContent = live.message ? live.message + ' · ' + live.count + ' queued from stream' : '';
  $('#liveStop').hidden = !live.active;
  $('#liveStart').disabled = !!live.active;
  renderMaps(); renderForm(); renderBadge();
  if ($('#view-jobs').classList.contains('active')) renderJobList();
}

// ------------------------------------------------------------ maps
function renderMaps() {
  const main = state.maps.filter(m => m.identity), older = state.maps.filter(m => !m.identity);
  $('#mapGrid').innerHTML = main.length ? '' : '<div class="empty">No maps yet. Click <b>New map</b> to make one.</div>';
  main.forEach(m => $('#mapGrid').appendChild(mapCard(m)));
  $('#olderWrap').hidden = !older.length; $('#olderCount').textContent = older.length;
  $('#olderGrid').innerHTML = ''; older.forEach(m => $('#olderGrid').appendChild(mapCard(m)));
}
function mapCard(m) {
  const el = document.createElement('div');
  el.className = 'card map-card';
  el.innerHTML = `<canvas width="540" height="300"></canvas><div class="body"><h3>${esc(m.name)}</h3>
    <div class="sub">${m.teams.length} robots · ${m.duration ? m.duration + ' s' : ''} · ${ago(m.modified)}</div>
    <div class="chips">${m.teams.map(t => `<span class="chip" style="color:rgb(${(t.color || [200, 200, 200]).join(',')})">${esc(t.id)}</span>`).join('')}</div>
    <div class="row-actions"><button class="primary">Open</button><button class="ghost" data-share>Share zip</button></div></div>`;
  el.onclick = e => { if (!e.target.closest('[data-share]')) openMap(m); };
  el.querySelector('[data-share]').onclick = () => share(m.name);
  thumb(el.querySelector('canvas'), m.name);
  return el;
}
const thumbCache = {};
async function thumb(canvas, name) {
  try {
    const data = thumbCache[name] || (thumbCache[name] = await fetch(`/runs/${encodeURIComponent(name)}/paths.json`).then(r => r.json()));
    const c = canvas.getContext('2d'), W = canvas.width, H = canvas.height, P = (x, y) => [20 + x / 100 * (W - 40), 20 + y / 100 * (H - 40)];
    c.fillStyle = '#0d1628'; c.fillRect(0, 0, W, H);
    c.strokeStyle = '#2b3b5c'; c.lineWidth = 2; c.strokeRect(20, 20, W - 40, H - 40);
    c.beginPath(); c.moveTo(W / 2, 20); c.lineTo(W / 2, H - 20); c.stroke();
    for (const e of data.field_elements || []) {
      const [x, y] = P(e.x, e.y), w = e.width / 100 * (W - 40), h = e.height / 100 * (H - 40);
      c.fillStyle = e.alliance === 'blue' ? '#173e68' : '#632b3b'; c.fillRect(x - w / 2, y - h / 2, w, h);
    }
    c.lineWidth = 2.5; c.lineJoin = c.lineCap = 'round';
    for (const t of data.tracks || []) {
      c.strokeStyle = `rgb(${t.color})`; c.beginPath(); let prev = null;
      for (const p of t.points) {
        const [x, y] = P(p.x, p.y);
        if (prev && p.t - prev.t <= (data.max_gap_s || 1) && Math.hypot(p.x - prev.x, p.y - prev.y) < 25 && !p.estimated) c.lineTo(x, y); else c.moveTo(x, y);
        prev = p;
      }
      c.stroke();
    }
  } catch (e) { /* thumbnail is optional */ }
}
function openMap(m) {
  $('#viewerShare').hidden = false; $('#viewerReveal').hidden = false;
  $('#viewerTab').onclick = () => window.open(`/runs/${encodeURIComponent(m.name)}/terrain.html`, '_blank');
  currentMap = m;
  $('#viewerTitle').textContent = m.name;
  $('#viewerFrame').src = `/runs/${encodeURIComponent(m.name)}/terrain.html`;
  show('viewer');
}
$('#viewerShare').onclick = () => currentMap && share(currentMap.name);
$('#viewerReveal').onclick = () => currentMap && api('/api/reveal', {path: `runs/${currentMap.name}/animation.html`}).catch(e => toast(e.message));
async function share(name) {
  toast('Making the share zip…');
  try { const r = await api('/api/share', {map: name}); toast(`Saved ${r.zip} (${r.mb} MB). Send it; your friend unzips it and opens animation.html.`, 7000); refresh(); }
  catch (e) { toast(e.message); }
}

// ------------------------------------------------------------ new map form
let formReady = false;
function renderForm() {
  const keep = id => $(id).value;
  const fill = (id, items, label, value = i => i.path) => {
    const old = keep(id); $(id).innerHTML = items.map(i => `<option value="${esc(value(i))}">${esc(label(i))}</option>`).join('');
    if (old && [...$(id).options].some(o => o.value === old)) $(id).value = old;
  };
  fill('#fMatch', state.matches, m => m.name + (m.frames_ready ? '' : ' (frames missing)'));
  fill('#fVideo', state.videos, v => `${v.name} (${v.mb} MB)`);
  fill('#fCal', state.calibrations, c => `${c.name} · ${c.landmarks} landmarks`);
  if (!formReady) {
    const v2 = state.calibrations.find(c => c.path.includes('einstein_final1_camera_v2'));
    if (v2) $('#fCal').value = v2.path;
    formReady = true;
  }
  const oldReuse = keep('#fReuse');
  $('#fReuse').innerHTML = '<option value="">Name robots from scratch (about 10–15 min)</option>' +
    state.identity_runs.map(r => `<option value="${esc(r.name)}">Reuse ${esc(r.name)}${r.correct != null ? ` · ${r.correct} correct / ${r.wrong} wrong vs answer key` : ''}</option>`).join('');
  if (oldReuse !== undefined) $('#fReuse').value = oldReuse;
  updateForm();
}
function updateForm() {
  const m = state.matches.find(x => x.path === $('#fMatch').value);
  $('#roster').innerHTML = m ? m.blue.map(t => `<span class="chip blue">${esc(t)}</span>`).join('') + m.red.map(t => `<span class="chip red">${esc(t)}</span>`).join('') +
    (m.frames_ready ? '' : '<span class="warn">This match has no extracted frames yet.</span>') : '';
  const reuse = $('#fReuse').value, name = $('#fName').value || '…';
  $('#namePreview').textContent = `runs/${name}_map` + (reuse ? '' : ` and runs/${name}_ids`);
  $('#fNaming').hidden = Boolean(reuse);
  const frozen = $('#fNaming').value === 'frozen';
  $('#reuseHint').textContent = reuse ? 'Skips tracking and naming and reuses that run’s robot names. Only the map is redrawn (about 1 min).'
    : frozen ? 'Uses a saved appearance model. Double-check team identities when bumper reads are sparse.'
    : 'Tracks every robot, reads bumpers and trains an appearance model for this match.';
  const steps = reuse ? ($('#fBridge').checked ? 'draw the map, filling gaps if that run has not been bridged' : 'draw the map')
    : `track robots → name robots${$('#fBridge').checked ? ' → fill trench passes' : ''} → draw the map`;
  $('#estimate').innerHTML = `<b>Steps:</b> ${steps}. ${reuse ? 'Reuses saved names.' : frozen ? 'No training step.' : 'Includes per-match training.'} Cost: $0, no Claude API calls.` +
    (state.platform !== 'Darwin' && !reuse ? '<br><span class="warn">Local text recognition requires the portable OCR dependencies in requirements-ocr.txt.</span>' : '');
}
['#fMatch', '#fReuse', '#fNaming', '#fBridge', '#fName'].forEach(id => $(id).addEventListener('input', updateForm));
$('#newForm').onsubmit = async e => {
  e.preventDefault(); $('#formError').textContent = '';
  try {
    const job = await api('/api/jobs', {match: $('#fMatch').value, video: $('#fVideo').value, calibration: $('#fCal').value,
      start: +$('#fStart').value, duration: +$('#fDur').value, reuse: $('#fReuse').value, naming: $('#fNaming').value, bridge: $('#fBridge').checked, name: $('#fName').value.trim()});
    selectedJob = job.id; $('#fName').value = ''; await refresh(); show('jobs');
  } catch (err) { $('#formError').textContent = err.message; }
};

// ------------------------------------------------------------ jobs
function renderBadge() {
  const n = state.jobs.filter(j => j.status === 'running' || j.status === 'queued').length;
  $('#jobBadge').hidden = !n; $('#jobBadge').textContent = n;
}
function progress(j) { const done = j.steps.filter(s => s.status === 'done').length; return j.steps.length ? done / j.steps.length : 0; }
function renderJobs() { renderJobList(); pollJob(); }
function renderJobList() {
  if (!state) return;
  renderBatches();
  const list = $('#jobList');
  list.innerHTML = state.jobs.length ? '' : '<div class="empty">No jobs yet in this session. Start one from <b>New map</b>.</div>';
  for (const j of state.jobs) {
    const row = document.createElement('div');
    row.className = 'card job-row' + (j.id === selectedJob ? ' sel' : '');
    row.innerHTML = `<b>${esc(j.name)}${j.meta.warning ? ' · Review OCR' : ''}</b><span class="sub" style="color:var(--muted)">${ago(j.created)}</span><div class="spacer"></div>
      <div class="bar"><i style="width:${Math.round(progress(j) * 100)}%"></i></div><span class="pill ${j.status}">${j.status}</span>`;
    row.onclick = () => { selectedJob = j.id; renderJobs(); };
    list.appendChild(row);
  }
  if (!selectedJob && state.jobs.length) { selectedJob = state.jobs[0].id; pollJob(); }
}
async function pollJob() {
  clearTimeout(jobTimer);
  if (!selectedJob) { $('#jobDetail').hidden = true; return; }
  let j;
  try { j = await api(`/api/jobs/${selectedJob}`); } catch (e) { $('#jobDetail').hidden = true; return; }
  $('#jobDetail').hidden = false;
  $('#jobName').textContent = j.name;
  $('#jobMeta').textContent = ['prepare','event'].includes(j.meta.kind) ? `Reading ${j.meta.source}` : `${j.meta.match} · ${j.meta.video} · start ${j.meta.start}s for ${j.meta.duration}s`;
  $('#jobStatus').className = `pill ${j.status}`; $('#jobStatus').textContent = j.status;
  $('#jobCancel').hidden = !(j.status === 'running' || j.status === 'queued');
  $('#jobOpen').hidden = j.status !== 'done';
  $('#jobError').textContent = j.error || j.meta.warning || '';
  $('#jobSteps').innerHTML = j.steps.map((s, i) => `<li class="${s.status}"><span class="dot">${s.status === 'done' ? '✓' : ['failed','warning'].includes(s.status) ? '!' : i + 1}</span>
    ${esc(s.title)}<span class="time">${s.status === 'pending' ? '' : s.status === 'skipped' ? 'skipped' : dur(s.started, s.ended)}</span></li>`).join('');
  const log = $('#jobLog'), atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  log.textContent = j.log || 'Waiting for output…';
  if (atBottom) log.scrollTop = log.scrollHeight;
  $('#jobLogReveal').onclick = () => api('/api/reveal', {path: j.log_path}).catch(e => toast(e.message));
  $('#jobCancel').onclick = async () => { await api(`/api/jobs/${j.id}/cancel`, {}); pollJob(); };
  $('#jobOpen').textContent = j.meta.fuel ? 'Open fuel replay' : j.meta.report ? 'Open report' : j.meta.kind === 'prepare' ? 'Check teams and camera' : 'Open map';
  $('#jobOpen').onclick = async () => {
    await refresh();
    if (j.meta.fuel) return openPage(j.name, `/runs/${encodeURIComponent(j.meta.fuel)}/index.html`);
    if (j.meta.report) return openPage(j.name, `/runs/${encodeURIComponent(j.meta.report)}/report.html`);
    if (j.meta.kind === 'prepare') return openMatch(j.meta.scout);
    const m = state.maps.find(x => x.name === j.meta.map); if (m) openMap(m);
  };
  const live = j.status === 'running' || j.status === 'queued';
  if (state.jobs.find(x => x.id === j.id)?.status !== j.status) refresh();
  if (live && $('#view-jobs').classList.contains('active')) jobTimer = setTimeout(pollJob, 1500);
}
setInterval(() => { if (state && (state.busy || state.live?.active)) refresh(); }, 5000);

// ------------------------------------------------------------ scout a match
function openPage(title, url, mapName) {
  currentMap = mapName ? {name: mapName} : null;
  $('#viewerTitle').textContent = title;
  $('#viewerFrame').src = url;
  $('#viewerShare').hidden = !mapName; $('#viewerReveal').hidden = !mapName;
  $('#viewerTab').onclick = () => window.open(url, '_blank');
  show('viewer');
}
$('#heatLibrary').onclick = () => openPage('Robot heatmaps', '/heatmaps');
$('#routeLibrary').onclick = () => openPage('Auto paths', '/auto-paths');
const statusWords = {needs_calibration: 'Check teams and camera', ready: 'Ready to scout', done: 'Scouted'};
function renderScouts() {
  const list = $('#scoutList');
  list.innerHTML = state.scouts.length ? '' : '<div class="empty">No matches yet. Paste a match video above.</div>';
  for (const m of state.scouts) {
    const job = state.jobs.find(j => j.meta && j.meta.scout === m.name && (j.status === 'running' || j.status === 'queued'));
    const el = document.createElement('div');
    el.className = 'card scout-card';
    el.innerHTML = `<h3>${esc(m.title || m.name)}</h3><div class="sub" style="color:var(--muted);font-size:12px">${esc(m.name)} · ${ago(m.modified)}</div>
      <div class="teams-line"><span class="b">${(m.blue || []).map(esc).join(' · ')}</span> &nbsp;vs&nbsp; <span class="r">${(m.red || []).map(esc).join(' · ')}</span></div>
      <span class="pill ${job ? 'running' : m.status === 'done' ? 'done' : 'queued'}">${job ? 'working…' : esc(statusWords[m.status] || m.status)}</span>
      <div class="row-actions">${m.report ? '<button class="primary" data-a="report">Open report</button>' : ''}${m.map ? '<button class="ghost" data-a="map">Path map</button>' : ''}
      ${m.legacy_fuel && !m.fuel ? '<button class="ghost" data-a="legacy">Air replay</button>' : ''}
      ${m.fuel ? '<button class="ghost" data-a="replay">Fuel replay</button>' : m.can_track_fuel && !job ? '<button class="ghost" data-a="fuel">Track fuel · full field</button>' : ''}
      ${!m.report && !job ? '<button class="ghost" data-a="setup">Continue setup</button>' : ''}${job ? '<button class="ghost" data-a="job">Progress</button>' : ''}</div>`;
    el.onclick = async e => {
      const a = e.target.closest('[data-a]')?.dataset.a || (m.report ? 'report' : job ? 'job' : 'setup');
      if (a === 'report') openPage(m.title || m.name, `/runs/${encodeURIComponent(m.report)}/report.html`);
      else if (a === 'legacy') openPage(m.title || m.name, `/runs/${encodeURIComponent(m.legacy_fuel)}/index.html`);
      else if (a === 'replay') openPage(m.title || m.name, `/runs/${encodeURIComponent(m.fuel)}/index.html`);
      else if (a === 'fuel') {
        try {
          const result = await api(`/api/scout/${encodeURIComponent(m.name)}/fuel`, {});
          selectedJob = result.id; await refresh(); show('jobs');
        } catch (err) { toast(err.message); }
      }
      else if (a === 'map') openPage(`${m.title || m.name} · path map`, `/runs/${encodeURIComponent(m.map)}/terrain.html`, m.map);
      else if (a === 'job') { selectedJob = job.id; show('jobs'); }
      else openMatch(m.name);
    };
    list.appendChild(el);
  }
}
const _refresh = refresh;
refresh = async function () { await _refresh(); renderScouts(); };

$('#sChoose').onclick = async () => {
  if (window.pywebview && window.pywebview.api && window.pywebview.api.choose_video) {
    const p = await window.pywebview.api.choose_video();
    if (p) { $('#sSource').value = p; if (!$('#sName').value) $('#sName').value = p.split(/[\\/]/).pop().replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 60); }
  } else toast('File picking works in the Auto Scout window. Here, paste the full path to the video file.');
};
$('#scoutForm').onsubmit = async e => {
  e.preventDefault(); $('#scoutError').textContent = '';
  try {
    const job = await api('/api/scout', {name: $('#sName').value.trim(), source: $('#sSource').value.trim()});
    selectedJob = job.id; watchPrepare(job.id, $('#sName').value.trim());
    $('#sName').value = ''; $('#sSource').value = ''; await refresh(); show('jobs');
  } catch (err) { $('#scoutError').textContent = err.message; }
};
function watchPrepare(jobId, name) {
  const tick = async () => {
    try {
      const j = await api(`/api/jobs/${jobId}`);
      if (j.status === 'done') { await refresh(); toast('Scoreboard read. Check the teams and calibrate the camera.'); openMatch(name); return; }
      if (j.status === 'failed' || j.status === 'cancelled') return;
    } catch (e) { return; }
    setTimeout(tick, 2000);
  };
  setTimeout(tick, 2000);
}

// --- calibration canvas
const cal = {name: null, detail: null, img: new Image(), frameIdx: 0, points: {}, skipped: new Set(), cur: 0, mouse: null, showFit: false, fitImg: new Image()};
async function openMatch(name) {
  cal.name = name; cal.points = {}; cal.skipped = new Set(); cal.cur = 0; cal.frameIdx = 0; cal.showFit = false; $('#lmCheck').checked = false;
  resetStarts();
  const d = cal.detail = await api(`/api/scout/${encodeURIComponent(name)}`);
  $('#mTitle').textContent = d.meta.title || name;
  $('#mSub').textContent = `Auto starts at ${d.meta.auto_start}s of the video · ${d.meta.frame_count} frames at 5 fps · ${d.meta.source}`;
  document.querySelectorAll('.team[data-side=blue]').forEach((el, i) => el.value = (d.meta.blue || [])[i] || '');
  document.querySelectorAll('.team[data-side=red]').forEach((el, i) => el.value = (d.meta.red || [])[i] || '');
  $('#mReuse').innerHTML = '<option value="">Pick a calibration to reuse…</option>' + state.calibrations.filter(c => !c.path.startsWith(`matches/${name}/`))
    .map(c => `<option value="${esc(c.path)}">${esc(c.name)} · ${c.landmarks} points</option>`).join('');
  if (d.calibration && d.calibration.landmarks && d.calibration.image_points) {
    d.calibration.landmarks.forEach((k, i) => cal.points[k] = d.calibration.image_points[i]);
    const fi = d.frames.indexOf(d.calibration.frame); cal.frameIdx = fi >= 0 ? fi : 0;
  }
  nextLandmark(); loadFrame(); renderLm(); showFit(d.check ? {check: d.check, residual_inches: d.calibration?.residual_inches} : null);
  show('match');
}
function loadFrame() {
  const f = cal.detail.frames[cal.frameIdx];
  cal.img.onload = drawCal; cal.img.src = `/matches/${encodeURIComponent(cal.name)}/frames/${f}`;
}
function nextLandmark() {
  const L = cal.detail.landmarks; let i = 0;
  while (i < L.length && (cal.points[L[i].key] || cal.skipped.has(L[i].key))) i++;
  cal.cur = i;
}
function renderLm() {
  const L = cal.detail.landmarks;
  $('#lmList').innerHTML = L.map((l, i) => `<li data-i="${i}" class="${cal.points[l.key] ? 'done' : cal.skipped.has(l.key) ? 'skip' : ''} ${i === cal.cur ? 'cur' : ''}">
    <span class="n">${cal.points[l.key] ? '✓' : i + 1}</span><div>${esc(l.label)}${i === cal.cur ? `<small>${esc(l.hint)}</small>` : ''}</div></li>`).join('');
  $('#lmList').querySelectorAll('li').forEach(li => li.onclick = () => { cal.cur = +li.dataset.i; cal.skipped.delete(L[cal.cur].key); renderLm(); drawCal(); });
  const n = Object.keys(cal.points).length;
  $('#calHint').textContent = cal.cur < L.length ? `Click: ${L[cal.cur].label}. ${n} of ${L.length} placed (4 minimum, 7+ better).` : `${n} landmarks placed. Turn on “Show fit” to check the field lines up.`;
}
function canvasXY(e) {
  const c = $('#calCanvas'), r = c.getBoundingClientRect();
  return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height];
}
function drawCal() {
  const c = $('#calCanvas'), g = c.getContext('2d');
  const img = cal.showFit && cal.fitImg.complete && cal.fitImg.naturalWidth ? cal.fitImg : cal.img;
  if (!img.naturalWidth) return;
  g.drawImage(img, 0, 0, c.width, c.height);
  const L = cal.detail.landmarks;
  L.forEach((l, i) => {
    const p = cal.points[l.key]; if (!p) return;
    g.strokeStyle = '#facc15'; g.lineWidth = 3; g.beginPath(); g.arc(p[0], p[1], 9, 0, 7); g.stroke();
    g.fillStyle = '#facc15'; g.font = 'bold 22px system-ui'; g.fillText(String(i + 1), p[0] + 12, p[1] - 10);
  });
  if (cal.mouse) {  // magnifier: always the plain frame, also under Show fit (which turns itself on at 7 points)
    const [mx, my] = cal.mouse, z = 4, s = 90, ox = mx < c.width / 2 ? c.width - 2 * s * z / 2 - 30 : 30, oy = 30, size = s * z;
    g.save(); g.fillStyle = '#000'; g.fillRect(ox - 3, oy - 3, size + 6, size + 6);
    g.imageSmoothingEnabled = false; g.drawImage(cal.img, mx - s / 2, my - s / 2, s, s, ox, oy, size, size);
    g.strokeStyle = '#facc15'; g.lineWidth = 2; g.beginPath(); g.moveTo(ox + size / 2, oy); g.lineTo(ox + size / 2, oy + size); g.moveTo(ox, oy + size / 2); g.lineTo(ox + size, oy + size / 2); g.stroke();
    g.restore();
  }
}
$('#calCanvas').onmousemove = e => { cal.mouse = canvasXY(e); drawCal(); };
$('#calCanvas').onmouseleave = () => { cal.mouse = null; drawCal(); };
$('#calCanvas').onclick = e => {
  const L = cal.detail.landmarks; if (cal.cur >= L.length) return toast('All landmarks placed. Click one in the list to move it.');
  cal.points[L[cal.cur].key] = canvasXY(e).map(v => Math.round(v * 10) / 10);
  nextLandmark(); renderLm(); drawCal(); autoFit();
};
$('#lmSkip').onclick = () => { const L = cal.detail.landmarks; if (cal.cur < L.length) { cal.skipped.add(L[cal.cur].key); nextLandmark(); renderLm(); drawCal(); } };
$('#lmUndo').onclick = () => { const L = cal.detail.landmarks; const last = [...L].reverse().find(l => cal.points[l.key]); if (last) { delete cal.points[last.key]; nextLandmark(); renderLm(); drawCal(); autoFit(); } };
$('#lmClear').onclick = () => { cal.points = {}; cal.skipped = new Set(); nextLandmark(); renderLm(); drawCal(); showFit(null); };
$('#lmFrame').onclick = () => { cal.frameIdx = (cal.frameIdx + 1) % cal.detail.frames.length; loadFrame(); };
$('#lmCheck').onchange = () => { cal.showFit = $('#lmCheck').checked; drawCal(); };
let fitTimer = null;
function autoFit() { clearTimeout(fitTimer); if (Object.keys(cal.points).length >= 4) fitTimer = setTimeout(() => runFit({points: cal.points}), 250); }
async function runFit(body) {
  try {
    const r = await api(`/api/scout/${encodeURIComponent(cal.name)}/calibrate`, {...body, frame: cal.detail.frames[cal.frameIdx]});
    showFit(r);
  } catch (e) { $('#fitInfo').innerHTML = `<span class="error">${esc(e.message)}</span>`; }
}
function showFit(r) {
  if (!r) { $('#fitInfo').textContent = ''; cal.fitImg = new Image(); return; }
  const res = r.residual_inches || {}, worst = Math.max(0, ...Object.values(res));
  const L = Object.fromEntries(cal.detail.landmarks.map((l, i) => [l.key, i + 1]));
  $('#fitInfo').innerHTML = `<b>Fit:</b> ${Object.keys(res).length} points, worst ${worst.toFixed(1)} in. ${r.advice ? esc(r.advice) : ''}<br>` +
    Object.entries(res).map(([k, v]) => `#${L[k] || '·'} ${v.toFixed(1)} in`).join(' · ');
  cal.fitImg = new Image(); cal.fitImg.onload = drawCal;
  cal.fitImg.src = `/matches/${encodeURIComponent(cal.name)}/${r.check}?v=${Date.now()}`;
  if (!$('#lmCheck').checked && Object.keys(cal.points).length >= 7) { $('#lmCheck').checked = true; cal.showFit = true; }
}
$('#mReuseBtn').onclick = async () => {
  const path = $('#mReuse').value; if (!path) return toast('Pick a calibration first.');
  cal.points = {}; await runFit({reuse: path});
  const d = await api(`/api/scout/${encodeURIComponent(cal.name)}`); cal.detail = d;
  if (d.calibration?.landmarks) d.calibration.landmarks.forEach((k, i) => cal.points[k] = d.calibration.image_points[i]);
  nextLandmark(); renderLm(); $('#lmCheck').checked = true; cal.showFit = true; drawCal();
  toast('Calibration reused. Check that the drawn field lines up with the real one before starting.', 6000);
};
let starts = {}, openingImage = null;
function resetStarts() {
  starts = {}; openingImage = null;
  $('#startPanel').open = false;
  $('#startHint').textContent = '';
  $('#startFrame').getContext('2d').clearRect(0, 0, 1920, 1080);
}
function drawStarts() {
  const chosen = $('#startTeam').value;
  const roster = [...document.querySelectorAll('.team')].filter(e => /^[0-9]{1,5}$/.test(e.value.trim()));
  $('#startTeam').replaceChildren(...roster.map(e => {
    const team = e.value.trim();
    return new Option(e.dataset.side + ' · ' + team + (starts[team] ? ' ✓' : ''), team);
  }));
  if (roster.some(e => e.value.trim() === chosen)) $('#startTeam').value = chosen;
  if (!openingImage?.naturalWidth) return;
  const ctx = $('#startFrame').getContext('2d');
  ctx.drawImage(openingImage, 0, 0, 1920, 1080);
  for (const e of roster) {
    const team = e.value.trim();
    if (!starts[team]) continue;
    const [x,y] = starts[team];
    ctx.fillStyle = e.dataset.side === 'blue' ? '#60a5fa' : '#fb7185';
    ctx.strokeStyle = '#071423'; ctx.lineWidth = 5; ctx.font = 'bold 26px system-ui';
    ctx.beginPath(); ctx.arc(x,y,10,0,Math.PI*2); ctx.stroke(); ctx.fill();
    ctx.strokeText(team,x+14,y+8); ctx.fillText(team,x+14,y+8);
  }
  $('#startHint').textContent = Object.keys(starts).length + ' starting points set for this match';
}
$('#startPanel').ontoggle = () => {
  if (!$('#startPanel').open) return;
  if (!openingImage) {
    const img = openingImage = new Image();
    img.onload = () => { if (img === openingImage) drawStarts(); };
    img.onerror = () => { if (img === openingImage) $('#startHint').textContent = 'Opening frame unavailable. Leave the points unset.'; };
    img.src = '/matches/' + encodeURIComponent(cal.name) + '/frames/f_0000.jpg';
  }
  drawStarts();
};
document.querySelectorAll('.team').forEach(e => e.addEventListener('input', () => {
  const valid = [...document.querySelectorAll('.team')].map(t => t.value.trim());
  for (const team of Object.keys(starts)) if (!valid.includes(team)) delete starts[team];
  drawStarts();
}));
$('#startFrame').onclick = e => {
  const team = $('#startTeam').value;
  if (!team || !openingImage?.naturalWidth) return;
  const box = e.currentTarget.getBoundingClientRect();
  starts[team] = [Math.floor(1920*(e.clientX-box.left)/box.width), Math.floor(1080*(e.clientY-box.top)/box.height)];
  drawStarts();
};
$('#clearStart').onclick = () => { delete starts[$('#startTeam').value]; drawStarts(); };
$('#clearStarts').onclick = () => { starts = {}; drawStarts(); };
$('#mStart').onclick = async () => {
  $('#mError').textContent = '';
  const blue = [...document.querySelectorAll('.team[data-side=blue]')].map(e => e.value.trim());
  const red = [...document.querySelectorAll('.team[data-side=red]')].map(e => e.value.trim());
  try {
    const job = await api(`/api/scout/${encodeURIComponent(cal.name)}/start`, {blue, red, start_pixels: starts, naming: $('#mNaming').value});
    selectedJob = job.id; await refresh(); show('jobs');
  } catch (e) { $('#mError').textContent = e.message; }
};

// Tournament preview uses the same queue as one-off scouting jobs.
let preview = null;
$('#eventNaming').innerHTML = $('#mNaming').innerHTML;
function resetPreview() {
  preview = null;
  $('#eventOptions').hidden = true;
  $('#eventError').textContent = '';
}
$('#eventKey').oninput = $('#eventFile').onchange = resetPreview;
function selectedMatches() {
  return [...document.querySelectorAll('#eventRows input:checked')].map(el => el.value);
}
function updateSelection() {
  const count = selectedMatches().length;
  $('#eventStart').disabled = !count || !$('#eventCal').value || preview.free < 2;
  $('#eventStart').textContent = 'Scout ' + count + ' selected';
  const estimate = Math.ceil(count * ($('#eventCompact').checked ? 0.02 : 1));
  $('#eventSpace').textContent = preview.free + ' GiB free · roughly ' + estimate +
    ' GiB retained, plus temporary working space. ' + (estimate + 2 > preview.free ? 'Choose fewer matches or free space. ' : '') +
    'Each new match requires at least 2 GiB free to start.';
}
$('#eventCompact').onchange = $('#eventRows').onchange = $('#eventCal').onchange = updateSelection;
for (const id of ['eventAll', 'eventNone']) {
  $('#' + id).onclick = () => {
    document.querySelectorAll('#eventRows input:enabled').forEach(el => el.checked = id === 'eventAll');
    updateSelection();
  };
}
$('#eventForm').onsubmit = async e => {
  e.preventDefault();
  resetPreview();
  const event = $('#eventKey').value.toLowerCase(), file = $('#eventFile').files[0];
  $('#previewEvent').disabled = true;
  try {
    const body = {event};
    if (file) body.matches = JSON.parse(await file.text());
    const data = await api('/api/event/preview', body);
    if (event !== $('#eventKey').value.toLowerCase() || file !== $('#eventFile').files[0]) return;
    preview = {...data, body};
    $('#eventCal').innerHTML = '<option value="">Choose a saved camera…</option>' +
      [...state.calibrations].sort((a,b) => Number(b.path.includes(event)) - Number(a.path.includes(event)))
        .map(c => '<option value="' + esc(c.path) + '">' + esc(c.name) + '</option>').join('');
    $('#eventRows').innerHTML = data.rows.map(r =>
      '<label><input type="checkbox" value="' + esc(r.key) + '" ' + (r.status === 'ready' ? 'checked' : 'disabled') +
      '><b>' + esc(r.key.split('_')[1].toUpperCase()) + '</b><span>' + esc(r.blue.join(' · ') + ' vs ' + r.red.join(' · ')) +
      '</span><small>' + esc(r.status) + '</small></label>').join('');
    $('#eventOptions').hidden = false;
    updateSelection();
  } catch (err) { $('#eventError').textContent = err.message; }
  finally { $('#previewEvent').disabled = false; }
};
$('#liveStart').onclick = async () => {
  if (!preview) return;
  $('#liveStart').disabled = true;
  $('#eventError').textContent = '';
  try {
    await api('/api/live/start', {...preview.body, digest: preview.digest, url: $('#liveUrl').value,
      calibration: $('#eventCal').value, naming: $('#eventNaming').value, compact: $('#eventCompact').checked});
    await refresh();
  } catch (err) { $('#eventError').textContent = err.message; $('#liveStart').disabled = false; }
};
$('#liveStop').onclick = async () => {
  try { await api('/api/live/stop', {}); await refresh(); }
  catch (err) { toast(err.message); }
};
$('#eventStart').onclick = async () => {
  $('#eventStart').disabled = true;
  try {
    const batch = await api('/api/event/start', {...preview.body, digest: preview.digest,
      compact: $('#eventCompact').checked, selected: selectedMatches(),
      calibration: $('#eventCal').value, naming: $('#eventNaming').value});
    resetPreview();
    selectedJob = batch.first;
    await refresh();
    show('jobs');
    toast('Queued ' + batch.count + ' matches. Keep Auto Scout open.');
  } catch (err) {
    $('#eventError').textContent = err.message;
    if (preview) updateSelection();
  }
};
function renderBatches() {
  const box = $('#batchProgress');
  box.replaceChildren();
  for (const event of new Set(state.jobs.map(j => j.meta.event).filter(Boolean))) {
    const jobs = state.jobs.filter(j => j.meta.event === event);
    const n = status => jobs.filter(j => j.status === status).length;
    const row = document.createElement('div');
    row.className = 'inline';
    row.textContent = event + ' · ' + ['done','running','queued','failed','cancelled'].map(s => n(s) + ' ' + s).join(' · ');
    function control(action, label) {
      const button = document.createElement('button');
      button.className = 'ghost';
      button.textContent = label;
      button.onclick = async () => {
        try { await api('/api/event/' + action, {event}); await refresh(); }
        catch (e) { toast(e.message); }
      };
      row.append(button);
    }
    if (state.paused.includes(event)) {
      row.append(' · Paused after current step ');
      control('resume', 'Resume');
    } else if (n('running') || n('queued')) control('pause', 'Pause after step');
    if (n('failed')) control('restart', 'Retry failed');
    if (n('queued')) control('cancel', 'Cancel waiting matches');
    box.append(row);
  }
}

refresh().catch(e => toast('Could not reach the Auto Scout backend: ' + e.message, 10000));
