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
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('active', b.dataset.view === view || (view === 'viewer' && b.dataset.view === 'maps')));
  if (view === 'jobs') renderJobs();
}
document.querySelectorAll('nav button, [data-go]').forEach(b => b.onclick = () => show(b.dataset.view || b.dataset.go));

async function refresh() {
  state = await api('/api/state');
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
  currentMap = m;
  $('#viewerTitle').textContent = m.name;
  $('#viewerFrame').src = `/runs/${encodeURIComponent(m.name)}/animation.html`;
  show('viewer');
}
$('#viewerShare').onclick = () => currentMap && share(currentMap.name);
$('#viewerReveal').onclick = () => currentMap && api('/api/reveal', {path: `runs/${currentMap.name}/animation.html`}).catch(e => toast(e.message));
$('#viewerTab').onclick = () => currentMap && window.open(`/runs/${encodeURIComponent(currentMap.name)}/animation.html`, '_blank');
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
  $('#reuseHint').textContent = reuse ? 'Skips tracking and naming and reuses that run’s robot names. Only the map is redrawn (about 1 min).'
    : 'Tracks every robot, reads bumpers, learns each robot’s look for this match and solves the names.';
  const steps = reuse ? ($('#fBridge').checked ? 'draw the map, filling gaps if that run has not been bridged' : 'draw the map')
    : `track robots → name robots${$('#fBridge').checked ? ' → fill trench passes' : ''} → draw the map`;
  $('#estimate').innerHTML = `<b>Steps:</b> ${steps}. Time: about ${reuse ? '1–3' : '12–20'} minutes on this Mac. Cost: $0, no Claude API calls.` +
    (state.platform !== 'Darwin' && !reuse ? '<br><span class="warn">Bumper number reading uses Apple Vision and only works on macOS for now.</span>' : '');
}
['#fMatch', '#fReuse', '#fBridge', '#fName'].forEach(id => $(id).addEventListener('input', updateForm));
$('#newForm').onsubmit = async e => {
  e.preventDefault(); $('#formError').textContent = '';
  try {
    const job = await api('/api/jobs', {match: $('#fMatch').value, video: $('#fVideo').value, calibration: $('#fCal').value,
      start: +$('#fStart').value, duration: +$('#fDur').value, reuse: $('#fReuse').value, bridge: $('#fBridge').checked, name: $('#fName').value.trim()});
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
  const list = $('#jobList');
  list.innerHTML = state.jobs.length ? '' : '<div class="empty">No jobs yet in this session. Start one from <b>New map</b>.</div>';
  for (const j of state.jobs) {
    const row = document.createElement('div');
    row.className = 'card job-row' + (j.id === selectedJob ? ' sel' : '');
    row.innerHTML = `<b>${esc(j.name)}</b><span class="sub" style="color:var(--muted)">${ago(j.created)}</span><div class="spacer"></div>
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
  $('#jobMeta').textContent = `${j.meta.match} · ${j.meta.video} · start ${j.meta.start}s for ${j.meta.duration}s`;
  $('#jobStatus').className = `pill ${j.status}`; $('#jobStatus').textContent = j.status;
  $('#jobCancel').hidden = !(j.status === 'running' || j.status === 'queued');
  $('#jobOpen').hidden = j.status !== 'done';
  $('#jobError').textContent = j.error || '';
  $('#jobSteps').innerHTML = j.steps.map((s, i) => `<li class="${s.status}"><span class="dot">${s.status === 'done' ? '✓' : s.status === 'failed' ? '!' : i + 1}</span>
    ${esc(s.title)}<span class="time">${s.status === 'pending' ? '' : s.status === 'skipped' ? 'skipped' : dur(s.started, s.ended)}</span></li>`).join('');
  const log = $('#jobLog'), atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  log.textContent = j.log || 'Waiting for output…';
  if (atBottom) log.scrollTop = log.scrollHeight;
  $('#jobLogReveal').onclick = () => api('/api/reveal', {path: j.log_path}).catch(e => toast(e.message));
  $('#jobCancel').onclick = async () => { await api(`/api/jobs/${j.id}/cancel`, {}); pollJob(); };
  $('#jobOpen').onclick = async () => { await refresh(); const m = state.maps.find(x => x.name === j.meta.map); if (m) openMap(m); };
  const live = j.status === 'running' || j.status === 'queued';
  if (state.jobs.find(x => x.id === j.id)?.status !== j.status) refresh();
  if (live && $('#view-jobs').classList.contains('active')) jobTimer = setTimeout(pollJob, 1500);
}
setInterval(() => { if (state && state.busy) refresh(); }, 5000);
refresh().catch(e => toast('Could not reach the Auto Scout backend: ' + e.message, 10000));
