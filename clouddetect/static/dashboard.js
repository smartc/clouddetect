/* Dashboard: refresh the images when they change, "Run now", 24 h history chart. */
(() => {
  const CD = window.CD;

  // -- images --------------------------------------------------------------
  function refreshImg(id, show) {
    const img = document.getElementById(id), empty = document.getElementById(id + '-empty');
    if (!show) { img.hidden = true; empty.hidden = false; return; }
    const u = new URL(img.src, location.href);
    u.searchParams.set('t', Date.now());
    img.onload = () => { img.hidden = false; empty.hidden = true; };
    img.src = u.toString();
  }
  document.addEventListener('cd-status', e => {
    const j = e.detail;
    if (j.image_key !== CD.imageKey || j.model !== CD.model) {
      CD.imageKey = j.image_key; CD.model = j.model;
      refreshImg('img-latest', !!j.image_key); refreshImg('img-input', !!j.image_key);
    }
    if (j.reading_key !== CD.readingKey) { CD.readingKey = j.reading_key; loadHistory(); }
  });

  // -- run now -------------------------------------------------------------
  document.getElementById('run-now').addEventListener('click', async ev => {
    const msg = document.getElementById('run-msg');
    ev.target.disabled = true;
    try { await fetch(CD.run, {method: 'POST'}); msg.textContent = 'Started: results appear within a few seconds.'; }
    catch (e) { msg.textContent = 'Request failed.'; }
    setTimeout(() => { ev.target.disabled = false; msg.textContent = ''; }, 5000);
  });

  // -- history chart -------------------------------------------------------
  const COL = {clear: '#81c784', cloudy: '#e57373', held: '#ffb74d', unknown: '#78909c', daytime: '#64b5f6'};
  const LABEL = {clear: 'Clear', cloudy: 'Cloudy', unknown: 'Unknown', daytime: 'Daytime'};
  const SRC = {fresh: 'Fresh', stale: 'Stale', unreachable: 'Unreachable', never: 'Not seen'};
  const wrap = document.getElementById('hist-chart');
  const canvas = wrap.querySelector('canvas'), tip = wrap.querySelector('.tip');
  const HOURS = 24, H = 220, PAD = {l: 44, r: 12, t: 10, b: 46}, BAND = 14;
  let rows = [], geom = null;

  function bandColour(r) { return r.hold ? COL.held : COL[r.state] || COL.unknown; }

  function draw() {
    const w = wrap.clientWidth, dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr; canvas.height = H * dpr;
    canvas.style.width = w + 'px'; canvas.style.height = H + 'px';
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, H);
    const t1 = Date.now() / 1000, t0 = t1 - HOURS * 3600;
    const x = t => PAD.l + (t - t0) / (t1 - t0) * (w - PAD.l - PAD.r);
    const plotB = H - PAD.b - BAND - 6;
    const y = p => PAD.t + (1 - p) * (plotB - PAD.t);
    geom = {x, t0, t1, w};

    // grid + y labels (recessive)
    g.font = '11px Arial'; g.fillStyle = '#8899aa'; g.strokeStyle = '#2d3561'; g.lineWidth = 1;
    g.textAlign = 'right'; g.textBaseline = 'middle';
    [0, 0.5, 1].forEach(p => {
      g.beginPath(); g.moveTo(PAD.l, y(p) + 0.5); g.lineTo(w - PAD.r, y(p) + 0.5); g.stroke();
      g.fillText(Math.round(p * 100) + '%', PAD.l - 6, y(p));
    });
    // x labels every 3 h on the hour
    g.textAlign = 'center'; g.textBaseline = 'top';
    const first = Math.ceil(t0 / 3600) * 3600;
    for (let t = first; t <= t1; t += 3600) {
      const d = new Date(t * 1000);
      if (d.getHours() % 3) continue;
      g.fillText(String(d.getHours()).padStart(2, '0') + ':00', x(t), H - PAD.b + 22);
      g.beginPath(); g.moveTo(x(t) + 0.5, PAD.t); g.lineTo(x(t) + 0.5, plotB); g.stroke();
    }

    // state band: one segment per record, up to the next record (gaps > 5 min left empty)
    const bandY = H - PAD.b - BAND;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i], next = rows[i + 1];
      const end = next && next.t - r.t < 300 ? next.t : r.t + 60;
      g.fillStyle = bandColour(r);
      g.fillRect(x(r.t), bandY, Math.max(1, x(end) - x(r.t)), BAND);
    }

    // P(cloudy) line, broken where there was no reading for > 5 min
    g.strokeStyle = '#e0e0e0'; g.lineWidth = 2; g.lineJoin = 'round';
    g.beginPath();
    let prev = null;
    rows.forEach(r => {
      if (r.p == null) return;
      if (prev && r.t - prev.t <= 300) g.lineTo(x(r.t), y(r.p)); else g.moveTo(x(r.t), y(r.p));
      prev = r;
    });
    g.stroke();
  }

  function summarise() {
    const night = rows.filter(r => r.state !== 'daytime');
    const el = document.getElementById('hist-summary');
    if (!rows.length) { el.textContent = 'No history yet.'; return; }
    const n = s => night.filter(r => r.state === s && !r.hold).length;
    const held = night.filter(r => r.hold).length;
    const pct = k => night.length ? Math.round(k / night.length * 100) + '%' : '-';
    el.textContent = `Night cycles in the last ${HOURS} h: ${night.length} · Clear ${pct(n('clear'))} · ` +
      `Cloudy ${pct(n('cloudy'))} · Held ${pct(held)} · Unknown ${pct(n('unknown'))}`;
  }

  function nearest(px) {
    if (!geom || !rows.length) return null;
    let best = null, bd = Infinity;
    rows.forEach(r => { const d = Math.abs(geom.x(r.t) - px); if (d < bd) { bd = d; best = r; } });
    return bd < 12 ? best : null;
  }

  canvas.addEventListener('mousemove', ev => {
    const rect = canvas.getBoundingClientRect(), px = ev.clientX - rect.left;
    const r = nearest(px);
    if (!r) { tip.hidden = true; return; }
    const d = new Date(r.t * 1000);
    const state = (LABEL[r.state] || r.state) + (r.hold ? ' (held)' : '');
    tip.innerHTML = `<div class="tip-time">${d.toLocaleString()}</div>` +
      `<div><span class="sw" style="background:${bandColour(r)}"></span>${state}${r.safe ? ' · Safe' : ' · Unsafe'}</div>` +
      (r.raw ? `<div>Reading: ${r.raw}, P(cloudy) ${(r.p * 100).toFixed(1)}%</div>` : '') +
      `<div>Image: ${SRC[r.src] || r.src}${r.age != null ? `, ${Math.round(r.age / 60)} min old` : ''}</div>` +
      (r.model ? `<div>Model: ${r.model}</div>` : '');
    tip.hidden = false;
    const tx = Math.min(px + 14, geom.w - tip.offsetWidth - 4);
    tip.style.left = Math.max(0, tx) + 'px'; tip.style.top = '8px';
  });
  canvas.addEventListener('mouseleave', () => { tip.hidden = true; });

  async function loadHistory() {
    try { rows = await (await fetch(CD.history + '?hours=' + HOURS, {cache: 'no-store'})).json(); }
    catch (e) { return; }
    draw(); summarise();
  }
  window.addEventListener('resize', draw);
  setInterval(loadHistory, 60000);
  loadHistory();
})();
