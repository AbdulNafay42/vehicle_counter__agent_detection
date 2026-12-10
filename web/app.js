"use strict";
const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const COLORS = { car: "var(--c-car)", motorcycle: "var(--c-motorcycle)", bus: "var(--c-bus)", truck: "var(--c-truck)" };
const color = k => COLORS[k] || "var(--c-other)";
const ICON = {
  up: '<svg viewBox="0 0 24 24"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z"/></svg>',
  dl: '<svg viewBox="0 0 24 24"><path d="M12 4v12M7 11l5 5 5-5"/><path d="M4 20h16"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
};

/* ---------- helpers ---------- */
function fmtSize(b) { if (b < 1024 ** 2) return (b / 1024).toFixed(0) + " KB"; if (b < 1024 ** 3) return (b / 1024 ** 2).toFixed(1) + " MB"; return (b / 1024 ** 3).toFixed(2) + " GB"; }
function fmtDur(s) { if (!s && s !== 0) return "—"; s = Math.round(s); const m = Math.floor(s / 60); return `${m}:${String(s % 60).padStart(2, "0")}`; }
function fmtDate(t) { return new Date(t * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }); }
function toast(msg, err) { const t = document.createElement("div"); t.className = "toast" + (err ? " err" : ""); t.textContent = msg; $("#toasts").append(t); setTimeout(() => t.remove(), 5000); }
async function api(url, opts) {
  let r;
  try { r = await fetch(url, opts); } catch { throw new Error("Cannot reach the server. Is app.py still running?"); }
  let data = null; try { data = await r.json(); } catch { }
  if (!r.ok) throw new Error((data && data.error) || `Request failed (${r.status})`);
  return data;
}
const ACTIVE = ["queued", "processing", "encoding"];
let timer = null;
function stopTimer() { clearInterval(timer); timer = null; }

function bars(counts, total) {
  const keys = Object.keys(counts);
  if (!keys.length) return '<p class="muted">No data yet.</p>';
  const max = Math.max(1, ...Object.values(counts));
  return `<div class="bars">${keys.sort((a, b) => counts[b] - counts[a]).map(k => `
    <div class="bar-row"><div class="top"><span class="name"><i class="swatch" style="background:${color(k)}"></i>${esc(k)}</span>
    <span class="tnum"><b>${counts[k]}</b>${total ? ` <span class="muted">· ${Math.round(counts[k] / total * 100)}%</span>` : ""}</span></div>
    <div class="track"><div class="fill" style="width:${counts[k] / max * 100}%;background:${color(k)}"></div></div></div>`).join("")}</div>`;
}
function badge(s) { return `<span class="badge ${s}">${esc(s[0].toUpperCase() + s.slice(1))}</span>`; }
function jobRow(j, extra = "") {
  const target = j.status === "completed" ? `#/results/${j.id}` : `#/processing/${j.id}`;
  return `<div class="row"><a class="thumb" href="${target}">${ICON.play}</a>
    <div class="grow"><div class="title">${esc(j.name)}</div><div class="meta">${fmtDate(j.created_at)} · ${fmtDur(j.video.duration)} · ${fmtSize(j.size)}</div></div>
    ${j.status === "completed" ? `<div class="big">${j.total}<div class="meta" style="font-weight:400">vehicles</div></div>` : ""}
    ${badge(j.status)}${extra}</div>`;
}

/* ---------- Dashboard ---------- */
async function dashboard() {
  const [s, jobs] = await Promise.all([api("/api/stats"), api("/api/jobs")]);
  const completed = jobs.filter(j => j.status === "completed");
  view.innerHTML = `
  <div class="grid g4">
    <div class="card kpi"><div class="label">Total vehicles detected</div><div class="value">${s.total_vehicles}</div><div class="sub">across all analyses</div></div>
    <div class="card kpi"><div class="label">Videos processed</div><div class="value">${s.videos_processed}</div><div class="sub">${s.failed ? s.failed + " failed" : "all successful"}</div></div>
    <div class="card kpi"><div class="label">Footage analysed</div><div class="value">${fmtDur(s.total_duration)}</div><div class="sub">minutes : seconds</div></div>
    <div class="card kpi"><div class="label">Avg. per video</div><div class="value">${s.videos_processed ? Math.round(s.total_vehicles / s.videos_processed) : "—"}</div><div class="sub">vehicles counted</div></div>
  </div>
  <div class="grid g2" style="margin-top:18px">
    <div class="card"><h2>Vehicle categories</h2>${completed.length ? bars(s.by_class, s.total_vehicles) : '<div class="empty"><h3>No analyses yet</h3>Upload a traffic video to see category analytics.<br><a class="btn primary" href="#/analyze">Analyse a video</a></div>'}</div>
    <div class="card"><h2>Recent analyses</h2>${jobs.length ? `<div class="list">${jobs.slice(0, 5).map(jobRow).join("")}</div>` : '<div class="empty">Nothing here yet.</div>'}</div>
  </div>`;
}

/* ---------- Video Analysis (upload) ---------- */
let pending = null; // { file, url, duration }
function clearPending() { if (pending) URL.revokeObjectURL(pending.url); pending = null; }

function analyze() {
  if (!pending) {
    view.innerHTML = `<div class="drop" id="drop"><div class="ico">${ICON.up}</div>
      <h3>Drag &amp; drop a traffic video</h3><p>MP4, MOV, AVI, MKV, WebM · up to 2 GB</p>
      <button class="btn primary" id="browse">Browse files</button>
      <input type="file" id="file" accept="video/*,.mkv,.avi,.mov,.mp4,.webm,.m4v" hidden></div>`;
    const drop = $("#drop"), input = $("#file");
    $("#browse").onclick = e => { e.stopPropagation(); input.click(); };
    drop.onclick = () => input.click();
    input.onchange = () => input.files[0] && pick(input.files[0]);
    ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", e => e.dataTransfer.files[0] && pick(e.dataTransfer.files[0]));
    return;
  }
  const f = pending.file;
  view.innerHTML = `<div class="card"><h2>Preview</h2>
    <video id="pv" src="${pending.url}" controls preload="metadata"></video>
    <div class="fileinfo"><div><small>File name</small><b>${esc(f.name)}</b></div><div><small>Size</small><b>${fmtSize(f.size)}</b></div><div><small>Duration</small><b id="dur">${fmtDur(pending.duration)}</b></div></div>
    <div class="actions"><button class="btn primary" id="start">Start Analysis</button><button class="btn" id="replace">Replace video</button><button class="btn danger" id="remove">Remove</button>
    <span id="upl" class="muted"></span></div>
    <label class="opt"><input type="checkbox" id="plates"> <span><b>Read number plates</b><small>Slower. Works only when plates are large and sharp in the video (about 50 px wide or more).</small></span></label>
    <input type="file" id="file" accept="video/*,.mkv,.avi,.mov,.mp4,.webm,.m4v" hidden>
    <div id="pvwarn"></div></div>`;
  const pv = $("#pv");
  pv.onloadedmetadata = () => { pending.duration = pv.duration; $("#dur").textContent = fmtDur(pv.duration); };
  pv.onerror = () => { $("#pvwarn").innerHTML = '<div class="alert warn" style="margin-top:14px">Your browser can\'t preview this format, but the agent may still be able to process it.</div>'; };
  $("#replace").onclick = () => $("#file").click();
  $("#file").onchange = e => e.target.files[0] && pick(e.target.files[0]);
  $("#remove").onclick = () => { clearPending(); analyze(); };
  $("#start").onclick = startAnalysis;
}
function pick(file) {
  if (!/\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(file.name)) return toast("Unsupported file type. Choose a video file.", true);
  clearPending();
  pending = { file, url: URL.createObjectURL(file), duration: null };
  analyze();
}
function startAnalysis() {
  const btn = $("#start"), upl = $("#upl");
  btn.disabled = true; $("#replace").disabled = true; $("#remove").disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Uploading';
  const wantPlates = $("#plates").checked;
  const fd = new FormData(); fd.append("video", pending.file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = e => { if (e.lengthComputable) upl.textContent = Math.round(e.loaded / e.total * 100) + "% uploaded"; };
  const fail = msg => { toast(msg, true); analyze(); };
  xhr.onerror = () => fail("Upload failed: cannot reach the server.");
  xhr.onload = async () => {
    let data = {}; try { data = JSON.parse(xhr.responseText); } catch { }
    if (xhr.status !== 201) return fail(data.error || `Upload failed (${xhr.status}).`);
    try {
      await api(`/api/jobs/${data.id}/start`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ plates: wantPlates }) });
      clearPending();
      location.hash = `#/processing/${data.id}`;
    } catch (e) { fail(e.message); }
  };
  xhr.send(fd);
}

/* ---------- Processing ---------- */
async function currentJob(id) {
  if (id) return api(`/api/jobs/${id}`);
  const jobs = await api("/api/jobs");
  return jobs.find(j => ACTIVE.includes(j.status)) || jobs[0] || null;
}
async function processing(id) {
  const job = await currentJob(id);
  if (!job) { view.innerHTML = '<div class="card empty"><h3>No analysis running</h3>Upload a video to get started.<br><a class="btn primary" href="#/analyze">Analyse a video</a></div>'; return; }
  if (job.status === "completed") { location.replace(`#/results/${job.id}`); return; }
  paintProcessing(job);
  if (ACTIVE.includes(job.status)) {
    timer = setInterval(async () => {
      try {
        const j = await api(`/api/jobs/${job.id}`);
        if (j.status === "completed") { stopTimer(); toast("Analysis complete"); location.hash = `#/results/${j.id}`; return; }
        paintProcessing(j);
        if (!ACTIVE.includes(j.status)) stopTimer();
      } catch (e) { stopTimer(); toast(e.message, true); }
    }, 1000);
  }
}
function paintProcessing(j) {
  const idx = { queued: 0, processing: 1, encoding: 2 }[j.status];
  const pct = Math.round((j.progress || 0) * 100);
  const failed = j.status === "failed" || j.status === "cancelled";
  const labels = ["Queued", "Detecting & tracking", "Preparing playback"];
  const steps = labels.map((l, i) => `<div class="step ${!failed && idx === i ? "on" : (!failed && idx > i) ? "done" : ""}">${i + 1}. ${l}</div>`).join("");
  const have = j.total_frames && j.frames_done;
  view.innerHTML = `<div class="card">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">
      <div><h2 style="font-size:18px;margin-bottom:2px">${esc(j.name)}</h2><div class="muted">${fmtDur(j.video.duration)} · ${j.video.width || "?"}×${j.video.height || "?"} · ${fmtSize(j.size)}</div></div>${badge(j.status)}</div>
    ${failed ? `<div class="alert" style="margin-top:18px"><b>${j.status === "cancelled" ? "Cancelled" : "Analysis failed"}</b>\n${esc(j.error || "")}</div>
      <div class="actions" style="margin-top:16px"><a class="btn primary" href="#/analyze">Try another video</a></div>` : `
    <div style="margin:22px 0 8px;display:flex;justify-content:space-between"><b>${esc(j.stage || "")}</b><span class="tnum muted">${j.status === "queued" ? "" : pct + "%"}</span></div>
    <div class="progress ${j.status === "queued" || (j.status === "processing" && !have) ? "indet" : ""}"><i style="width:${pct}%"></i></div>
    <div class="muted" style="margin-top:8px;font-size:13.5px">${have ? `Frame ${j.frames_done} of ${j.total_frames} · ` : ""}${j.running_total != null ? `${j.running_total} vehicles counted so far` : j.events.length ? `${j.events.length} vehicles counted so far` : "Starting up — the first run may download model weights"}</div>
    <div class="steps">${steps}</div>
    <div class="actions" style="margin-top:14px"><button class="btn danger" id="cancel" ${j.status === "encoding" ? "disabled" : ""}>Cancel analysis</button></div>`}
    <h2 style="margin:24px 0 10px">Agent output</h2>
    <pre class="log" id="log">${esc((j.log_tail || []).join("\n") || "Waiting for output…")}</pre></div>`;
  const log = $("#log"); log.scrollTop = log.scrollHeight;
  const c = $("#cancel"); if (c) c.onclick = async () => { c.disabled = true; try { await api(`/api/jobs/${j.id}/cancel`, { method: "POST" }); } catch (e) { toast(e.message, true); } };
}

/* ---------- Results ---------- */
let resultTab = "annotated";
async function results(id) {
  let j;
  if (id) j = await api(`/api/jobs/${id}`);
  else { const jobs = await api("/api/jobs"); j = jobs.find(x => x.status === "completed"); if (j) j = await api(`/api/jobs/${j.id}`); }
  if (!j) { view.innerHTML = '<div class="card empty"><h3>No results yet</h3>Completed analyses will show up here.<br><a class="btn primary" href="#/analyze">Analyse a video</a></div>'; return; }
  if (j.status !== "completed") { location.replace(`#/processing/${j.id}`); return; }
  const st = j.stats;
  const maxB = Math.max(1, ...st.timeline.map(t => t.count));
  const events = [...j.events].reverse();
  view.innerHTML = `
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px;flex-wrap:wrap"><div style="flex:1;min-width:200px"><div style="font-size:18px;font-weight:600">${esc(j.name)}</div><div class="muted">Analysed ${fmtDate(j.finished_at)}</div></div>
    <a class="btn primary" href="/media/${j.id}/result?download=1">${ICON.dl} Download video</a>
    <button class="btn danger" id="del">Delete</button></div>
  ${j.playback_warning ? `<div class="alert warn" style="margin-bottom:16px">${esc(j.playback_warning)}</div>` : ""}
  <div class="grid g-res">
    <div class="card"><div class="tabs"><button data-t="annotated" class="${resultTab === "annotated" ? "on" : ""}">Annotated</button><button data-t="original" class="${resultTab === "original" ? "on" : ""}">Original</button></div>
      <video id="rv" controls preload="metadata" src="/media/${j.id}/${resultTab === "annotated" ? "result" : "original"}"></video>
      <p class="muted" style="margin:12px 0 0;font-size:13px">Boxes show detected vehicles with their track ID and confidence. The red line is the counting line; green dots are vehicles already counted.</p></div>
    <div class="grid">
      <div class="card"><div class="muted" style="font-weight:500">Total vehicles counted</div><div class="total-hero"><b>${j.total}</b><span class="muted">${st.vehicles_per_minute != null ? st.vehicles_per_minute + " / min" : ""}</span></div>${bars(j.counts, j.total)}</div>
      <div class="card"><h2>Tracking statistics</h2><div class="stats">
        <div class="stat"><small>Unique tracks counted</small><b>${st.unique_tracks_counted}</b></div>
        <div class="stat"><small>Frames processed</small><b>${st.frames_processed}</b></div>
        <div class="stat"><small>Downward crossings</small><b>${st.direction.downward || 0}</b></div>
        <div class="stat"><small>Upward crossings</small><b>${st.direction.upward || 0}</b></div>
        <div class="stat"><small>Processing time</small><b>${fmtDur(st.processing_seconds)}</b></div>
        <div class="stat"><small>Speed</small><b>${st.processing_fps ?? "—"} fps</b></div></div></div>
    </div>
  </div>
  ${j.plates_enabled ? `<div class="card" style="margin-top:18px"><h2>Number plates</h2>${(j.plates || []).length ? `<div class="scroll"><table><thead><tr><th>Image</th><th>Reading</th><th>Vehicle</th><th>Track</th><th>Time</th><th>Confidence</th></tr></thead><tbody>${j.plates.map(p => `<tr data-t="${p.time}" style="cursor:pointer"><td><img class="platecrop" src="/media/${j.id}/plate-${p.track_id}" alt="" loading="lazy"></td><td><span class="plate">${esc(p.text)}</span></td><td>${esc(p.class)}</td><td class="tnum">#${p.track_id}</td><td class="tnum">${fmtDur(p.time)}</td><td class="tnum">${Math.round(p.confidence * 100)}%</td></tr>`).join("")}</tbody></table></div><p class="muted" style="font-size:13px;margin:10px 0 0">Compare each reading with the plate image. The reader only knows Latin letters and digits, so it can drop or misread other characters (for example a Chinese province character at the start of a plate).</p>` : '<p class="muted">No plates could be read confidently. Plates need to be large and sharp in the footage (about 50 px wide or more).</p>'}</div>` : ""}
  <div class="grid g2" style="margin-top:18px">
    <div class="card"><h2>Vehicles over time <span class="muted" style="font-weight:400">· per ${st.bucket_seconds}s</span></h2>
      <div class="chart">${st.timeline.map(t => `<div class="col" title="${fmtDur(t.start)}: ${t.count}"><i style="height:${t.count / maxB * 100}%"></i><span>${fmtDur(t.start)}</span></div>`).join("")}</div></div>
    <div class="card"><h2>Counting events</h2>${events.length ? `<div class="scroll"><table><thead><tr><th>Time</th><th>Class</th><th>Track</th><th>Direction</th></tr></thead><tbody>${events.map(e => `<tr data-t="${e.time}" style="cursor:pointer"><td class="tnum">${fmtDur(e.time)}</td><td><i class="swatch" style="background:${color(e.class)}"></i> ${esc(e.class)}</td><td class="tnum">#${e.track_id}</td><td>${esc(e.direction)}</td></tr>`).join("")}</tbody></table></div>` : '<p class="muted">No vehicles crossed the counting line.</p>'}</div>
  </div>`;
  const rv = $("#rv");
  view.querySelectorAll(".tabs button").forEach(b => b.onclick = () => { resultTab = b.dataset.t; results(id || j.id); });
  view.querySelectorAll("tr[data-t]").forEach(tr => tr.onclick = () => { rv.currentTime = Math.max(0, +tr.dataset.t - 1.5); rv.play(); rv.scrollIntoView({ behavior: "smooth", block: "center" }); });
  $("#del").onclick = () => delJob(j.id, () => location.hash = "#/history");
}
async function delJob(id, done) {
  if (!confirm("Delete this analysis and its video files?")) return;
  try { await api(`/api/jobs/${id}`, { method: "DELETE" }); toast("Deleted"); done(); } catch (e) { toast(e.message, true); }
}

/* ---------- History ---------- */
async function history() {
  const jobs = await api("/api/jobs");
  if (!jobs.length) { view.innerHTML = '<div class="card empty"><h3>No history yet</h3>Your analyses will be listed here.<br><a class="btn primary" href="#/analyze">Analyse a video</a></div>'; return; }
  view.innerHTML = `<div class="card"><div class="list">${jobs.map(j => jobRow(j,
    `<a class="btn sm" href="${j.status === "completed" ? "#/results/" : "#/processing/"}${j.id}">${j.status === "completed" ? "Open" : "View"}</a>` +
    (ACTIVE.includes(j.status) ? "" : `<button class="icon-btn" data-del="${j.id}" title="Delete">${ICON.x}</button>`))).join("")}</div></div>`;
  view.querySelectorAll("[data-del]").forEach(b => b.onclick = () => delJob(b.dataset.del, history));
}

/* ---------- router ---------- */
const TITLES = { dashboard: "Dashboard", analyze: "Video Analysis", processing: "Processing", results: "Results", history: "History" };
const ROUTES = { dashboard, analyze, processing, results, history };
async function route() {
  stopTimer();
  const [, page = "dashboard", id] = (location.hash || "#/dashboard").split("/");
  const name = ROUTES[page] ? page : "dashboard";
  $("#pageTitle").textContent = TITLES[name];
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.nav === name));
  $("#sidebar").classList.remove("open");
  try { await ROUTES[name](id); } catch (e) { view.innerHTML = `<div class="alert">${esc(e.message)}</div>`; }
}
window.addEventListener("hashchange", route);
$("#menuBtn").onclick = () => $("#sidebar").classList.toggle("open");
// pulsing dot in nav while something is running
setInterval(async () => { try { const j = await api("/api/jobs"); $("#navDot").hidden = !j.some(x => ACTIVE.includes(x.status)); } catch { } }, 3000);
route();
