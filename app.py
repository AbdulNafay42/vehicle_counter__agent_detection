"""
Web UI + API for the Vehicle Counting Agent.

This layer does NOT touch the detection logic. For every uploaded video it
launches the unchanged `vehicle_counter.py` as a subprocess, reads its real
stdout (progress lines, [COUNTED] events, final totals) and serves the
annotated video it writes.

Run:  python app.py      then open http://127.0.0.1:5000
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from queue import Queue

import cv2
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "jobs"
DATA.mkdir(parents=True, exist_ok=True)
AGENT = ROOT / "vehicle_counter.py"

ALLOWED_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD = 2 * 1024 ** 3  # 2 GB

app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
jobs_lock = threading.Lock()
jobs = {}                 # job_id -> dict (in-memory view, persisted to job.json)
procs = {}                # job_id -> running Popen
cancelled = set()
queue = Queue()

# Lines printed by vehicle_counter.py
RE_HEADER = re.compile(r"Source .*\|\s*(\d+)x(\d+) @ ([\d.]+) fps(?:\s*\|\s*(\d+) frames)?")
RE_LINE = re.compile(r"Counting line at y=(\d+)")
RE_PROGRESS = re.compile(r"\.\.\. (\d+)/(\d+) frames, total so far: (\d+)")
RE_COUNTED = re.compile(r"\[COUNTED\] frame (\d+): (\w+) \(id (\d+)\) crossed (\w+)\. Total so far: (\d+)")
RE_DONE = re.compile(r"Done\. Processed (\d+) frames")
RE_TOTAL = re.compile(r"Total vehicles counted: (\d+)")
RE_PLATE = re.compile(r"\[PLATE\] id (\d+) (\w+) (\S+) conf=([\d.]+) frame (\d+)")
RE_CLASS = re.compile(r"^\s+(\w+): (\d+)\s*$")


# ---------------------------------------------------------------- persistence
def job_dir(job_id):
    return DATA / job_id


def save(job):
    tmp = job_dir(job["id"]) / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
    os.replace(tmp, job_dir(job["id"]) / "job.json")


def load_all():
    for p in DATA.glob("*/job.json"):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if job.get("status") == "uploaded":      # abandoned before Start was pressed
            shutil.rmtree(p.parent, ignore_errors=True)
            continue
        if job.get("status") in ("queued", "processing", "encoding"):
            job["status"] = "failed"
            job["error"] = "Server restarted while this analysis was running."
            save(job)
        jobs[job["id"]] = job


def public(job):
    out = {k: v for k, v in job.items() if k != "log"}
    out["log_tail"] = job.get("log", [])[-40:]
    return out


def get_job(job_id):
    if not JOB_ID_RE.match(job_id):
        abort(404)
    job = jobs.get(job_id)
    if not job:
        abort(404)
    return job


# ------------------------------------------------------------------- pipeline
def build_stats(job):
    events = job["events"]
    fps = job["video"].get("fps") or 25.0
    by_dir = {"downward": 0, "upward": 0}
    for e in events:
        by_dir[e["direction"]] = by_dir.get(e["direction"], 0) + 1

    duration = job["video"].get("duration") or (job.get("frames_processed", 0) / fps)
    # counts per time bucket (about 12 buckets, whole seconds)
    bucket = max(1, round(duration / 12)) if duration else 1
    timeline = {}
    for e in events:
        b = int(e["time"] // bucket) * bucket
        timeline[b] = timeline.get(b, 0) + 1
    n_buckets = int(duration // bucket) + 1 if duration else 1
    series = [{"start": i * bucket, "count": timeline.get(i * bucket, 0)} for i in range(n_buckets)]

    proc_s = job.get("processing_seconds") or 0
    frames = job.get("frames_processed", 0)
    return {
        "unique_tracks_counted": len({e["track_id"] for e in events}),
        "direction": by_dir,
        "frames_processed": frames,
        "processing_seconds": proc_s,
        "processing_fps": round(frames / proc_s, 1) if proc_s else None,
        "vehicles_per_minute": round(job["total"] * 60 / duration, 1) if duration else None,
        "bucket_seconds": bucket,
        "timeline": series,
    }


def run_job(job):
    jid = job["id"]
    d = job_dir(jid)
    raw = d / "raw.mp4"
    final = d / "result.mp4"
    started = time.time()
    job.update(status="processing", started_at=started, progress=0.0, stage="Detecting & tracking vehicles")
    save(job)

    cmd = [sys.executable, "-u", str(AGENT), "--source", str(d / job["input_file"]), "--output", str(raw)]
    if job.get("plates_enabled"):
        cmd += ["--plates", "--plates-dir", str(d / "plates")]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    procs[jid] = p
    counts = {}
    last_save = 0
    try:
        for line in p.stdout:
            line = line.rstrip("\n")
            log = job["log"]
            log.append(line)
            if len(log) > 2000:
                del log[:500]
            if (m := RE_HEADER.search(line)):
                job["video"].update(width=int(m[1]), height=int(m[2]), fps=float(m[3]))
                if m[4]:
                    job["total_frames"] = int(m[4])
            elif (m := RE_LINE.search(line)):
                job["line_y"] = int(m[1])
            elif (m := RE_PROGRESS.search(line)):
                job["frames_done"], job["total_frames"] = int(m[1]), int(m[2])
                job["progress"] = round(int(m[1]) / max(1, int(m[2])) * 0.95, 4)
                job["running_total"] = int(m[3])
            elif (m := RE_COUNTED.search(line)):
                fps = job["video"].get("fps") or 25.0
                job["events"].append({"frame": int(m[1]), "time": round(int(m[1]) / fps, 2),
                                      "class": m[2], "track_id": int(m[3]), "direction": m[4]})
                job["running_total"] = int(m[5])
            elif (m := RE_PLATE.search(line)):
                fps = job["video"].get("fps") or 25.0
                job.setdefault("plates", []).append({"track_id": int(m[1]), "class": m[2], "text": m[3],
                                                     "confidence": float(m[4]), "frame": int(m[5]),
                                                     "time": round(int(m[5]) / fps, 2)})
            elif (m := RE_DONE.search(line)):
                job["frames_processed"] = int(m[1])
            elif (m := RE_TOTAL.search(line)):
                job["total"] = int(m[1])
            elif (m := RE_CLASS.match(line)):
                counts[m[1]] = int(m[2])
            if time.time() - last_save > 1:
                save(job)
                last_save = time.time()
        code = p.wait()
    finally:
        procs.pop(jid, None)

    if jid in cancelled:
        cancelled.discard(jid)
        job.update(status="cancelled", error="Analysis was cancelled.")
        save(job)
        return
    if code != 0 or "total" not in job or not raw.exists() or raw.stat().st_size == 0:
        tail = [l for l in job["log"] if l.strip()][-6:]
        job.update(status="failed", error="The agent exited with an error (code %s).\n%s" % (code, "\n".join(tail)))
        save(job)
        return

    job["counts"] = counts
    job["processing_seconds"] = round(time.time() - started, 1)

    # The agent writes mp4v, which most browsers cannot play. Re-encode to H.264.
    job.update(status="encoding", stage="Preparing video for playback", progress=0.96)
    save(job)
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        r = subprocess.run([ff, "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", "-an", str(final)],
                           capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-400:])
    except Exception as exc:  # fall back to raw output so results are still available
        job["playback_warning"] = "Could not convert video for browser playback: %s" % exc
        shutil.copyfile(raw, final)
    else:
        job["download_raw"] = True

    job["stats"] = build_stats(job)
    job.update(status="completed", progress=1.0, stage="Completed", finished_at=time.time())
    save(job)


def worker():
    while True:
        jid = queue.get()
        job = jobs.get(jid)
        if not job or job["status"] != "queued":
            continue
        try:
            run_job(job)
        except Exception as exc:
            job.update(status="failed", error="Unexpected error: %s" % exc)
            save(job)


# ---------------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/upload")
def upload():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(error="No video file was provided."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify(error="Unsupported file type '%s'. Use: %s." % (ext or "none", ", ".join(sorted(ALLOWED_EXT)))), 400

    jid = uuid.uuid4().hex[:12]
    d = job_dir(jid)
    d.mkdir(parents=True)
    input_name = "input" + ext            # never trust the client's filename on disk
    path = d / input_name
    try:
        f.save(path)
        cap = cv2.VideoCapture(str(path))
        ok = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok = ok and cap.read()[0]
        cap.release()
    except Exception:
        ok = False
    if not ok:
        shutil.rmtree(d, ignore_errors=True)
        return jsonify(error="That file could not be read as a video. It may be corrupt or use an unsupported codec."), 400

    job = {
        "id": jid, "name": re.sub(r"[^\w.\- ()]", "_", Path(f.filename).name)[:120],
        "input_file": input_name, "size": path.stat().st_size, "status": "uploaded",
        "created_at": time.time(), "progress": 0.0, "stage": "Uploaded", "events": [], "log": [],
        "video": {"width": w, "height": h, "fps": fps or None,
                  "duration": round(n / fps, 2) if fps and n else None},
    }
    with jobs_lock:
        jobs[jid] = job
    save(job)
    return jsonify(public(job)), 201


@app.post("/api/jobs/<job_id>/start")
def start(job_id):
    job = get_job(job_id)
    with jobs_lock:
        if job["status"] != "uploaded":
            return jsonify(error="This video has already been submitted."), 409
        body = request.get_json(silent=True) or {}
        job["plates_enabled"] = bool(body.get("plates"))
        job["status"] = "queued"
        job["stage"] = "Waiting for the agent"
        save(job)
    queue.put(job_id)
    return jsonify(public(job))


@app.post("/api/jobs/<job_id>/cancel")
def cancel(job_id):
    job = get_job(job_id)
    if job["status"] == "queued":
        job.update(status="cancelled", error="Analysis was cancelled.")
        save(job)
    elif job["status"] == "processing" and job_id in procs:
        cancelled.add(job_id)
        procs[job_id].terminate()
    return jsonify(public(job))


@app.get("/api/jobs")
def list_jobs():
    items = [public(j) for j in jobs.values() if j["status"] != "uploaded"]
    items.sort(key=lambda j: j["created_at"], reverse=True)
    for j in items:
        j.pop("events", None)
        j.pop("log_tail", None)
    return jsonify(items)


@app.get("/api/jobs/<job_id>")
def one(job_id):
    return jsonify(public(get_job(job_id)))


@app.delete("/api/jobs/<job_id>")
def delete(job_id):
    job = get_job(job_id)
    if job["status"] in ("processing", "encoding", "queued"):
        return jsonify(error="Cancel the analysis before deleting it."), 409
    with jobs_lock:
        jobs.pop(job_id, None)
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
    return jsonify(ok=True)


@app.get("/api/stats")
def overall():
    done = [j for j in jobs.values() if j["status"] == "completed"]
    by_class = {}
    for j in done:
        for k, v in j.get("counts", {}).items():
            by_class[k] = by_class.get(k, 0) + v
    return jsonify(
        total_vehicles=sum(j["total"] for j in done),
        videos_processed=len(done),
        failed=sum(1 for j in jobs.values() if j["status"] == "failed"),
        by_class=by_class,
        total_duration=round(sum(j["video"].get("duration") or 0 for j in done), 1),
    )


@app.get("/media/<job_id>/<kind>")
def media(job_id, kind):
    job = get_job(job_id)
    if kind.startswith("plate-"):                      # plate-<track id>: saved crop of the plate
        tid = kind[6:]
        if not tid.isdigit():
            abort(404)
        p = job_dir(job_id) / "plates" / f"{tid}.jpg"
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="image/jpeg")
    files = {"result": "result.mp4", "original": job["input_file"], "raw": "raw.mp4"}
    if kind not in files:
        abort(404)
    p = job_dir(job_id) / files[kind]
    if not p.exists():
        abort(404)
    dl = request.args.get("download")
    stem = Path(job["name"]).stem
    return send_file(p, conditional=True, mimetype="video/mp4" if kind != "original" else None,
                     as_attachment=bool(dl), download_name=f"{stem}_analyzed.mp4" if kind == "result" else
                     (f"{stem}_analyzed_raw.mp4" if kind == "raw" else job["name"]))


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File is too large (limit 2 GB)."), 413


if __name__ == "__main__":
    load_all()
    threading.Thread(target=worker, daemon=True).start()
    print("Vehicle Counter UI -> http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True)
