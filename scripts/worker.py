#!/usr/bin/env python3
"""MassContent InfiniteTalk worker: claim a job, run generate.py, upload the MP4, report; stop when idle.

Every call is a JSON POST to {MASSCONTENT_BASE_URL}/api/workers/runpod/<route> with the x-pipeline-secret header.
Environment: MASSCONTENT_BASE_URL, WORKER_SECRET, IDLE_EXIT_SECONDS (600), HEARTBEAT_SECONDS (45),
POLL_EMPTY_SECONDS (10), RUNPOD_POD_ID (RunPod) or NOVITA_WORKER_NAME (Novita).
`worker.py --terminate <reason>` only asks the server to stop this machine (boot.sh uses it).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from generate import free_ram_mb, gpu_info

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = "/workspace/logs"
JOBS = "/workspace/jobs"
GENERATE_TIMEOUT = 7200  # generate.py gives ComfyUI 5400 s, this is the outer guard
UPLOAD_TRIES, UPLOAD_BUDGET, UPLOAD_PAUSES = 4, 960, (15, 45, 120)
COMFY_FREE = "http://127.0.0.1:8188/free"
PROGRESS = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def env_seconds(name, default):
    return float(os.environ.get(name) or default)


def identity():
    pod = os.environ.get("RUNPOD_POD_ID")
    return ("runpod", pod) if pod else ("novita", os.environ.get("NOVITA_WORKER_NAME", ""))


def post(route, body, timeout=60):
    provider, pod = identity()
    req = urllib.request.Request(
        os.environ["MASSCONTENT_BASE_URL"].rstrip("/") + "/api/workers/runpod/" + route,
        data=json.dumps({"provider": provider, "podId": pod, **body}).encode(),
        headers={"Content-Type": "application/json", "x-pipeline-secret": os.environ["WORKER_SECRET"]},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def retriable(status):
    """A network error (None), 408, 429 or 5xx is worth another try; any other refusal is final."""
    return status is None or status in (408, 429) or status >= 500


def post_retry(route, body, tries=3):
    for i in range(tries):
        try:
            return post(route, body)
        except urllib.error.HTTPError as e:
            if not retriable(e.code) or i == tries - 1:
                raise
        except OSError:
            if i == tries - 1:
                raise
        time.sleep(5 * 3 ** i)


def curl_get(url, path, what):
    # No check=True: its error message would carry the presigned URL into the logs served on :8189.
    if subprocess.run(["curl", "-fsS", "--retry", "3", "--retry-delay", "5", "--max-time", "600",
                       "-o", path, url]).returncode:
        raise RuntimeError(f"download of the {what} failed")


def curl_put(path, url, max_time):
    """One PUT of the MP4 (the URL is signed with Content-Type video/mp4): HTTP status, or None on network error."""
    r = subprocess.run(["curl", "-sS", "-X", "PUT", "-H", "Content-Type: video/mp4", "--upload-file", path,
                        "-o", os.devnull, "-w", "%{http_code}", "--max-time", str(max(1, int(max_time))), url],
                       capture_output=True, text=True)
    code = r.stdout.strip()
    return int(code) if r.returncode == 0 and code.isdigit() and code != "000" else None


def upload(path, url, put=curl_put, sleep=time.sleep, clock=time.monotonic):
    """4 tries within 960 s on network error, 408, 429 or 5xx; a clean refusal fails at once."""
    deadline = clock() + UPLOAD_BUDGET
    for attempt in range(UPLOAD_TRIES):
        status = put(path, url, deadline - clock())
        if status is not None and 200 <= status < 300:
            return
        if not retriable(status):
            raise RuntimeError(f"upload refused: HTTP {status}")
        pause = UPLOAD_PAUSES[min(attempt, len(UPLOAD_PAUSES) - 1)]
        if attempt == UPLOAD_TRIES - 1 or clock() + pause >= deadline:
            break
        log(f"upload try {attempt + 1} failed ({status or 'network error'}), next in {pause}s")
        sleep(pause)
    raise RuntimeError(f"upload failed after {attempt + 1} tries ({status or 'network error'})")


def tail(path, lines):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return ""


def heartbeat(job_id, log_path, started, stop, every):
    while not stop.wait(every):
        text = tail(log_path, 400)
        found = PROGRESS.findall(text)
        done, total = (int(found[-1][0]), int(found[-1][1])) if found else (0, 0)
        minutes = (time.time() - started) / 60
        try:
            post("progress", {"jobId": job_id, "framesDone": done, "framesTotal": total,
                              "framesPerMin": round(done / minutes, 2) if minutes > 0 else 0.0,
                              "log": "\n".join(text.splitlines()[-50:])})
        except Exception as e:  # a missed heartbeat is not fatal: the next one follows
            log(f"progress not sent: {e}")


def run_generate(args, log_path):
    with open(log_path, "ab") as out:
        p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "generate.py"), *args],
                             stdout=out, stderr=subprocess.STDOUT)
        try:
            return p.wait(timeout=GENERATE_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise RuntimeError(f"generate.py killed after {GENERATE_TIMEOUT}s")


def video_seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return round(float(out), 3)


def error_text(message, log_path, limit=4000):
    head = message[:1000] + "\n--- last log lines ---\n"
    return head + tail(log_path, 60)[-(limit - len(head)):]


def run_job(job):
    """One job, start to report. False when it failed (the server then stops this machine)."""
    job_id = str(job["jobId"])
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", job_id)
    work = os.path.join(JOBS, safe)
    log_path = os.path.join(LOGS, f"job-{safe}.log")
    os.makedirs(work, exist_ok=True)
    image, audio, video = (os.path.join(work, n) for n in ("image", "audio", "out.mp4"))
    started = time.time()
    stop = threading.Event()
    threading.Thread(target=heartbeat, daemon=True,
                     args=(job_id, log_path, started, stop, env_seconds("HEARTBEAT_SECONDS", 45))).start()
    log(f"job {job_id} claimed (video {job.get('videoId')})")
    try:
        curl_get(job["imageUrl"], image, "image")
        curl_get(job["audioUrl"], audio, "audio")
        code = run_generate(["--image", image, "--audio", audio, "--out", video, "--name", safe,
                             "--width", str(job.get("width", 720)), "--height", str(job.get("height", 1280))], log_path)
        if code != 0:
            raise RuntimeError(f"generate.py exited with code {code}")
        upload(video, job["uploadUrl"])
        seconds = video_seconds(video)
    except Exception as e:
        stop.set()
        log(f"job {job_id} failed: {e}")
        post_retry("complete", {"jobId": job_id, "ok": False, "durationMs": int((time.time() - started) * 1000),
                                "error": error_text(str(e), log_path)})
        return False
    stop.set()
    post_retry("complete", {"jobId": job_id, "ok": True, "durationMs": int((time.time() - started) * 1000),
                            "videoDurationSec": seconds})
    shutil.rmtree(work, ignore_errors=True)
    log(f"job {job_id} done: {seconds}s of video in {time.time() - started:.0f}s")
    return True


def free_comfy():
    try:
        urllib.request.urlopen(urllib.request.Request(
            COMFY_FREE, data=b'{"unload_models": true, "free_memory": true}',
            headers={"Content-Type": "application/json"}), timeout=30).close()
    except OSError as e:
        log(f"ComfyUI /free failed: {e}")


def claim():
    vram_free, gpu_name = gpu_info()[:2]
    return post("claim", {"freeRamMb": free_ram_mb(), "freeVramMb": vram_free, "gpuName": gpu_name}).get("job")


def terminate(reason):
    try:
        post_retry("terminate", {"reason": reason})
    except Exception as e:
        log(f"terminate not acknowledged: {e}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    missing = [k for k in ("MASSCONTENT_BASE_URL", "WORKER_SECRET") if not os.environ.get(k)]
    if missing or not identity()[1]:
        log(f"missing environment: {', '.join(missing) or 'RUNPOD_POD_ID or NOVITA_WORKER_NAME'}")
        return 2
    if argv[:1] == ["--terminate"]:
        terminate(argv[1])
        return 0
    idle_exit = env_seconds("IDLE_EXIT_SECONDS", 600)
    poll_empty = env_seconds("POLL_EMPTY_SECONDS", 10)
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(JOBS, exist_ok=True)
    log("worker up: provider=%s pod=%s" % identity())
    idle_since = time.monotonic()
    try:
        while True:
            try:
                job = claim()
            except (OSError, ValueError) as e:  # server unreachable or bad answer: counts as idle time
                log(f"claim failed: {e}")
                job = None
            if job:
                ok = run_job(job)
                free_comfy()  # after every job, done or failed
                if not ok:
                    return 1
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= idle_exit:
                log(f"no job for {idle_exit:.0f}s: asking the server to stop this machine")
                terminate("idle")
                return 0
            else:
                time.sleep(poll_empty)
    except Exception as e:
        log(f"worker error: {e!r}")
        terminate("error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
