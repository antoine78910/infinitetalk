"""Local checks: window math, memory rules, progress parsing, upload retry policy, graph wiring,
the worker loop against a fake MassContent server (real curl), shell syntax and the workflow YAML.

Run from the repo root: python -m unittest discover -s tests -v
"""
import http.server
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import generate  # noqa: E402
import worker  # noqa: E402


class WindowMath(unittest.TestCase):
    def test_known_durations(self):
        for seconds, frames in [(0.0, 81), (0.5, 81), (3.24, 81), (3.25, 153), (6.12, 153), (6.13, 225),
                                (10.0, 297), (60.0, 1521)]:
            with self.subTest(seconds=seconds):
                self.assertEqual(generate.frames_for(seconds), frames)

    def test_aligned_covering_and_minimal(self):
        for ms in range(0, 120000, 37):
            frames = generate.frames_for(ms / 1000)
            needed = math.ceil(round(ms / 1000 * 25, 6))
            self.assertEqual((frames - 81) % 72, 0, ms)
            self.assertGreaterEqual(frames, needed, ms)
            self.assertTrue(frames == 81 or frames - 72 < needed, ms)


class MemoryRules(unittest.TestCase):
    def test_physical_floor(self):
        frame = 720 * 1280 * 3 * 4 / 2**20
        self.assertEqual(generate.ram_floor_mb(1521, 720, 1280), math.ceil(1521 * frame) + 24 * 1024)

    def test_rife_needs_three_times_the_frames_with_margin(self):
        need = 3 * 297 * (720 * 1280 * 3 * 4 / 2**20) * 1.6
        self.assertTrue(generate.rife_fits(297, 720, 1280, math.ceil(need)))
        self.assertFalse(generate.rife_fits(297, 720, 1280, math.floor(need) - 1))


class Progress(unittest.TestCase):
    def test_frames_done_counts_finished_windows_after_offset(self):
        old = b"Sampling audio indices 0-81: 100%|##########| 4/4 [00:40<00:00]\n"  # previous job
        new = (b"\rSampling audio indices 0-81:  25%|##        | 1/4\rSampling audio indices 0-81: 100%|######| 4/4\n"
               b"\rSampling audio indices 72-153:  50%|#####     | 2/4")
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(old + new)
        try:
            self.assertEqual(generate.frames_done(f.name, len(old), 225), 81)
            with open(f.name, "ab") as g:
                g.write(b"\rSampling audio indices 72-153: 100%|##########| 4/4\n")
            self.assertEqual(generate.frames_done(f.name, len(old), 225), 153)
            self.assertEqual(generate.frames_done(f.name, len(old), 100), 100)  # capped at the total
            self.assertEqual(generate.frames_done(f.name + ".missing", 0, 225), 0)
        finally:
            os.remove(f.name)


class UploadPolicy(unittest.TestCase):
    def run_upload(self, statuses, duration=1.0):
        clock, calls, sleeps = [0.0], [], []

        def put(path, url, max_time):
            calls.append(max_time)
            clock[0] += min(duration, max_time)
            return statuses[len(calls) - 1]

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        try:
            worker.upload("out.mp4", "https://s3.invalid/put", put=put, sleep=sleep, clock=lambda: clock[0])
            error = None
        except RuntimeError as e:
            error = str(e)
        return calls, sleeps, clock[0], error

    def test_network_errors_and_5xx_are_retried(self):
        calls, sleeps, _, error = self.run_upload([None, 503, 200])
        self.assertIsNone(error)
        self.assertEqual((len(calls), sleeps), (3, [15, 45]))

    def test_408_and_429_are_retried(self):
        calls, _, _, error = self.run_upload([408, 429, 200])
        self.assertIsNone(error)
        self.assertEqual(len(calls), 3)

    def test_clean_refusal_is_never_retried(self):
        for status in (400, 403, 404):
            calls, sleeps, _, error = self.run_upload([status])
            self.assertEqual((len(calls), sleeps), (1, []))
            self.assertIn(str(status), error)

    def test_four_tries_at_most(self):
        calls, _, elapsed, error = self.run_upload([500] * 10)
        self.assertEqual(len(calls), 4)
        self.assertIn("4 tries", error)
        self.assertLessEqual(elapsed, 960)

    def test_slow_tries_stay_within_960s(self):
        for duration in (300, 10**6):
            calls, _, elapsed, error = self.run_upload([None] * 10, duration=duration)
            self.assertIsNotNone(error)
            self.assertLessEqual(elapsed, 960)
            self.assertTrue(all(0 < t <= 960 for t in calls))


class Graph(unittest.TestCase):
    # Required inputs as declared by each node's INPUT_TYPES at the pinned commits.
    REQUIRED = {
        "WanVideoBlockSwap": {"blocks_to_swap", "offload_img_emb", "offload_txt_emb"},
        "WanVideoLoraSelect": {"lora", "strength"},
        "MultiTalkModelLoader": {"model"},
        "WanVideoModelLoader": {"model", "base_precision", "quantization", "load_device"},
        "WanVideoVAELoader": {"model_name"},
        "WanVideoTextEncodeCached": {"model_name", "precision", "positive_prompt", "negative_prompt",
                                     "quantization", "use_disk_cache", "device"},
        "LoadImage": {"image"},
        "ImageResizeKJv2": {"image", "width", "height", "upscale_method", "keep_proportion", "pad_color",
                            "crop_position", "divisible_by"},
        "CLIPVisionLoader": {"clip_name"},
        "WanVideoClipVisionEncode": {"clip_vision", "image_1", "strength_1", "strength_2", "crop",
                                     "combine_embeds", "force_offload"},
        "WanVideoImageToVideoMultiTalk": {"vae", "width", "height", "frame_window_size", "motion_frame",
                                          "force_offload", "colormatch"},
        "Wav2VecModelLoader": {"model", "base_precision", "load_device"},
        "LoadAudio": {"audio"},
        "MultiTalkWav2VecEmbeds": {"wav2vec_model", "audio_1", "normalize_loudness", "num_frames", "fps",
                                   "audio_scale", "audio_cfg_scale", "multi_audio_type"},
        "WanVideoSampler": {"model", "image_embeds", "steps", "cfg", "shift", "seed", "force_offload", "scheduler",
                            "riflex_freq_index"},
        "WanVideoPassImagesFromSamples": {"samples"},
        "RIFE VFI": {"ckpt_name", "frames", "clear_cache_after_n_frames", "multiplier", "fast_mode", "ensemble",
                     "scale_factor", "dtype", "torch_compile", "batch_size"},
        "VHS_VideoCombine": {"images", "frame_rate", "loop_count", "filename_prefix", "format", "pingpong",
                             "save_output"},
    }

    def test_wiring_and_fixed_settings(self):
        for rife in (False, True):
            g = generate.build_graph("x_image.png", "x_audio.wav", 297, 720, 1280, "sageattn", 10, rife, "it_x")
            by_type = {n["class_type"]: n["inputs"] for n in g.values()}
            for nid, n in g.items():
                self.assertLessEqual(self.REQUIRED[n["class_type"]], n["inputs"].keys(), n["class_type"])
                for value in n["inputs"].values():
                    if isinstance(value, list):
                        self.assertIn(value[0], g, f"{nid} links to a missing node")
            s = by_type["WanVideoSampler"]
            self.assertEqual((s["steps"], s["scheduler"], s["shift"], s["cfg"]), (4, "euler", 3.0, 1.0))
            self.assertEqual(by_type["MultiTalkWav2VecEmbeds"]["audio_scale"], 1.0)
            self.assertEqual(by_type["MultiTalkWav2VecEmbeds"]["num_frames"], 297)
            self.assertEqual(by_type["WanVideoImageToVideoMultiTalk"]["colormatch"], "mkl")
            self.assertEqual(by_type["WanVideoImageToVideoMultiTalk"]["mode"], "infinitetalk")
            self.assertEqual(by_type["WanVideoModelLoader"]["attention_mode"], "sageattn")
            self.assertNotIn("compile_args", by_type["WanVideoModelLoader"])
            self.assertEqual(by_type["WanVideoTextEncodeCached"]["positive_prompt"], generate.PROMPT)
            vhs = g[generate.VHS_NODE]["inputs"]
            self.assertEqual(vhs["frame_rate"], 50 if rife else 25)
            self.assertEqual(g[vhs["images"][0]]["class_type"], "RIFE VFI" if rife else "WanVideoPassImagesFromSamples")
            self.assertEqual("RIFE VFI" in by_type, rife)
            if rife:
                self.assertFalse(by_type["RIFE VFI"]["torch_compile"])


def fake_server(state):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data=b"", content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            route = self.path.rsplit("/", 1)[-1]
            state["calls"].append((self.path, route, body, self.headers.get("x-pipeline-secret")))
            answer = {"job": state["jobs"].pop(0) if state["jobs"] else None} if route == "claim" else {"ok": True}
            self.reply(200, json.dumps(answer).encode())

        def do_GET(self):
            data = state["files"].get(self.path.split("?")[0])
            self.reply(200, data, "application/octet-stream") if data else self.reply(404)

        def do_PUT(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            state["puts"].append((self.path, self.headers.get("Content-Type"), data))
            self.reply(state["put_status"].pop(0) if state["put_status"] else 200)

    return http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)


class WorkerLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.state = {"calls": [], "jobs": [], "puts": [], "put_status": [],
                      "files": {"/files/face.jpg": b"jpeg-bytes", "/files/voice.mp3": b"mp3-bytes"}}
        self.httpd = fake_server(self.state)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"
        env = {"MASSCONTENT_BASE_URL": self.base + "/", "WORKER_SECRET": "test-secret", "RUNPOD_POD_ID": "pod-123",
               "IDLE_EXIT_SECONDS": "0.5", "POLL_EMPTY_SECONDS": "0.05", "HEARTBEAT_SECONDS": "0.05"}
        self.gen_calls, self.frees = [], []
        for p in (mock.patch.dict(os.environ, env),
                  mock.patch.object(worker, "LOGS", os.path.join(self.tmp, "logs")),
                  mock.patch.object(worker, "JOBS", os.path.join(self.tmp, "jobs")),
                  mock.patch.object(worker, "UPLOAD_PAUSES", (0.01, 0.01, 0.01)),
                  mock.patch.object(worker, "video_seconds", lambda path: 11.88),
                  mock.patch.object(worker, "free_comfy", lambda: self.frees.append(time.time()))):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def job(self):
        return {"jobId": "job/1", "videoId": "vid-1", "width": 720, "height": 1280,
                "imageUrl": self.base + "/files/face.jpg?X-Amz-Signature=a",
                "audioUrl": self.base + "/files/voice.mp3?X-Amz-Signature=b",
                "uploadUrl": self.base + "/upload/avatar.mp4?X-Amz-Signature=c"}

    def fake_generate(self, code):
        def run(args, log_path):
            opts = dict(zip(args[::2], args[1::2]))
            self.gen_calls.append(opts)
            with open(opts["--image"], "rb") as f:
                self.assertEqual(f.read(), b"jpeg-bytes")
            with open(opts["--audio"], "rb") as f:
                self.assertEqual(f.read(), b"mp3-bytes")
            with open(log_path, "a") as f:
                f.write("gen START frames=297\ngen PROGRESSION images=81/297\n")
            time.sleep(0.3)  # a few heartbeats go out meanwhile
            with open(log_path, "a") as f:
                if code == 0:
                    with open(opts["--out"], "wb") as v:
                        v.write(b"mp4-bytes")
                    f.write(f"gen DONE in 1s -> {opts['--out']}\n")
                else:
                    f.write("x" * 9000 + "\ngen FAILED: WanVideoSampler failed: CUDA out of memory\n")
            return code
        return mock.patch.object(worker, "run_generate", run)

    def routes(self):
        return [c[1] for c in self.state["calls"]]

    def bodies(self, route):
        return [c[2] for c in self.state["calls"] if c[1] == route]

    def assert_contract(self):
        for path, route, body, secret in self.state["calls"]:
            self.assertEqual(path, "/api/workers/runpod/" + route)
            self.assertEqual(secret, "test-secret")
            self.assertEqual((body["provider"], body["podId"]), ("runpod", "pod-123"))
        for body in self.bodies("claim"):
            self.assertIsInstance(body["freeRamMb"], int)
            self.assertIsInstance(body["freeVramMb"], int)
            self.assertIsInstance(body["gpuName"], str)

    def test_idle_machine_terminates(self):
        started = time.monotonic()
        self.assertEqual(worker.main([]), 0)
        self.assertGreaterEqual(time.monotonic() - started, 0.5)
        routes = self.routes()
        self.assertGreater(routes.count("claim"), 3)
        self.assertEqual(routes[-1], "terminate")
        self.assertEqual(self.bodies("terminate"), [{"provider": "runpod", "podId": "pod-123", "reason": "idle"}])
        self.assert_contract()

    def test_job_done_then_idle(self):
        self.state["jobs"].append(self.job())
        with self.fake_generate(0):
            self.assertEqual(worker.main([]), 0)
        self.assert_contract()
        self.assertEqual(self.state["puts"], [("/upload/avatar.mp4?X-Amz-Signature=c", "video/mp4", b"mp4-bytes")])
        (done,) = self.bodies("complete")
        self.assertEqual((done["jobId"], done["ok"], done["videoDurationSec"]), ("job/1", True, 11.88))
        self.assertIsInstance(done["durationMs"], int)
        progress = self.bodies("progress")
        self.assertTrue(progress, "no heartbeat during the job")
        self.assertEqual((progress[-1]["framesDone"], progress[-1]["framesTotal"]), (81, 297))
        self.assertIsInstance(progress[-1]["framesPerMin"], float)
        self.assertIn("gen PROGRESSION", progress[-1]["log"])
        self.assertEqual(len(self.frees), 1)
        self.assertEqual(self.gen_calls[0]["--name"], "job_1")  # job id made safe for file names
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "jobs", "job_1")))
        routes = self.routes()
        self.assertLess(routes.index("complete"), len(routes) - 1)
        self.assertEqual(routes[-1], "terminate")

    def test_upload_retried_after_503(self):
        self.state["jobs"].append(self.job())
        self.state["put_status"] = [503]
        with self.fake_generate(0):
            self.assertEqual(worker.main([]), 0)
        self.assertEqual(len(self.state["puts"]), 2)
        self.assertTrue(self.bodies("complete")[0]["ok"])

    def test_upload_refused_is_a_failed_job(self):
        self.state["jobs"].append(self.job())
        self.state["put_status"] = [403]
        with self.fake_generate(0):
            self.assertEqual(worker.main([]), 1)
        self.assertEqual(len(self.state["puts"]), 1)
        (failed,) = self.bodies("complete")
        self.assertFalse(failed["ok"])
        self.assertIn("HTTP 403", failed["error"])
        self.assertNotIn("terminate", self.routes())  # the server stops a machine that failed a job

    def test_generation_failure_reports_log_and_exits(self):
        self.state["jobs"].append(self.job())
        with self.fake_generate(1):
            self.assertEqual(worker.main([]), 1)
        (failed,) = self.bodies("complete")
        self.assertFalse(failed["ok"])
        self.assertIn("exited with code 1", failed["error"])
        self.assertIn("CUDA out of memory", failed["error"])
        self.assertLessEqual(len(failed["error"]), 4000)
        self.assertNotIn("X-Amz-Signature", failed["error"])
        self.assertEqual(self.state["puts"], [])
        self.assertEqual(len(self.frees), 1)
        self.assertNotIn("terminate", self.routes())

    def test_terminate_command_and_novita_identity(self):
        self.assertEqual(worker.main(["--terminate", "comfyui-failed"]), 0)
        self.assertEqual(self.bodies("terminate")[-1]["reason"], "comfyui-failed")
        with mock.patch.dict(os.environ, {"RUNPOD_POD_ID": "", "NOVITA_WORKER_NAME": "it-worker-1-0"}):
            self.assertEqual(worker.identity(), ("novita", "it-worker-1-0"))


class StaticChecks(unittest.TestCase):
    def test_shell_syntax(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not found")
        for name in ("setup-prod.sh", "boot.sh"):
            r = subprocess.run([bash, "-n", os.path.join(ROOT, "scripts", name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_workflow_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        with open(os.path.join(ROOT, ".github", "workflows", "build-image.yml")) as f:
            wf = yaml.safe_load(f)
        on = wf[True]  # YAML 1.1 reads the bare key `on` as a boolean
        self.assertEqual(sorted(on["push"]["paths"]), ["Dockerfile", "scripts/setup-prod.sh"])
        self.assertIn("workflow_dispatch", on)
        self.assertEqual(wf["permissions"]["packages"], "write")
        job = wf["jobs"]["build"]
        self.assertEqual(job["env"]["IMAGE"], "ghcr.io/antoine78910/infinitetalk-comfy:latest")
        steps = " ".join(s.get("run", "") for s in job["steps"])
        self.assertIn("10000000000", steps)
        self.assertIn("--password-stdin", steps)


if __name__ == "__main__":
    unittest.main()
