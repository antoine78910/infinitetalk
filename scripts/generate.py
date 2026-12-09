#!/usr/bin/env python3
"""One InfiniteTalk Single generation through the local ComfyUI (WanVideoWrapper nodes, 127.0.0.1:8188).

usage: generate.py --image IMG --audio AUDIO --out OUT.mp4 [--width 720] [--height 1280] [--name ID]
Prints "gen PROGRESSION images=<done>/<total>" every 30 s and "gen DONE in Xs -> <path>" at the end.
Exit codes: 0 done, 1 failed, 3 refused because free RAM is under the job's physical floor.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

COMFY_URL = "http://127.0.0.1:8188"
COMFY_DIR = "/workspace/ComfyUI"
COMFY_LOG = "/workspace/logs/comfyui.log"
COMFY_PID = "/workspace/comfyui.pid"
SETUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "setup-prod.sh")

FPS = 25
WINDOW, MOTION = 81, 9      # InfiniteTalk frame_window_size / motion_frame: each window after the first adds 72 frames
COMFY_TIMEOUT = 5400        # stays under the worker's 7200 s kill
PROGRESS_EVERY = 30
MODEL_RAM_MB = 24 * 1024    # weights held in RAM during a job: the same 24 GB the server adds when sizing a machine
RIFE_MARGIN = 1.6
PROMPT = "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp"
# Negative prompt of Kijai's InfiniteTalk example; unused at cfg 1.0 (lightx2v), kept for parity.
NEGATIVE = ("bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
            "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
            "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
            "still picture, messy background, three legs, many people in the background, walking backwards")
VHS_NODE = "18"
WINDOW_DONE = re.compile(rb"Sampling audio indices (\d+-\d+): 100%")  # WanVideoSampler's tqdm bar, one per window


class GenError(Exception):
    def __init__(self, message, rife_retry=False):
        super().__init__(message)
        self.rife_retry = rife_retry  # the failure hit interpolation: replay the same job without RIFE


def frames_for(seconds):
    """Smallest 81 + 72k frame count that covers the audio, so the last window ends with the (padded) audio."""
    needed = math.ceil(round(seconds * FPS, 6))
    stride = WINDOW - MOTION
    return WINDOW + stride * max(0, math.ceil((needed - WINDOW) / stride))


def frame_mb(width, height):
    return width * height * 3 * 4 / 2**20  # one float32 IMAGE frame in ComfyUI


def ram_floor_mb(frames, width, height):
    """Physical floor: every decoded frame plus the weights a job keeps in RAM."""
    return math.ceil(frames * frame_mb(width, height)) + MODEL_RAM_MB


def rife_fits(frames, width, height, free_mb):
    """RIFE x2 holds the job's frames plus twice as many outputs: 3x the frames, with a 1.6 margin."""
    return free_mb >= 3 * frames * frame_mb(width, height) * RIFE_MARGIN


def _read(path):
    with open(path) as f:
        return f.read().strip()


def free_ram_mb():
    """RAM this container can still use: MemAvailable, capped by its cgroup limit minus non-reclaimable usage."""
    try:
        meminfo = dict(line.split(":", 1) for line in _read("/proc/meminfo").splitlines())
        free = int(meminfo["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return 0
    for limit_file, usage_file, stat_file, cache_key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_cache")):
        try:
            limit, usage = int(_read(limit_file)), int(_read(usage_file))
            stat = {k: int(v) for k, v in (line.split() for line in _read(stat_file).splitlines())}
        except (OSError, ValueError):
            continue  # no such cgroup version, or no limit ("max")
        # Page cache (model files) is reclaimable; tmpfs/shm inside it is not.
        used = usage - stat.get(cache_key, 0) + stat.get("shmem", stat.get("total_shmem", 0))
        free = min(free, limit - used)
        break
    return max(0, free // 2**20)


def gpu_info():
    """(free MiB, name, total MiB, compute capability) of GPU 0; zeros when nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total,compute_cap,name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30,
                             check=True).stdout
        free, total, cap, name = (s.strip() for s in out.splitlines()[0].split(",", 3))
        return int(free), name, int(total), cap
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0, "unknown", 0, ""


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def build_graph(image, audio, frames, width, height, attention, blocks_to_swap, rife, prefix):
    """InfiniteTalk Single in ComfyUI API format, after Kijai's wanvideo_2_1_14B_I2V_InfiniteTalk example."""
    g = {
        "1": node("WanVideoBlockSwap", blocks_to_swap=blocks_to_swap, offload_img_emb=False, offload_txt_emb=False,
                  use_non_blocking=True, vace_blocks_to_swap=0, prefetch_blocks=1, block_swap_debug=False),
        "2": node("WanVideoLoraSelect", lora="lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                  strength=1.0, low_mem_load=False, merge_loras=False),
        "3": node("MultiTalkModelLoader", model="InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"),
        "4": node("WanVideoModelLoader", model="Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors",
                  base_precision="fp16_fast", quantization="disabled", load_device="offload_device",
                  attention_mode=attention, block_swap_args=["1", 0], lora=["2", 0], multitalk_model=["3", 0]),
        "5": node("WanVideoVAELoader", model_name="Wan2_1_VAE_bf16.safetensors", precision="bf16"),
        "6": node("WanVideoTextEncodeCached", model_name="umt5-xxl-enc-bf16.safetensors", precision="bf16",
                  positive_prompt=PROMPT, negative_prompt=NEGATIVE, quantization="disabled", use_disk_cache=True,
                  device="gpu"),
        "7": node("LoadImage", image=image),
        "8": node("ImageResizeKJv2", image=["7", 0], width=width, height=height, upscale_method="lanczos",
                  keep_proportion="crop", pad_color="0, 0, 0", crop_position="center", divisible_by=16, device="cpu"),
        "9": node("CLIPVisionLoader", clip_name="clip_vision_h.safetensors"),
        "10": node("WanVideoClipVisionEncode", clip_vision=["9", 0], image_1=["8", 0], strength_1=1.0, strength_2=1.0,
                   crop="center", combine_embeds="average", force_offload=True, tiles=0, ratio=0.5),
        "11": node("WanVideoImageToVideoMultiTalk", vae=["5", 0], start_image=["8", 0], clip_embeds=["10", 0],
                   width=width, height=height, frame_window_size=WINDOW, motion_frame=MOTION, force_offload=False,
                   colormatch="mkl", tiled_vae=False, mode="infinitetalk", output_path=""),
        "12": node("Wav2VecModelLoader", model="wav2vec2-chinese-base_fp16.safetensors", base_precision="fp16",
                   load_device="main_device"),
        "13": node("LoadAudio", audio=audio),
        "14": node("MultiTalkWav2VecEmbeds", wav2vec_model=["12", 0], audio_1=["13", 0], normalize_loudness=True,
                   num_frames=frames, fps=float(FPS), audio_scale=1.0, audio_cfg_scale=1.0, multi_audio_type="para"),
        "15": node("WanVideoSampler", model=["4", 0], image_embeds=["11", 0], text_embeds=["6", 0],
                   multitalk_embeds=["14", 0], steps=4, cfg=1.0, shift=3.0, seed=2, force_offload=True,
                   scheduler="euler", riflex_freq_index=0, denoise_strength=1.0, batched_cfg=False,
                   rope_function="comfy", start_step=0, end_step=-1, add_noise_to_samples=True),
        "16": node("WanVideoPassImagesFromSamples", samples=["15", 0]),
    }
    images = ["16", 0]
    if rife:
        g["17"] = node("RIFE VFI", ckpt_name="rife49.pth", frames=images, clear_cache_after_n_frames=10, multiplier=2,
                       fast_mode=True, ensemble=True, scale_factor=1.0, dtype="float32", torch_compile=False,
                       batch_size=1)
        images = ["17", 0]
    # The original audio, not the embeds node's copy (resampled for wav2vec): VHS pads/cuts it to the video.
    g[VHS_NODE] = node("VHS_VideoCombine", images=images, audio=["13", 0], frame_rate=FPS * 2 if rife else FPS,
                       loop_count=0, filename_prefix=prefix, format="video/h264-mp4", pix_fmt="yuv420p", crf=19,
                       save_metadata=False, trim_to_audio=False, pingpong=False, save_output=False)
    return g


def prepare_inputs(image_path, audio_path, name):
    """Puts the job's inputs in ComfyUI/input; returns (image name, audio name, frames, audio seconds)."""
    from PIL import Image, ImageOps  # from ComfyUI's venv; imported here so the tests run without Pillow
    in_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(in_dir, exist_ok=True)
    image = f"{name}_image.png"
    with Image.open(image_path) as im:
        ImageOps.exif_transpose(im).convert("RGB").save(os.path.join(in_dir, image))
    raw = os.path.join(in_dir, f"{name}_raw.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-vn", "-c:a", "pcm_s16le", raw], check=True)
    seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    raw], capture_output=True, text=True, check=True).stdout)
    frames = frames_for(seconds)
    audio = f"{name}_audio.wav"
    # Silence up to the last window's end (+ half a frame so the node's int(duration * 25) cannot drop one).
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-af", "apad", "-t", f"{(frames + 0.5) / FPS:.4f}",
                    "-c:a", "pcm_s16le", os.path.join(in_dir, audio)], check=True)
    os.remove(raw)
    return image, audio, frames, seconds


def comfy(path, body=None, timeout=30):
    req = urllib.request.Request(COMFY_URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def comfy_alive():
    try:
        os.kill(int(_read(COMFY_PID)), 0)
        return True
    except (OSError, ValueError):
        return False


def ensure_comfy():
    try:
        comfy("/system_stats")
    except OSError:
        print("gen ComfyUI is not answering: (re)starting it", flush=True)
        subprocess.run(["bash", SETUP], check=True)  # idempotent: models are there, it starts ComfyUI and waits


def file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def frames_done(log_path, offset, frames):
    """Frames finished so far, counted from the windows WanVideoSampler completed (in comfyui.log after offset)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(offset)
            windows = len(set(WINDOW_DONE.findall(f.read())))
    except OSError:
        return 0
    return min(frames, WINDOW + (WINDOW - MOTION) * (windows - 1)) if windows else 0


def finished_video(entry):
    status = entry.get("status") or {}
    if status.get("status_str") != "success":
        err = next((m[1] for m in status.get("messages", []) if m[0] == "execution_error"), {})
        node_type = err.get("node_type", "?")
        trace = "".join(err.get("traceback") or [])[-1500:]
        raise GenError(f"{node_type} failed: {err.get('exception_message', 'execution error')}\n{trace}",
                       rife_retry=node_type == "RIFE VFI")
    for item in (entry.get("outputs", {}).get(VHS_NODE) or {}).get("gifs", []):
        if item.get("fullpath"):
            return item["fullpath"]
    raise GenError("ComfyUI finished without writing the video")


def run_once(graph, frames, log_offset):
    """Submits the graph and waits for its MP4 (path inside ComfyUI)."""
    try:
        prompt_id = comfy("/prompt", {"prompt": graph})["prompt_id"]
    except urllib.error.HTTPError as e:
        raise GenError(f"ComfyUI refused the graph: {e.read().decode('utf-8', 'replace')[:3000]}")
    deadline = time.monotonic() + COMFY_TIMEOUT
    next_report = 0.0
    while time.monotonic() < deadline:
        if time.monotonic() >= next_report:
            print(f"gen PROGRESSION images={frames_done(COMFY_LOG, log_offset, frames)}/{frames}", flush=True)
            next_report = time.monotonic() + PROGRESS_EVERY
        try:
            entry = (comfy(f"/history/{prompt_id}") or {}).get(prompt_id)
        except OSError:
            if not comfy_alive():
                # Every window already sampled means it fell during interpolation or encoding.
                sampled = frames_done(COMFY_LOG, log_offset, frames) >= frames
                raise GenError("ComfyUI died (crashed or killed)", rife_retry=sampled)
            entry = None
        if entry:
            return finished_video(entry)
        time.sleep(2)
    try:
        comfy("/interrupt", {})
    except OSError:
        pass
    raise GenError(f"ComfyUI did not finish within {COMFY_TIMEOUT}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description="One InfiniteTalk generation through the local ComfyUI.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--name", default=uuid.uuid4().hex[:12], help="file name prefix inside ComfyUI")
    a = ap.parse_args(argv)
    started = time.monotonic()
    try:
        image, audio, frames, seconds = prepare_inputs(a.image, a.audio, a.name)
        free = free_ram_mb()
        floor = ram_floor_mb(frames, a.width, a.height)
        if free < floor:
            print(f"gen REFUSED: {free} MB of RAM free, under the physical floor of {floor} MB for {frames} frames",
                  flush=True)
            return 3
        rife = rife_fits(frames, a.width, a.height, free)
        _, gpu, total_vram, cap = gpu_info()
        attention = "sageattn" if cap.startswith("12.") else "sdpa"  # SageAttention 2 is built for sm_120 only
        swap = 20 if total_vram < 30000 else 10  # 24 GB cards keep 20 blocks on the CPU
        print(f"gen START audio={seconds:.2f}s frames={frames} gpu={gpu} attention={attention} blockswap={swap} "
              f"rife={'x2' if rife else 'off'} ram_free={free}MB floor={floor}MB", flush=True)
        log_offset = file_size(COMFY_LOG)
        for use_rife in ([True, False] if rife else [False]):
            ensure_comfy()
            graph = build_graph(image, audio, frames, a.width, a.height, attention, swap, use_rife, f"it_{a.name}")
            try:
                video = run_once(graph, frames, log_offset)
                break
            except GenError as e:
                if not (use_rife and e.rife_retry):
                    raise
                print(f"gen interpolation failed ({str(e).splitlines()[0]}): replaying the job without RIFE",
                      flush=True)
        shutil.move(video, a.out)
    except Exception as e:  # the worker reads the exit code and this log
        print(f"gen FAILED: {e}", flush=True)
        return 1
    print(f"gen DONE in {time.monotonic() - started:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
