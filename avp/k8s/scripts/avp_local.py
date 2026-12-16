#!/usr/bin/env python3
"""Run AVP's own evaluation loop on one shard of an annotation file, with every Gemini call
answered by a local Qwen3-VL (serve_qwen3vl.py) instead.

    python avp_local.py --repo /pvc/ActiveVideoPerception --ann /pvc/anno/videomme.json \
        --out /pvc/runs/<run> --shard-id 3 --num-shards 16 --config <run>/config.json

AVP (SalesforceAIResearch/ActiveVideoPerception) is imported unmodified and run through
avp.eval_dataset.evaluate_dataset, i.e. what scripts/run_eval_parallel.sh runs per worker. Only
the transport to the model is replaced, by patching three things at import time:
  1. google.genai.Client -> LocalGenAIClient. models.generate_content(model, contents, config)
     sends the text parts and video parts to the local server and returns an object with .text.
  2. Video upload: AVP sends videos > 20 MB through the Gemini File API and inlines smaller
     ones. Here every video takes the "File API" path, and the "upload" just returns its path.
  3. Region clips: AVP cuts each region out with `ffmpeg -c copy` (which starts at a keyframe,
     not exactly at the region start) and sends the clip. Here create_video_clip writes a small
     JSON pointer {src, start, end} instead, and the frames are decoded from the original video
     at exact times. AVP's observer prompt asks for timestamps in original-video seconds, and
     Qwen3-VL's frame timestamps are now exactly those (see serve_qwen3vl.py).
Planner / observer / reflector prompts, the fps and resolution the planner picks, AVP's
max_frame_<resolution> clamp, tau_conf, answer extraction and scoring are all AVP's own.

Frames for one video part at fps f over [a, b): n = round((b - a) * f), rounded to an even number
(Qwen3-VL encodes frames in pairs), one per each of n equal bins: the bin's centre or, for bins
at least AVP_SNAP_MIN_STEP (2 s) wide, the keyframe nearest the centre if the bin holds one.
Decoding a keyframe needs no other frame: a 512-frame scan of an hour-long 720p video took
5-20 s instead of 45-66 s (2026-12-06, 2 threads). The model is still told each frame's exact
time, and scans of one video at different fps share keyframes, so the frame cache hits more. Without an fps, 1 fps
(Gemini's default). AVP has already lowered f so that n <= max_frame_<resolution>. Gemini's
media resolution sets the frame size: low <= AVP_LOW_PIXELS (default 128K px, ~60 tokens per
frame), medium <= AVP_MEDIUM_PIXELS (512K px, ~240 tokens), close to Gemini 2.5's 66 / 258
tokens per frame. All video parts of one call (AVP sends one per region) become one video whose
frames keep their original indices, so the timestamps jump between regions. If a call would
exceed AVP_VIDEO_TOKEN_BUDGET video tokens, every part is thinned by the same factor.

Resume: each run of this script on a shard writes shard_<id>/part_<k>/ with ann.json (the
samples still to do), indices.json (their positions in --ann) and AVP's results.jsonl, whose
line j belongs to indices[j]. A restarted shard skips samples already in results.jsonl.
--retry-errors reruns only the samples whose latest result is an error.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import json
import math
import os
import sys
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import av
import requests
from PIL import Image  # noqa: F401  (PyAV's to_image needs Pillow)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from merge_results import load_shard_results  # noqa: E402

SERVER = os.environ.get("AVP_SERVER", "http://127.0.0.1:8000")
CLIP_SUFFIX = ".avpclip.json"
PIXELS = {
    "low": int(os.environ.get("AVP_LOW_PIXELS", 128 * 1024)),
    "medium": int(os.environ.get("AVP_MEDIUM_PIXELS", 512 * 1024)),
    "high": int(os.environ.get("AVP_HIGH_PIXELS", 1024 * 1024)),
}
VIDEO_TOKEN_BUDGET = int(os.environ.get("AVP_VIDEO_TOKEN_BUDGET", 36000))
MAX_TOKENS = int(os.environ.get("AVP_MAX_TOKENS", 4096))
# Qwen3-VL-8B-Instruct model card, recommended settings for vision-language tasks.
SAMPLING = {
    "temperature": float(os.environ.get("AVP_TEMPERATURE", 0.7)),
    "top_p": float(os.environ.get("AVP_TOP_P", 0.8)),
    "top_k": int(os.environ.get("AVP_TOP_K", 20)),
    "presence_penalty": float(os.environ.get("AVP_PRESENCE_PENALTY", 1.5)),
    "repetition_penalty": float(os.environ.get("AVP_REPETITION_PENALTY", 1.0)),
}
RETRY_SECONDS = int(os.environ.get("AVP_RETRY_SECONDS", 1800))
REQUEST_TIMEOUT = int(os.environ.get("AVP_REQUEST_TIMEOUT", 1800))
DECODE_THREADS = int(os.environ.get("AVP_DECODE_THREADS", 2))
# Bins at least this many seconds wide take the keyframe nearest their centre, if they hold one.
SNAP_MIN_STEP = float(os.environ.get("AVP_SNAP_MIN_STEP", 2.0))
FRAME_CACHE = os.environ.get("AVP_FRAME_CACHE", "")
JPEG_QUALITY = 90
TIMESTAMP_TOKENS_PER_FRAME = (
    6  # "<12.5 seconds>" + vision start/end, per pair of frames ~ 12
)


def _log_usage(rec: dict) -> None:
    path = os.environ.get("AVP_USAGE_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------- frames
class FrameSampler:
    """Decode frames at given times with PyAV; optional shared on-disk JPEG cache."""

    def __init__(self, cache_dir: str = ""):
        self.cache_dir = cache_dir
        self._info: dict[str, SimpleNamespace] = {}
        self._kf: dict[str, list[int]] = {}
        self._lock = threading.Lock()

    def info(self, src: str) -> SimpleNamespace:
        with self._lock:
            if src in self._info:
                return self._info[src]
        with av.open(src) as c:
            s = c.streams.video[0]
            fps = float(s.average_rate or s.guessed_rate or 25.0)
            if s.duration:
                dur = float(s.duration * s.time_base)
            elif c.duration:
                dur = c.duration / 1e6
            else:
                dur = (s.frames or 0) / fps
            nframes = int(s.frames) if s.frames else int(dur * fps)
            inf = SimpleNamespace(
                fps=fps,
                duration=dur,
                nframes=max(nframes, 1),
                width=s.codec_context.width,
                height=s.codec_context.height,
            )
        with self._lock:
            self._info[src] = inf
        return inf

    @staticmethod
    def frame_size(w: int, h: int, max_pixels: int) -> tuple[int, int]:
        """Largest (w, h) with sides multiples of 32, <= max_pixels, never upscaled."""
        scale = min(1.0, math.sqrt(max_pixels / (w * h)))
        return max(32, int(w * scale // 32) * 32), max(32, int(h * scale // 32) * 32)

    def _video_dir(self, src: str) -> str:
        return os.path.join(
            self.cache_dir, hashlib.sha1(os.path.abspath(src).encode()).hexdigest()[:16]
        )

    def _cache_path(self, src: str, size: tuple[int, int], idx: int) -> str:
        return os.path.join(self._video_dir(src), f"{size[0]}x{size[1]}", f"{idx}.jpg")

    def keyframes(self, src: str) -> list[int]:
        """Sorted frame indices of the video's keyframes (demuxed once, no decoding; cached)."""
        with self._lock:
            if src in self._kf:
                return self._kf[src]
        path = os.path.join(self._video_dir(src), "keyframes.json")
        kf = None
        if self.cache_dir and os.path.exists(path):
            with open(path) as f:
                kf = json.load(f)
        if kf is None:
            fps = self.info(src).fps
            with av.open(src) as c:
                s = c.streams.video[0]
                tb, t0 = s.time_base, s.start_time or 0
                kf = sorted(
                    {
                        round((p.pts - t0) * tb * fps)
                        for p in c.demux(s)
                        if p.is_keyframe and p.pts is not None
                    }
                )
            if self.cache_dir:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    json.dump(kf, f)
                os.replace(tmp, path)
        with self._lock:
            self._kf[src] = kf
        return kf

    def _decode(
        self, src: str, indices: list[int], size: tuple[int, int], fps: float
    ) -> dict[int, bytes]:
        """JPEG bytes for each frame index (sorted, unique).

        Seeks whenever a keyframe lies between the last decoded frame and the next target, so a
        target that is itself a keyframe costs one decoded frame, and otherwise decodes forward.
        """
        out: dict[int, bytes] = {}
        kf = self.keyframes(src)
        with av.open(src) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            s.codec_context.thread_count = DECODE_THREADS
            tb = s.time_base
            t0 = s.start_time or 0
            it, cur, last = None, -(10**9), None
            i = 0
            while i < len(indices):
                tgt = indices[i]
                k = bisect.bisect_right(kf, tgt) - 1
                if it is None or (k >= 0 and kf[k] > cur + 1):
                    # half a frame past the target, so rounding never lands on the keyframe before
                    c.seek(
                        int((tgt + 0.5) / fps / tb) + t0,
                        stream=s,
                        backward=True,
                        any_frame=False,
                    )
                    it = c.decode(s)
                got = False
                for frame in it:
                    cur = (
                        round((frame.pts - t0) * tb * fps)
                        if frame.pts is not None
                        else cur + 1
                    )
                    last = frame
                    if cur >= tgt:
                        got = True
                        break
                if not got and last is None:
                    raise RuntimeError(f"could not decode any frame of {src}")
                buf = _jpeg(last, size)
                # This frame stands for every requested index up to it (fps > native, or EOF).
                while i < len(indices) and (indices[i] <= cur or not got):
                    out[indices[i]] = buf
                    i += 1
        return out

    def sample(
        self, src: str, indices: list[int], size: tuple[int, int]
    ) -> list[bytes]:
        inf = self.info(src)
        want = sorted(set(indices))
        have: dict[int, bytes] = {}
        if self.cache_dir:
            for idx in want:
                p = self._cache_path(src, size, idx)
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        have[idx] = f.read()
        missing = [i for i in want if i not in have]
        if missing:
            new = self._decode(src, missing, size, inf.fps)
            have.update(new)
            if self.cache_dir:
                for idx, b in new.items():
                    p = self._cache_path(src, size, idx)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    tmp = f"{p}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        f.write(b)
                    os.replace(tmp, p)
        return [have[i] for i in indices]


def _jpeg(frame, size: tuple[int, int]) -> bytes:
    import io

    buf = io.BytesIO()
    frame.to_image(width=size[0], height=size[1]).save(
        buf, format="JPEG", quality=JPEG_QUALITY
    )
    return buf.getvalue()


SAMPLER = FrameSampler(FRAME_CACHE)


# --------------------------------------------------------------------------- genai stand-in
def _secs(offset) -> float | None:
    if offset is None:
        return None
    if hasattr(offset, "total_seconds"):
        return offset.total_seconds()
    return float(str(offset).rstrip("s"))


def _even(n: int) -> int:
    return max(2, n + (n % 2))


def _resolution(config) -> str:
    mr = getattr(config, "media_resolution", None) if config is not None else None
    s = str(getattr(mr, "value", mr) or "").upper()
    return "low" if "LOW" in s else "high" if "HIGH" in s else "medium"


def _video_part(file_uri: str, vm) -> dict:
    path = file_uri[len("local:") :] if file_uri.startswith("local:") else file_uri
    if path.endswith(CLIP_SUFFIX):
        with open(path) as f:
            clip = json.load(f)
        src, base, limit = clip["src"], float(clip["start"]), float(clip["end"])
    else:
        src, base, limit = path, 0.0, None
    inf = SAMPLER.info(src)
    limit = min(limit, inf.duration) if limit is not None else inf.duration
    so = _secs(getattr(vm, "start_offset", None)) if vm else None
    eo = _secs(getattr(vm, "end_offset", None)) if vm else None
    start = min(max(0.0, base + (so or 0.0)), limit)
    end = min(limit, base + eo) if eo is not None else limit
    if end - start < 0.5:  # degenerate region: look at one second around it
        start, end = max(0.0, start - 0.5), min(inf.duration, start + 0.5)
    fps = float(vm.fps) if vm is not None and getattr(vm, "fps", None) else 1.0
    return {"src": src, "start": start, "end": end, "fps": fps}


def build_video(parts: list[dict], resolution: str) -> dict:
    src = parts[0]["src"]
    if any(p["src"] != src for p in parts):  # AVP's regions always come from one video
        raise RuntimeError(
            f"one call with several source videos: {sorted({p['src'] for p in parts})}"
        )
    inf = SAMPLER.info(src)
    size = FrameSampler.frame_size(inf.width, inf.height, PIXELS[resolution])
    per_frame = (size[0] // 32) * (size[1] // 32) / 2 + TIMESTAMP_TOKENS_PER_FRAME
    counts = [_even(round((p["end"] - p["start"]) * p["fps"])) for p in parts]
    if sum(counts) * per_frame > VIDEO_TOKEN_BUDGET:
        scale = VIDEO_TOKEN_BUDGET / (sum(counts) * per_frame)
        counts = [_even(int(n * scale) - (int(n * scale) % 2)) for n in counts]
    indices = []
    for p, n in zip(parts, counts):
        step = (p["end"] - p["start"]) / n
        kf = SAMPLER.keyframes(src) if SNAP_MIN_STEP and step >= SNAP_MIN_STEP else []
        for k in range(n):
            lo, hi = (
                (p["start"] + k * step) * inf.fps,
                (p["start"] + (k + 1) * step) * inf.fps,
            )
            mid = int((lo + hi) / 2)
            # the bin's keyframe nearest its centre, if it has one (decoding it needs no other frame)
            j = bisect.bisect_left(kf, mid)
            near = [f for f in kf[max(0, j - 1) : j + 1] if lo <= f < hi]
            idx = min(near, key=lambda f: abs(f - mid)) if near else mid
            indices.append(min(inf.nframes - 1, idx))
    jpegs = SAMPLER.sample(src, indices, size)
    return {
        "frames": [base64.b64encode(b).decode() for b in jpegs],
        "frames_indices": indices,
        "fps": inf.fps,
        "total_num_frames": inf.nframes,
        "duration": inf.duration,
        "_size": size,
    }


def _post(body: dict) -> dict:
    deadline, delay = time.time() + RETRY_SECONDS, 5
    while True:
        try:
            r = requests.post(SERVER + "/generate", json=body, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                return r.json()
            if 400 <= r.status_code < 500:  # same input fails again: not retryable
                raise RuntimeError(
                    f"400 INVALID_ARGUMENT (local Qwen3-VL server): {r.text[:500]}"
                )
            err = f"{r.status_code}: {r.text[:300]}"
        except requests.RequestException as e:
            err = repr(e)
        if time.time() > deadline:
            raise RuntimeError(f"503 UNAVAILABLE (local Qwen3-VL server): {err}")
        time.sleep(delay)
        delay = min(2 * delay, 60)


class LocalGenAIClient:
    """Stand-in for google.genai.Client with the calls AVP makes."""

    def __init__(self, *args, **kwargs):
        self.models = SimpleNamespace(generate_content=self.generate_content)
        self.files = SimpleNamespace(
            upload=_fake_upload,
            get=lambda name: _fake_file(name),
            delete=lambda name: None,
        )

    def generate_content(self, model, contents, config=None):
        from google.genai import types

        if not isinstance(contents, list):
            contents = [contents]
        texts, parts = [], []
        for c in contents:
            for p in (c.parts or []) if isinstance(c, types.Content) else [c]:
                if isinstance(p, str):
                    texts.append(p)
                elif isinstance(p, types.Part) and p.text is not None:
                    texts.append(p.text)
                elif isinstance(p, types.Part) and p.file_data is not None:
                    parts.append(_video_part(p.file_data.file_uri, p.video_metadata))
                else:
                    raise RuntimeError(
                        f"unsupported content for the local backend: {type(p)}"
                    )
        prompt = "\n\n".join(texts)
        res = _resolution(config)
        body = {"prompt": prompt, "max_tokens": MAX_TOKENS, **SAMPLING}
        t0 = time.time()
        if parts:
            body["video"] = build_video(parts, res)
            size = body["video"].pop("_size")
        decode_s = time.time() - t0
        seed_src = (
            prompt
            + json.dumps(body.get("video", {}).get("frames_indices", []))
            + os.environ.get("AVP_SEED_SALT", "")
        )
        body["seed"] = zlib.crc32(seed_src.encode()) & 0x7FFFFFFF
        out = _post(body)
        _log_usage(
            {
                "t": time.time(),
                "model": model,
                "video": bool(parts),
                "parts": [
                    {
                        k: (round(v, 2) if isinstance(v, float) else v)
                        for k, v in p.items()
                        if k != "src"
                    }
                    for p in parts
                ],
                "resolution": res if parts else None,
                "frame_size": list(size) if parts else None,
                "frames": out.get("frames"),
                "prompt_tokens": out.get("prompt_tokens"),
                "completion_tokens": out.get("completion_tokens"),
                "finish_reason": out.get("finish_reason"),
                "decode_s": round(decode_s, 2),
                "total_s": round(time.time() - t0, 2),
            }
        )
        return SimpleNamespace(text=out["text"], usage_metadata=out)


def _fake_file(path: str):
    return SimpleNamespace(
        name=path,
        uri="local:" + os.path.abspath(path),
        state=SimpleNamespace(name="ACTIVE"),
    )


def _fake_upload(file, config=None):
    return _fake_file(str(file))


def _virtual_clip(
    video_path, start_time, end_time, clip_name=None, temp_dir=None, debug=True
):
    temp_dir = temp_dir or os.path.join(os.path.dirname(video_path), "temp_clips")
    os.makedirs(temp_dir, exist_ok=True)
    name = clip_name or f"clip_{start_time:.1f}_{end_time:.1f}"
    path = os.path.join(temp_dir, name + CLIP_SUFFIX)
    with open(path, "w") as f:
        json.dump(
            {
                "src": os.path.abspath(video_path),
                "start": float(start_time),
                "end": float(end_time),
            },
            f,
        )
    return path


def patch_avp(repo: str) -> None:
    sys.path.insert(0, repo)
    import avp.main as M
    from google import genai

    genai.Client = LocalGenAIClient
    M.genai.Client = LocalGenAIClient
    M.INLINE_VIDEO_SIZE_LIMIT_BYTES = -1
    M.GeminiClient._get_or_upload_file = lambda self, video_path, mime_type: _fake_file(
        video_path
    )
    M.create_video_clip = _virtual_clip


# --------------------------------------------------------------------------- shard runner
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True, help="ActiveVideoPerception checkout")
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True, help="run directory (shared by all shards)")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument(
        "--limit", type=int, default=0, help="only the first N samples of --ann"
    )
    ap.add_argument(
        "--timeout", type=int, default=1800, help="per-sample timeout (s), 0 = none"
    )
    ap.add_argument("--retry-errors", action="store_true")
    a = ap.parse_args()

    patch_avp(a.repo)
    from avp.eval_dataset import evaluate_dataset

    ann = json.load(open(a.ann))
    if a.limit:
        ann = ann[: a.limit]
    mine = [i for i in range(len(ann)) if i % a.num_shards == a.shard_id]
    sdir = Path(a.out) / f"shard_{a.shard_id:03d}"
    latest = load_shard_results(sdir)
    if a.retry_errors:
        todo = [i for i in mine if i in latest and "error" in latest[i]]
    else:
        todo = [i for i in mine if i not in latest]
    print(
        f"shard {a.shard_id}/{a.num_shards}: {len(mine)} samples, {len(latest)} done, {len(todo)} to run",
        flush=True,
    )
    if not todo:
        return
    k = len(list(sdir.glob("part_*")))
    part = sdir / f"part_{k:02d}"
    part.mkdir(parents=True)
    json.dump([ann[i] for i in todo], open(part / "ann.json", "w"))
    json.dump(todo, open(part / "indices.json", "w"))
    os.environ["AVP_USAGE_LOG"] = str(part / "usage.jsonl")
    os.environ.setdefault("AVP_SEED_SALT", f"part{k}")
    evaluate_dataset(
        str(part / "ann.json"),
        str(part),
        a.config,
        None,
        a.max_turns,
        timeout_per_sample=a.timeout or None,
        confidence_threshold=a.tau,
    )


if __name__ == "__main__":
    main()
