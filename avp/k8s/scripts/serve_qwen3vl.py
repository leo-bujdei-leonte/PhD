#!/usr/bin/env python3
"""Small HTTP server around vLLM's async engine that answers AVP's model calls with Qwen3-VL.

    python3 serve_qwen3vl.py --model Qwen/Qwen3-VL-8B-Instruct --port 8000

Why not vLLM's OpenAI-compatible server: its chat API takes a video file or URL and samples
frames itself, so a client cannot say which frames to use or what time they are at. AVP needs
both: it looks at chosen regions at chosen fps. Qwen3-VL writes a "<t seconds>" text timestamp
before every pair of frames, and vLLM computes t as frames_indices / fps from the metadata that
comes with the frames (vllm/model_executor/models/qwen3_vl.py, v0.11.0). The client
(avp_local.py) samples the frames and sends their indices in the ORIGINAL video, so the model
sees original-video times even for a region in the middle of an hour-long video.

POST /generate
  {"prompt": str,
   "video": null | {"frames": [base64 JPEG, ...],  (all the same size, sides multiples of 32)
                    "frames_indices": [int, ...], "fps": float,      (the source video's fps)
                    "total_num_frames": int, "duration": float},
   "max_tokens": int, "temperature": float, "top_p": float, "top_k": int,
   "presence_penalty": float, "repetition_penalty": float, "seed": int}
  -> {"text", "prompt_tokens", "completion_tokens", "finish_reason", "frames"}
  400 if vLLM rejects the input (e.g. longer than --max-model-len); 500 on other errors.
  or, instead of prompt/video, an ordered "content": [{"type": "text", "text": str} |
  {"type": "image", "b64": base64 JPEG}, ...] (frames as separate images, sides multiples of 32,
  as EgoMemReason's reference scripts send them; needs --max-images).
GET /health -> 200 once the engine has loaded.

GPU memory: vLLM sizes its KV cache from a profiling run with one dummy video, but the vision
encoder's peak on a real 512-frame video (~123K patches) was larger: on an A100-40GB at
gpu_memory_utilization 0.90 it ran out of memory (2026-12-06). So the default utilisation leaves
a fixed --gpu-headroom-gib free for the encoder, whatever the GPU's size. If the engine dies
anyway, the server exits (code 3) instead of answering every later request with an error, so
run_avp.sh stops the pod and the Job's retry resumes the run.

Host memory: vLLM 0.11's engine process keeps every finished request alive through a reference
cycle that prefix caching creates (its block hasher is a functools.partial holding the request),
and with it the request's multimodal inputs, tens to hundreds of MB each; Python's full collection,
which would free them, rarely runs (vllm-project/vllm#28726, fixed upstream in v0.16 by #34183).
Here the engine process grew to 85 GB in 40 minutes of 512-frame requests and was OOM-killed
(2026-12-07). So the engine process also runs gc.collect() every GC_PERIOD seconds (default 30)
and logs its RSS; prefix caching stays on (repeated videos and frame sets reuse it).

Multimodal processor cache: off by default (MM_PROCESSOR_CACHE_GB=0). In vLLM 0.11 the API
process and the engine process each keep an LRU cache of processed images and must evict in
the same order; with 256-image requests from 4 concurrent clients they drifted apart, the
engine's input thread died on "AssertionError: Expected a cached item for mm_hash", and every
later request hung while the process stayed up (2026-12-07). Prefix caching does not need this
cache (the processor still hashes every image), only the image preprocessing is redone.
Stall watchdog: if requests are in flight and none has finished for STALL_TIMEOUT s (default
900), the server exits (code 4) so the pod fails and the Job's retry resumes the run.

The user turn is [video, prompt] (Qwen's video-then-question order), rendered with the model's
own chat template; the processor's resizing is off (do_resize=False) because the client already
picked each frame's size.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import io
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoProcessor
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.exceptions import EngineDeadError

log = logging.getLogger("serve_qwen3vl")
GC_PERIOD = float(os.environ.get("GC_PERIOD", 30))
STALL_TIMEOUT = float(os.environ.get("STALL_TIMEOUT", 900))


def start_gc_ticker(name: str) -> None:
    """gc.collect() every GC_PERIOD s in this process; RSS logged every 10th time (see docstring)."""

    def loop():
        n = 0
        while True:
            time.sleep(GC_PERIOD)
            t0, freed = time.time(), gc.collect()
            n += 1
            if n % 10 == 1:
                rss = next(
                    (
                        ln.split()[1]
                        for ln in open("/proc/self/status")
                        if ln.startswith("VmRSS")
                    ),
                    "?",
                )
                print(
                    f"{time.strftime('%H:%M:%S')} gc-ticker {name}: freed {freed} objects in "
                    f"{time.time() - t0:.2f}s, RSS {int(rss) / 2**20:.1f} GiB",
                    flush=True,
                )

    if GC_PERIOD > 0:
        threading.Thread(target=loop, name="gc-ticker", daemon=True).start()


_run_engine_core = EngineCoreProc.run_engine_core


def run_engine_core_with_gc(*args, **kwargs):
    """EngineCoreProc.run_engine_core (the engine process's entry point) plus the GC ticker. A
    module-level function, so the spawned process can unpickle it from this module."""
    start_gc_ticker("engine")
    return _run_engine_core(*args, **kwargs)


EngineCoreProc.run_engine_core = staticmethod(run_engine_core_with_gc)


def decode_frames(frames_b64: list[str]) -> np.ndarray:
    return np.stack(
        [
            np.asarray(Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB"))
            for b in frames_b64
        ]
    )


def decode_images(images_b64: list[str]) -> list[Image.Image]:
    out = []
    for b in images_b64:
        im = Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
        if im.width % 32 or im.height % 32:
            raise ValueError(
                f"image {im.width}x{im.height}: sides must be multiples of 32"
            )
        out.append(im)
    return out


def gpu_memory_utilization(headroom_gib: float) -> float:
    import torch

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    util = round(min(0.92, 1 - headroom_gib / total), 3)
    log.info(
        "GPU %s: %.1f GiB, %.1f GiB left free -> gpu_memory_utilization %.3f",
        torch.cuda.get_device_name(0),
        total,
        headroom_gib,
        util,
    )
    return util


def build_app(args: argparse.Namespace) -> FastAPI:
    state: dict = {"n": 0, "busy": 0, "progress": time.time()}

    async def stall_watchdog():
        """Exit if requests are in flight and none has finished for STALL_TIMEOUT s (docstring)."""
        while True:
            await asyncio.sleep(30)
            idle = time.time() - state["progress"]
            if state["busy"] and idle > STALL_TIMEOUT:
                log.critical(
                    "%d requests in flight, none finished for %.0f s: engine stalled; exiting",
                    state["busy"],
                    idle,
                )
                os._exit(4)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["processor"] = AutoProcessor.from_pretrained(args.model)
        state["engine"] = AsyncLLMEngine.from_engine_args(
            AsyncEngineArgs(
                model=args.model,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization
                or gpu_memory_utilization(args.gpu_headroom_gib),
                max_num_seqs=args.max_num_seqs,
                # AVP's regions are joined into one video per request (avp_local.py), so one
                # video item may use the whole context; vLLM sizes its encoder cache from this.
                limit_mm_per_prompt={
                    "video": args.max_videos,
                    "image": args.max_images,
                },
                mm_processor_kwargs={"do_resize": False},
                mm_processor_cache_gb=args.mm_processor_cache_gb,
                seed=args.seed,
            )
        )
        log.info("engine ready")
        start_gc_ticker("server")
        watchdog = asyncio.create_task(stall_watchdog()) if STALL_TIMEOUT > 0 else None
        yield
        if watchdog:
            watchdog.cancel()
        state["engine"].shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ok": True, "requests": state["n"], "in_flight": state["busy"]}

    @app.post("/generate")
    async def generate(req: Request):
        t0 = time.time()
        body = await req.json()
        content, inputs, n_frames = [], {}, 0
        v = body.get("video")
        if body.get("content"):  # ordered text and image parts
            imgs = [c["b64"] for c in body["content"] if c["type"] == "image"]
            try:
                images = await asyncio.to_thread(decode_images, imgs) if imgs else []
            except ValueError as e:
                return JSONResponse(status_code=400, content={"error": str(e)})
            n_frames = len(images)
            for c in body["content"]:
                if c["type"] == "image":
                    content.append({"type": "image"})
                else:
                    content.append({"type": "text", "text": c["text"]})
            if n_frames:
                inputs["multi_modal_data"] = {"image": images}
        elif v:
            frames = await asyncio.to_thread(decode_frames, v["frames"])
            n_frames = len(frames)
            meta = {
                "fps": float(v["fps"]),
                "duration": float(v["duration"]),
                "total_num_frames": int(v["total_num_frames"]),
                "frames_indices": [int(i) for i in v["frames_indices"]],
                "width": int(frames.shape[2]),
                "height": int(frames.shape[1]),
                "video_backend": "pyav",
                "do_sample_frames": False,
            }
            inputs["multi_modal_data"] = {"video": [(frames, meta)]}
            content.append({"type": "video"})
        if not body.get("content"):
            content.append({"type": "text", "text": body["prompt"]})
        inputs["prompt"] = state["processor"].apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        sp = SamplingParams(
            max_tokens=int(body.get("max_tokens", 4096)),
            temperature=float(body.get("temperature", 0.7)),
            top_p=float(body.get("top_p", 0.8)),
            top_k=int(body.get("top_k", 20)),
            presence_penalty=float(body.get("presence_penalty", 1.5)),
            repetition_penalty=float(body.get("repetition_penalty", 1.0)),
            seed=body.get("seed"),
        )
        rid = uuid.uuid4().hex
        if not state["busy"]:
            state["progress"] = time.time()
        state["busy"] += 1
        try:
            final = None
            async for out in state["engine"].generate(inputs, sp, rid):
                final = out
        except (
            ValueError
        ) as e:  # input validation, e.g. prompt longer than max_model_len
            log.warning("rejected %s: %s", rid, e)
            return JSONResponse(status_code=400, content={"error": str(e)})
        except Exception as e:  # engine errors; the client retries
            log.exception("failed %s", rid)
            if isinstance(e, EngineDeadError) or state["engine"].errored:
                log.critical("vLLM engine is dead; exiting so the pod restarts")
                os._exit(3)
            return JSONResponse(status_code=500, content={"error": repr(e)})
        finally:
            state["busy"] -= 1
            state["progress"] = time.time()
        assert final is not None, rid  # generate() yields at least the finished output
        o = final.outputs[0]
        state["n"] += 1
        res = {
            "text": o.text,
            "prompt_tokens": len(final.prompt_token_ids),
            "completion_tokens": len(o.token_ids),
            "finish_reason": o.finish_reason,
            "frames": n_frames,
        }
        log.info(
            "req %d frames=%d prompt=%d out=%d finish=%s %.1fs in_flight=%d",
            state["n"],
            n_frames,
            res["prompt_tokens"],
            res["completion_tokens"],
            o.finish_reason,
            time.time() - t0,
            state["busy"],
        )
        return res

    return app


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=49152)
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="default: from --gpu-headroom-gib",
    )
    ap.add_argument(
        "--gpu-headroom-gib",
        type=float,
        default=float(os.environ.get("GPU_HEADROOM_GIB", 10)),
    )
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument(
        "--max-videos",
        type=int,
        default=int(os.environ.get("MAX_VIDEOS", 1)),
        help="per request",
    )
    ap.add_argument(
        "--max-images",
        type=int,
        default=int(os.environ.get("MAX_IMAGES", 0)),
        help="per request",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--mm-processor-cache-gb",
        type=float,
        default=float(os.environ.get("MM_PROCESSOR_CACHE_GB", 0)),
        help="vLLM's processed-input cache; 0 = off (see docstring)",
    )
    args = ap.parse_args()
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
