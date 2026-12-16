#!/usr/bin/env python3
"""Baseline without AVP: Qwen3-VL answers each question in ONE call, from frames sampled
uniformly over the whole video. Same server, frame sampler and output layout as avp_local.py,
so merge_results.py scores both the same way.

    python baseline.py --ann /pvc/anno/videomme.json --out /pvc/runs/<run> --shard-id 3 --num-shards 16

Frames: --frames (default 512) at --resolution (default low, <= AVP_LOW_PIXELS = 128K px per
frame), i.e. the same per-call budget AVP's own uniform scans use (max_frame_low = 512), sampled by
avp_local.build_video (one frame per equal bin, the bin's keyframe if it has one, exact timestamps
for the model). Sampling parameters are avp_local.SAMPLING (Qwen3-VL's recommended ones, as AVP
used), so the only difference from the AVP runs is the agent loop. Prompt: lmms-eval's
Video-MME multiple-choice prompt; the answer is the first option letter in the reply.

Resume: each run writes shard_<id>/part_<k>/{indices.json, results.jsonl, usage.jsonl}; questions
already answered (without error) in earlier parts are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avp_local as A  # noqa: E402
from merge_results import load_shard_results  # noqa: E402

PROMPT = (
    "Select the best answer to the following multiple-choice question based on the video. "
    "Respond with only the letter ({letters}) of the correct option.\n{question}\n{options}\n"
    "The best answer is:"
)


def ground_truth(s: dict) -> str:
    m = re.search(r"<answer>(.*?)</answer>", s.get("solution") or "")
    return (m.group(1) if m else s.get("answer", "")).strip()


def first_letter(text: str, n: int) -> str:
    letters = "".join(chr(65 + k) for k in range(n))
    m = re.search(rf"\b([{letters}])\b", text.strip().upper()) or re.search(
        rf"([{letters}])", text.strip().upper()
    )
    return m.group(1) if m else ""


def answer(s: dict, frames: int, resolution: str, max_tokens: int) -> dict:
    opts = s.get("options", [])
    prompt = PROMPT.format(
        letters=", ".join(chr(65 + k) for k in range(len(opts))),
        question=s["question"],
        options="\n".join(opts),
    )
    dur = A.SAMPLER.info(s["path"]).duration
    t0 = time.time()
    video = A.build_video(
        [{"src": s["path"], "start": 0.0, "end": dur, "fps": frames / dur}], resolution
    )
    size = video.pop("_size")
    decode_s = time.time() - t0
    body = {"prompt": prompt, "video": video, "max_tokens": max_tokens, **A.SAMPLING}
    body["seed"] = (
        zlib.crc32((prompt + json.dumps(video["frames_indices"])).encode()) & 0x7FFFFFFF
    )
    out = A._post(body)
    A._log_usage(
        {
            "t": time.time(),
            "model": "baseline",
            "video": True,
            "parts": [
                {"start": 0.0, "end": round(dur, 2), "fps": round(frames / dur, 4)}
            ],
            "resolution": resolution,
            "frame_size": list(size),
            "frames": out.get("frames"),
            "prompt_tokens": out.get("prompt_tokens"),
            "completion_tokens": out.get("completion_tokens"),
            "finish_reason": out.get("finish_reason"),
            "decode_s": round(decode_s, 2),
            "total_s": round(time.time() - t0, 2),
        }
    )
    pred = first_letter(out["text"], len(opts))
    gt = ground_truth(s)
    return {
        "video_id": s.get("video_id"),
        "question": s["question"],
        "ground_truth": gt,
        "predicted": pred,
        "response": out["text"],
        "correct": bool(pred) and pred == gt.upper(),
        "num_rounds": 1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--frames", type=int, default=int(os.environ.get("BASELINE_FRAMES", 512))
    )
    ap.add_argument(
        "--resolution",
        default=os.environ.get("BASELINE_RES", "low"),
        choices=["low", "medium", "high"],
    )
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument(
        "--retry-errors", action="store_true"
    )  # errored questions are always retried
    a = ap.parse_args()

    ann = json.load(open(a.ann))
    if a.limit:
        ann = ann[: a.limit]
    sdir = a.out / f"shard_{a.shard_id:03d}"
    done = {i for i, r in load_shard_results(sdir).items() if "error" not in r}
    todo = [
        i for i in range(len(ann)) if i % a.num_shards == a.shard_id and i not in done
    ]
    print(
        f"shard {a.shard_id}/{a.num_shards}: {len(todo)} to run, {len(done)} done; "
        f"{a.frames} frames at {a.resolution}",
        flush=True,
    )
    if not todo:
        return
    k = len(list(sdir.glob("part_*"))) if sdir.exists() else 0
    part = sdir / f"part_{k:02d}"
    part.mkdir(parents=True, exist_ok=True)
    json.dump(todo, open(part / "indices.json", "w"))
    os.environ["AVP_USAGE_LOG"] = str(part / "usage.jsonl")
    correct = 0
    with open(part / "results.jsonl", "a") as f:
        for n, i in enumerate(todo, 1):
            try:
                r = answer(ann[i], a.frames, a.resolution, a.max_tokens)
            except (
                Exception
            ) as e:  # recorded like AVP does; merge_results counts it as wrong
                r = {
                    "video_id": ann[i].get("video_id"),
                    "error": repr(e)[:500],
                    "correct": False,
                }
            correct += bool(r.get("correct"))
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(
                f"[{n}/{len(todo)}] q{i} pred={r.get('predicted')} gt={r.get('ground_truth')} "
                f"{'ok' if r.get('correct') else 'x'}  running {correct}/{n}",
                flush=True,
            )


if __name__ == "__main__":
    main()
