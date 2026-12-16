#!/usr/bin/env python3
"""EgoMemReason, Qwen3-VL without AVP, as the paper's reference script runs it
(github.com/Ziyang412/EgoMemReason evaluation/Qwen3VL/run_egolife_qwen3vl.py, default
"direct" prompt strategy), against the local server instead of in-process transformers.

    python egomem_baseline.py --ann egomem.json --index egolife_frames_index.json --out <run> \
        --shard-id 0 --num-shards 8 --frames 256

Per question, as in the reference script and the paper (Sec. 4.1: "we uniformly sample 1024 frames
from the video start to the query timestamp tq, which are further down-scaled if necessary"):
  - frames: every index frame of that person up to query_time, then --frames of them at
    np.linspace(0, n-1, frames) (Table 1's Qwen-3-VL-8B 29.6 is its 256-frame setting, Table 4;
    the paper's default count is 1024)
  - each frame a separate image (read and resized by 8 threads here), max_pixels 151,200 (the reference run scripts' MAX_PIXELS), images
    first, then the prompt
  - prompt: build_prompt_direct ("Answer: [LETTER]" then a brief explanation) over the question and
    "A. ..." option lines; greedy decoding, 64 new tokens (out_seq_length), parse_choice
Writes shard_<id>/part_<k>/results.jsonl (one line per question); questions already answered are
skipped on a rerun.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egomem_common as C  # noqa: E402

INSTRUCTION = (
    "You are reviewing a week-long video log, presented as an ordered sequence of image frames. "
    "Review the frames carefully and answer the multiple-choice question.\n"
    "First state your answer as: Answer: [LETTER]\n"
    "Then provide a brief explanation of your reasoning on the next lines."
)


def build_prompt(q: dict) -> str:
    query = "\n".join(
        [q["question"], ""] + [f"{k}. {v}" for k, v in q["options"].items()]
    )
    return "\n".join([INSTRUCTION, "", query])


def answer(
    q: dict,
    index: dict,
    frames: int,
    max_pixels: int,
    max_tokens: int,
    pool: ThreadPoolExecutor,
) -> dict:
    t0 = time.time()
    sel = C.uniform(C.frames_before(index, q["identity"], q["query_time"]), frames)
    images = list(pool.map(lambda e: C.qwen_image_jpeg(e["path"], max_pixels), sel))
    prep_s = time.time() - t0
    body = {
        "content": [{"type": "image", "b64": b} for b in images]
        + [{"type": "text", "text": build_prompt(q)}],
        **C.greedy(max_tokens),
    }
    out = C.post(body)
    pred = C.parse_choice(out["text"], q["options"])
    return {
        "example_id": q["example_id"],
        "query_type": q.get("query_type"),
        "pred": pred,
        "raw_output": out["text"],
        "num_frames": len(sel),
        "first_frame": f"{sel[0]['day']} {sel[0]['time']}" if sel else None,
        "last_frame": f"{sel[-1]['day']} {sel[-1]['time']}" if sel else None,
        "prompt_tokens": out.get("prompt_tokens"),
        "finish_reason": out.get("finish_reason"),
        "prep_s": round(prep_s, 1),
        "total_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ann", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--max-pixels", type=int, default=151200)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()

    qs = C.load_questions(a.ann)
    if a.limit:
        qs = qs[: a.limit]
    sdir = a.out / f"shard_{a.shard_id:03d}"
    done = {k for k, r in C.done_results(sdir).items() if not r.get("error")}
    todo = [
        q for q in C.shard(qs, a.shard_id, a.num_shards) if q["example_id"] not in done
    ]
    C.log(
        f"shard {a.shard_id}/{a.num_shards}: {len(todo)} to run, {len(done)} done; {a.frames} frames"
    )
    if not todo:
        return
    index = json.load(open(a.index))
    part = C.next_part(sdir)
    with open(part / "results.jsonl", "a") as f, ThreadPoolExecutor(8) as pool:
        for n, q in enumerate(todo, 1):
            try:
                r = answer(q, index, a.frames, a.max_pixels, a.max_tokens, pool)
            except Exception as e:
                r = {
                    "example_id": q["example_id"],
                    "query_type": q.get("query_type"),
                    "pred": None,
                    "error": repr(e)[:500],
                }
            f.write(json.dumps(r) + "\n")
            f.flush()
            C.log(
                f"[{n}/{len(todo)}] q{q['example_id']} pred={r.get('pred')} frames={r.get('num_frames')} "
                f"tokens={r.get('prompt_tokens')} {r.get('total_s')}s {r.get('error', '')}"
            )


if __name__ == "__main__":
    main()
