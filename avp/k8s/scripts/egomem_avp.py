#!/usr/bin/env python3
"""EgoMemReason with the benchmark authors' AVP port (github.com/Ziyang412/EgoMemReason
agentic/AVP, the paper's "AVP" row: Gemini-3-Flash, 34.0), with every Gemini call answered by the
local Qwen3-VL server instead.

    python egomem_avp.py --repo /pvc/EgoMemReason --ann egomem.json --index egolife_frames_index.json \
        --out <run> --shard-id 0 --num-shards 8

Runs agentic/AVP/eval_agentic_gemini.evaluate unchanged, with the canonical settings of
run_avp_final_benchmark.sh (max_frames 512 per observation, 3 rounds, total frame budget 1024,
default frame size 384), after replacing the two functions that call Gemini:
  - call_gemini_text(client, model, prompt, temperature=0.0)       planner / reflector / synthesizer
  - call_gemini_multimodal(client, model, prompt, frame_paths, frame_size)   observer: prompt, then
    the frames, each resized to a frame_size square by the port's own _frame_bytes_for_model
Both use temperature 0 there, so greedy decoding here; up to AVP_MAX_TOKENS (4096) new tokens.
Gemini's MEDIA_RESOLUTION_MEDIUM has no Qwen3-VL equivalent: each 256/384/512 square becomes
64/144/256 image tokens.

Context clamp (the one change to the port's behaviour): its planner may ask for up to 1024 frames
in one observation (MAX_FRAMES_PER_OBSERVATION) at 256/384/512 px, which fits Gemini's 1M-token
context but not Qwen3-VL's MAX_MODEL_LEN (163,840 here): 1024 frames at 384 px are ~172K tokens,
and the server rejected such calls, failing the question (2026-12-07). So after the port's own
clamp of max_frames to the remaining budget, max_frames is also clamped to what fits the context
at the chosen frame size (~(side/32)^2 + 28 tokens per frame, with room for the prompt and the
output): ~905 frames at 384 px, ~548 at 512 px, never at 256 px. Each clamp is logged to
usage.jsonl (kind "clamp").

Each run writes shard_<id>/part_<k>/{dataset.json, output.json, usage.jsonl}; output.json is the
port's own result file (saved after every question). A rerun skips questions answered without
error.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egomem_common as C  # noqa: E402

MAX_TOKENS = int(os.environ.get("AVP_MAX_TOKENS", 4096))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", 163840))
PROMPT_RESERVE = (
    4000  # the observer prompt without its per-frame timestamp lines (~2.5K measured)
)
USAGE: dict[str, str | None] = {"path": None}


def frames_that_fit(frame_size: int) -> int:
    """Most frames of side frame_size whose observer call fits MAX_MODEL_LEN (docstring)."""
    per_frame = (
        frame_size // 32
    ) ** 2 + 28  # image tokens + vision start/end + its timestamp line
    return (MAX_MODEL_LEN - MAX_TOKENS - PROMPT_RESERVE) // per_frame


def _log_usage(rec: dict) -> None:
    if USAGE["path"]:
        with open(USAGE["path"], "a") as f:
            f.write(json.dumps(rec) + "\n")


def _call(content: list, kind: str, temperature: float) -> str:
    t0 = time.time()
    body = {"content": content, **C.greedy(MAX_TOKENS)}
    if temperature:  # the port always passes 0.0; kept for completeness
        body.update(temperature=float(temperature), top_p=1.0, seed=0)
    out = C.post(body)
    _log_usage(
        {
            "t": time.time(),
            "kind": kind,
            "images": out.get("frames"),
            "prompt_tokens": out.get("prompt_tokens"),
            "completion_tokens": out.get("completion_tokens"),
            "finish_reason": out.get("finish_reason"),
            "total_s": round(time.time() - t0, 2),
        }
    )
    return (out["text"] or "").strip()


def patch(repo: Path):
    sys.path.insert(0, str(repo / "agentic" / "AVP"))
    sys.path.insert(0, str(repo / "evaluation" / "Gemini"))
    import agent_loop
    import eval_agentic_gemini as E

    def call_text(client, model, prompt, temperature=0.0):
        return _call([{"type": "text", "text": prompt}], "text", temperature)

    def call_multimodal(client, model, prompt, frame_paths, frame_size):
        images = [
            base64.b64encode(
                agent_loop._frame_bytes_for_model(p, frame_size)[0]
            ).decode()
            for p in frame_paths
        ]
        return _call(
            [{"type": "text", "text": prompt}]
            + [{"type": "image", "b64": b} for b in images],
            "frames",
            0.0,
        )

    plan_unclamped = agent_loop.AgenticEvaluator._plan

    def plan_within_context(self, ctx):
        plan, raw, latency = plan_unclamped(self, ctx)
        cap = frames_that_fit(int(plan.get("frame_size") or 384))
        if plan["max_frames"] > cap:
            _log_usage(
                {
                    "t": time.time(),
                    "kind": "clamp",
                    "frame_size": plan.get("frame_size"),
                    "max_frames": plan["max_frames"],
                    "clamped_to": cap,
                }
            )
            plan.setdefault("max_frames_requested", plan["max_frames"])
            plan["max_frames"] = cap
        return plan, raw, latency

    agent_loop.AgenticEvaluator._plan = plan_within_context
    agent_loop.call_gemini_text = call_text
    agent_loop.call_gemini_multimodal = call_multimodal
    E.genai = SimpleNamespace(
        Client=lambda *a, **k: None
    )  # never used: both calls are replaced
    return E


def done_ids(sdir: Path) -> set:
    ids = set()
    for out in sdir.glob("part_*/output.json"):
        try:
            rows = json.load(open(out)).get("results", [])
        except (OSError, ValueError):
            continue
        ids |= {r["example_id"] for r in rows if r.get("pred") and not r.get("error")}
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True, type=Path, help="EgoMemReason checkout")
    ap.add_argument("--ann", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=512)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--total-frame-budget", type=int, default=1024)
    ap.add_argument("--frame-size", type=int, default=384)
    ap.add_argument(
        "--model", default=os.environ.get("MODEL", "Qwen/Qwen3-VL-8B-Instruct")
    )
    a = ap.parse_args()

    qs = C.load_questions(a.ann)
    if a.limit:
        qs = qs[: a.limit]
    sdir = a.out / f"shard_{a.shard_id:03d}"
    done = done_ids(sdir) if sdir.exists() else set()
    todo = [
        q for q in C.shard(qs, a.shard_id, a.num_shards) if q["example_id"] not in done
    ]
    C.log(f"shard {a.shard_id}/{a.num_shards}: {len(todo)} to run, {len(done)} done")
    if not todo:
        return
    E = patch(a.repo)
    part = C.next_part(sdir)
    json.dump(todo, open(part / "dataset.json", "w"))
    USAGE["path"] = str(part / "usage.jsonl")
    E.evaluate(
        dataset_path=str(part / "dataset.json"),
        frames_index_path=a.index,
        output_path=str(part / "output.json"),
        model=a.model,
        planner_model=None,
        observer_model=None,
        reflector_model=None,
        synthesizer_model=None,
        api_key="",
        max_frames=a.max_frames,
        frame_size=a.frame_size,
        max_rounds=a.max_rounds,
        total_frame_budget=a.total_frame_budget,
        limit=None,
        num_jobs=1,
        job_id=0,
        save_every=1,
        sleep_sec=0.0,
        save_frame_paths=False,
        default_query_type=None,
    )


if __name__ == "__main__":
    main()
