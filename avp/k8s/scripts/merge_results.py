#!/usr/bin/env python3
"""Merge an AVP run's shard results and report accuracy (overall and by the paper's splits).

    python merge_results.py /pvc/runs/<run> --ann /pvc/anno/<bench>.json --bench <bench> [--limit N]

Reads <run>/shard_*/part_*/{indices.json,results.jsonl} (written by avp_local.py), keeps the latest
result per question (a later success replaces an error; an error never replaces a success), and
writes <run>/results.jsonl (one line per answered question, with its index "i" in --ann) and
<run>/summary.json. Accuracy follows AVP's eval_dataset.py: errors and timeouts count as wrong,
over the questions run so far; "coverage" says how many of the benchmark's questions that is.

Splits (paper Table 1): Video-MME overall + long (video_id 601-900 = the 30-60 min videos);
LongVideoBench val overall + long (900-3600 s duration group); LVBench overall; plus a per-task
breakdown wherever the annotation has a task_type.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
from pathlib import Path


def load_shard_results(sdir: Path) -> dict[int, dict]:
    """{index in the annotation: latest result} for one shard directory."""
    res: dict[int, dict] = {}
    for part in sorted(Path(sdir).glob("part_*")):
        try:
            indices = json.load(open(part / "indices.json"))
            lines = [ln for ln in open(part / "results.jsonl") if ln.strip()]
        except (OSError, ValueError):
            continue
        for i, ln in zip(indices, lines):
            try:
                r = json.loads(ln)
            except ValueError:  # a line cut short by a killed pod
                continue
            if i not in res or "error" not in r:
                res[i] = r
    return res


def split_of(bench: str, s: dict) -> str | None:
    if bench == "videomme":
        vid = int(s.get("video_id", 0))
        return "short" if vid <= 300 else "medium" if vid <= 600 else "long"
    if bench == "lvb":
        d = float(s.get("duration") or 0)
        return (
            "8-15s"
            if d <= 15
            else "15-60s"
            if d <= 60
            else "180-600s"
            if d <= 600
            else "900-3600s (long)"
        )
    return None


def acc(rs: list[dict]) -> dict:
    n = len(rs)
    c = sum(bool(r.get("correct")) for r in rs)
    return {
        "n": n,
        "correct": c,
        "accuracy": round(100 * c / n, 2) if n else None,
        "errors": sum("error" in r for r in rs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", type=Path)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ann = json.load(open(a.ann))
    if a.limit:
        ann = ann[: a.limit]
    res: dict[int, dict] = {}
    for sdir in sorted(a.run.glob("shard_*")):
        res.update(load_shard_results(sdir))
    res = {i: r for i, r in res.items() if i < len(ann)}
    with open(a.run / "results.jsonl", "w") as f:
        for i in sorted(res):
            f.write(json.dumps({"i": i, **res[i]}) + "\n")

    rows = list(res.items())
    summary = {
        "bench": a.bench,
        "questions": len(ann),
        "answered": len(res),
        "coverage": round(100 * len(res) / len(ann), 1) if ann else 0,
        "overall": acc([r for _, r in rows]),
    }
    groups = collections.defaultdict(list)
    tasks = collections.defaultdict(list)
    for i, r in rows:
        g = split_of(a.bench, ann[i])
        if g:
            groups[g].append(r)
        t = ann[i].get("task_type") or ann[i].get("question_type")
        if isinstance(t, str) and t:
            tasks[t].append(r)
    if groups:
        summary["splits"] = {g: acc(v) for g, v in sorted(groups.items())}
    if tasks:
        summary["tasks"] = {t: acc(v) for t, v in sorted(tasks.items())}
    ok = [r for _, r in rows if "error" not in r]
    if ok:
        summary["rounds"] = dict(
            sorted(
                collections.Counter(r.get("num_rounds") for r in ok).items(), key=str
            )
        )
        summary["no_answer_letter"] = sum(
            1 for r in ok if not str(r.get("predicted", "")).strip()[:1].isalpha()
        )
    errs = collections.Counter(str(r["error"])[:120] for _, r in rows if "error" in r)
    summary["top_errors"] = errs.most_common(5)

    usage = []
    for p in glob.glob(str(a.run / "shard_*" / "part_*" / "usage.jsonl")):
        usage += [json.loads(ln) for ln in open(p) if ln.strip()]
    if usage:
        vid = [u for u in usage if u.get("video")]
        mean = lambda xs: round(statistics.mean(xs), 1) if xs else None  # noqa: E731
        summary["calls"] = {
            "total": len(usage),
            "per_question": round(len(usage) / max(1, len(res)), 2),
            "video_calls": len(vid),
            "mean_frames": mean([u["frames"] for u in vid if u.get("frames")]),
            "mean_prompt_tokens_video": mean(
                [u["prompt_tokens"] for u in vid if u.get("prompt_tokens")]
            ),
            "mean_prompt_tokens_text": mean(
                [
                    u["prompt_tokens"]
                    for u in usage
                    if not u.get("video") and u.get("prompt_tokens")
                ]
            ),
            "mean_completion_tokens": mean(
                [u["completion_tokens"] for u in usage if u.get("completion_tokens")]
            ),
            "truncated_outputs": sum(u.get("finish_reason") == "length" for u in usage),
            "mean_decode_s": mean([u["decode_s"] for u in vid]),
            "mean_call_s": mean([u["total_s"] for u in usage]),
            "resolution": dict(collections.Counter(u.get("resolution") for u in vid)),
        }
    json.dump(summary, open(a.run / "summary.json", "w"), indent=2)

    o = summary["overall"]
    print("=" * 70)
    print(
        f"{a.bench}: {o['correct']}/{o['n']} = {o['accuracy']}%  "
        f"(answered {len(res)}/{len(ann)} questions, {o['errors']} errors)"
    )
    for g, v in summary.get("splits", {}).items():
        print(f"  {g:<22} {v['correct']}/{v['n']} = {v['accuracy']}%")
    if "calls" in summary:
        print("  calls:", json.dumps(summary["calls"]))
    for e, n in summary["top_errors"]:
        print(f"  error x{n}: {e}")
    print(f"summary: {a.run / 'summary.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
