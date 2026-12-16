#!/usr/bin/env python3
"""Merge an EgoMemReason run (egomem_baseline.py or egomem_avp.py shards) into the leaderboard's
submission format, and score it if the Space's answer is already saved.

    python merge_egomem.py /pvc/runs/<run> --ann /pvc/anno/egomem.json

Writes <run>/predictions.jsonl (every question's prediction and raw output), <run>/submission.json
([{"example_id", "predicted_answer"}] x 500, what the Space's Score tab takes) and
<run>/summary.json. The Space rejects a submission unless every question has one of its option
letters, so a question with no parsable answer (or not run) gets "A", and the summary counts
these. Accuracy comes from the Space (score_egomem.py), since the answer key is private.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egomem_common as C  # noqa: E402


def collect(run: Path) -> dict[int, dict]:
    res: dict[int, dict] = {}
    for sdir in sorted(run.glob("shard_*")):
        res.update(C.done_results(sdir))  # baseline: results.jsonl
        for out in sorted(
            sdir.glob("part_*/output.json")
        ):  # AVP port: its own output file
            try:
                rows = json.load(open(out)).get("results", [])
            except (OSError, ValueError):
                continue
            for r in rows:
                if r.get("example_id") is not None and (
                    not r.get("error") or r["example_id"] not in res
                ):
                    res[r["example_id"]] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", type=Path)
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    qs = C.load_questions(a.ann)
    res = collect(a.run)
    sub = []
    fallback: collections.Counter[str] = collections.Counter()
    errors = 0
    with open(a.run / "predictions.jsonl", "w") as f:
        for q in qs:
            r = res.get(q["example_id"], {})
            pred = r.get("pred")
            errors += bool(r.get("error"))
            if pred in q["options"]:
                pred_out = pred
            else:
                fallback[q["query_type"]] += 1
                pred_out = "A"
            sub.append({"example_id": q["example_id"], "predicted_answer": pred_out})
            f.write(
                json.dumps(
                    {
                        "example_id": q["example_id"],
                        "query_type": q["query_type"],
                        "pred": pred,
                        "submitted": pred_out,
                        **{
                            k: r.get(k)
                            for k in (
                                "raw_output",
                                "synthesizer_raw",
                                "num_frames",
                                "rounds_used",
                                "frames_used_total",
                                "error",
                            )
                            if r.get(k) is not None
                        },
                    }
                )
                + "\n"
            )
    json.dump(sub, open(a.run / "submission.json", "w"))
    summ = {
        "questions": len(qs),
        "answered": sum(
            1 for q in qs if res.get(q["example_id"], {}).get("pred") in q["options"]
        ),
        "errors": errors,
        "fallback_A_by_type": dict(fallback),
        "fallback_A": sum(fallback.values()),
        "pred_letter_distribution": dict(
            collections.Counter(s["predicted_answer"] for s in sub).most_common()
        ),
    }
    rounds = [r["rounds_used"] for r in res.values() if r.get("rounds_used")]
    if rounds:
        summ["rounds"] = dict(sorted(collections.Counter(rounds).items()))
        summ["mean_frames_used"] = round(
            statistics.mean(r.get("frames_used_total") or 0 for r in res.values()), 1
        )
    frames = [r["num_frames"] for r in res.values() if r.get("num_frames")]
    if frames:
        summ["mean_frames"] = round(statistics.mean(frames), 1)
        summ["mean_prompt_tokens"] = round(
            statistics.mean(
                r["prompt_tokens"] for r in res.values() if r.get("prompt_tokens")
            ),
            1,
        )
    score = a.run / "score.json"
    if score.exists():
        summ["score"] = json.load(open(score))
    json.dump(summ, open(a.run / "summary.json", "w"), indent=2)
    print("=" * 70)
    print(
        f"egomem: {summ['answered']}/{len(qs)} questions with a parsable answer, {errors} errors, "
        f"{summ['fallback_A']} submitted as 'A' (no answer)"
    )
    print(json.dumps({k: v for k, v in summ.items() if k not in ("questions",)}))
    print(f"submission: {a.run / 'submission.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
