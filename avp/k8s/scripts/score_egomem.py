#!/usr/bin/env python3
"""Score an EgoMemReason submission.json on the benchmark's leaderboard Space (Ted412/EgoMemReason,
"Score" tab: anonymous, scores against the private answer key and stores nothing; the user agreed
to scoring there on 2026-12-06). Run where the Space is reachable, e.g. the login node:

    pip install gradio_client
    python score_egomem.py <run>/submission.json      # writes <run>/score.json next to it

The tab returns Markdown with per-split and overall accuracy; this keeps the Markdown and the
percentages it finds.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from gradio_client import Client, handle_file

SPACE = "Ted412/EgoMemReason"


def main() -> None:
    sub = Path(sys.argv[1])
    data = json.load(open(sub))
    assert isinstance(data, list) and len(data) == 500, (
        "submission must list all 500 questions"
    )
    md = Client(SPACE, verbose=False).predict(
        handle_file(str(sub)), api_name="/score_only"
    )
    md = md if isinstance(md, str) else json.dumps(md)
    scores = {}
    for line in md.splitlines():  # rows look like "| Temporal Counting | **28.0** |"
        m = re.match(
            r"^\|\s*([^|]+?)\s*\|\s*\**([0-9]+(?:\.[0-9]+)?)\**\s*\|$", line.strip()
        )
        if m:
            scores[m.group(1)] = float(m.group(2))
    if not scores:
        sys.exit(f"no scores in the Space's answer:\n{md}")
    out = {"space": SPACE, "markdown": md, "scores": scores}
    json.dump(out, open(sub.parent / "score.json", "w"), indent=2)
    print(md)


if __name__ == "__main__":
    main()
