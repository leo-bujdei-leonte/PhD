#!/usr/bin/env python3
"""EgoMemReason with the benchmark authors' AVP port (Ziyang412/EgoMemReason @ 2ea98f7, agentic/AVP)
on the Gemini API, run from this machine; resumable, and it stops cleanly at the daily quota.

    .venv\\Scripts\\python.exe egomem_avp_gemini.py        # start, or resume where the last run stopped
    .venv\\Scripts\\python.exe egomem_avp_gemini.py --limit 3 --workers 2   # only the first 3 questions

Runs agentic/AVP/eval_agentic_gemini.evaluate unchanged, with the canonical settings of
run_avp_final_benchmark.sh (512 frames per observation, 3 rounds, 1024-frame budget, 384 px default
frame size, temperature 0, MEDIA_RESOLUTION_MEDIUM), in --workers threads that share one frames
index. Only the transport around the port's Gemini calls changes (Models.generate_content is wrapped):
  - 5xx, timeouts, dropped connections and per-minute 429s are retried with backoff (the port
    retries nothing, so one "503 high demand" lost the question); a call still failing after
    RETRY_WINDOW seconds fails its question, and the next run redoes it;
  - a 429 for a per-day quota ("PerDay" / "per day" in it), or 429s for longer than QUOTA_WINDOW,
    stops every worker: finished questions are already saved, questions in flight are dropped and
    rerun next time (Gemini's daily quotas reset at midnight Pacific time);
  - every call's tokens and latency, and every API error, go to <run>/api_calls.jsonl.
Two fixes to run the port here: it imports eval_gemini_frames from agentic/Gemini/, which is in
evaluation/Gemini/ (added to sys.path), and it reads the questions with the platform encoding, so
this script runs Python in UTF-8 mode (57 questions have non-ASCII text).

Layout as ../k8s/scripts/egomem_avp.py's: <run>/shard_<i>/part_<k>/{dataset.json, output.json},
output.json being the port's own result file, saved after every question. After each session this
runs ../k8s/scripts/merge_egomem.py, which writes <run>/submission.json (questions not answered yet
are submitted as "A"), predictions.jsonl and summary.json. A rerun skips every question answered
without error, in any shard. Score the finished submission with ../k8s/scripts/score_egomem.py.

Frames: the local EgoLife 1-fps pool (512x512 JPEGs, from ../k8s/scripts/egolife_frames.py), indexed
by build_local_index.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent  # PhD/avp/gemini
PHD = HERE.parents[1]
GIT = PHD.parent
SCRIPTS = PHD / "avp" / "k8s" / "scripts"
sys.path.insert(0, str(SCRIPTS))

RETRY_WINDOW = 1200  # s: give up on a call failing with 5xx / timeouts after this long
QUOTA_WINDOW = (
    1800  # s: 429s for this long count as the daily quota even without "PerDay"
)
REQUEST_TIMEOUT_MS = 600_000
SETTINGS = ("model", "max_frames", "max_rounds", "total_frame_budget", "frame_size")

STOP = threading.Event()
LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "api_log": None,
    "finished": 0,
    "failed": 0,
    "done_before": 0,
    "total": 0,
}


class DailyQuotaExhausted(BaseException):
    """BaseException, so the port's per-question `except Exception` does not record it as the
    question's error: it ends the worker's loop, and the question is rerun next session."""


def log(msg: str) -> None:
    with LOCK:
        print(time.strftime("[%m-%d %H:%M:%S]"), msg, flush=True)


def api_log(rec: dict) -> None:
    if STATE["api_log"]:
        with LOCK, open(STATE["api_log"], "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def retry_delay(text: str) -> float | None:
    """The delay a 429 asks for: RetryInfo 'retryDelay': '41s', or the message's 'Please retry in 9.7s'."""
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", text) or re.search(
        r"retry in (\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE
    )
    return float(m.group(1)) if m else None


def is_daily_quota(text: str) -> bool:
    """A per-day quota: quotaId '...PerDay...' or a description like 'requests per day limit exceeded'
    (per-minute ones say 'PerMinute' / 'per minute')."""
    return re.search(r"per\s*day", text, re.IGNORECASE) is not None


def _transport_errors() -> tuple:
    """TransportError of whichever of httpx / httpx2 (a fork) google-genai is using."""
    found = [ConnectionError, TimeoutError]
    for name in ("httpx", "httpx2"):
        try:
            found.append(__import__(name).TransportError)
        except ImportError:
            pass
    return tuple(found)


def is_transient(e: Exception) -> bool:
    from google.genai import errors

    if isinstance(e, errors.APIError):
        return e.code is not None and (e.code >= 500 or e.code == 408)
    return isinstance(e, _transport_errors())


def call_with_retry(orig, self, model, contents, config, **kw):
    """Models.generate_content with retries (docstring at the top)."""
    from google.genai import errors

    images = (
        sum(1 for p in contents if getattr(p, "inline_data", None) is not None)
        if isinstance(contents, list)
        else 0
    )
    start, delay, first_429, attempt = time.time(), 5.0, None, 0
    while True:
        if STOP.is_set():
            raise DailyQuotaExhausted("another worker reached the daily quota")
        attempt += 1
        t0 = time.time()
        try:
            resp = orig(self, model=model, contents=contents, config=config, **kw)
        except Exception as e:
            code = getattr(e, "code", None) if isinstance(e, errors.APIError) else None
            text = str(e)
            api_log(
                {
                    "t": round(t0, 1),
                    "model": model,
                    "images": images,
                    "attempt": attempt,
                    "latency_s": round(time.time() - t0, 2),
                    "status": code,
                    "error": text[:4000],
                }
            )
            now = time.time()
            if code == 429:
                first_429 = first_429 or now
                if is_daily_quota(text) or now - first_429 > QUOTA_WINDOW:
                    if not STOP.is_set():
                        STOP.set()
                        log(f"DAILY QUOTA reached, stopping all workers: {text[:400]}")
                    raise DailyQuotaExhausted(text) from e
                wait = retry_delay(text) or delay
            elif is_transient(e) and now - start < RETRY_WINDOW:
                wait = delay
            else:
                raise  # other 4xx, or still failing after RETRY_WINDOW: the question fails
            if attempt in (3, 10) or attempt % 25 == 0:
                log(
                    f"call retrying ({attempt} attempts, {now - start:.0f} s so far): {text[:160]}"
                )
            STOP.wait(min(wait, 300) + random.uniform(0, 2))
            delay = min(delay * 2, 120)
            continue
        u = resp.usage_metadata
        api_log(
            {
                "t": round(t0, 1),
                "model": model,
                "images": images,
                "attempt": attempt,
                "latency_s": round(time.time() - t0, 2),
                "status": 200,
                "prompt_tokens": getattr(u, "prompt_token_count", None),
                "output_tokens": getattr(u, "candidates_token_count", None),
                "thought_tokens": getattr(u, "thoughts_token_count", None),
                "model_version": getattr(resp, "model_version", None),
            }
        )
        return resp


class QuietTqdm:
    """The port's progress bar and per-question lines, replaced by this script's own log."""

    def __init__(self, iterable, **_):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix_str(self, *_, **__):
        pass

    @staticmethod
    def write(s: str) -> None:
        if "ERROR" in s:  # "[job 1/1] ERROR <id> err=..."
            log(s)


def patch(repo: Path, index: dict):
    sys.path.insert(0, str(repo / "agentic" / "AVP"))
    sys.path.insert(0, str(repo / "evaluation" / "Gemini"))
    from google import genai
    from google.genai import models

    import agent_loop
    import eval_agentic_gemini as E

    orig_generate = models.Models.generate_content

    def generate_content(self, *, model, contents, config=None, **kw):
        return call_with_retry(orig_generate, self, model, contents, config, **kw)

    models.Models.generate_content = generate_content

    def client(api_key, http_options):
        return genai.Client(
            api_key=api_key,
            http_options={**http_options, "timeout": REQUEST_TIMEOUT_MS},
        )

    orig_run = agent_loop.AgenticEvaluator.run

    def run(self, *, example, frames_by_identity):
        t0 = time.time()
        try:
            out = orig_run(self, example=example, frames_by_identity=frames_by_identity)
        except Exception as e:
            with LOCK:
                STATE["failed"] += 1
            log(
                f"q{example.get('example_id')} failed (rerun next session): {str(e)[:300]}"
            )
            raise
        with LOCK:
            STATE["finished"] += 1
            n = STATE["done_before"] + STATE["finished"]
        log(
            f"[{n}/{STATE['total']}] q{example.get('example_id')} {example.get('query_type')}: "
            f"pred={out.get('pred') or '?'} rounds={out.get('rounds_used')} frames={out.get('frames_used_total')} "
            f"{time.time() - t0:.0f} s"
        )
        return out

    agent_loop.AgenticEvaluator.run = run
    E.genai = SimpleNamespace(Client=client)
    E.tqdm = QuietTqdm
    E.print = lambda *a, **k: (
        None
    )  # its end-of-shard accuracy (always 0: the public file has no answers)
    E.load_frames_index = lambda path: index  # one copy for all workers
    return E


def done_ids(run: Path) -> set:
    ids = set()
    for out in run.glob("shard_*/part_*/output.json"):
        try:
            rows = json.load(open(out, encoding="utf-8")).get("results", [])
        except (OSError, ValueError):
            continue
        ids |= {r["example_id"] for r in rows if r.get("pred") and not r.get("error")}
    return ids


def api_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    for ln in open(PHD / ".env", encoding="utf-8"):
        k, _, v = ln.strip().partition("=")
        if k.strip().removeprefix("export ").strip() == "GEMINI_API_KEY":
            return v.strip().strip("'\"")
    sys.exit(f"no GEMINI_API_KEY in the environment or {PHD / '.env'}")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> None:
    if not sys.flags.utf8_mode:  # see the docstring
        sys.exit(subprocess.run([sys.executable, "-X", "utf8", *sys.argv]).returncode)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument(
        "--run", type=Path, help="run directory (default ../results/egomem/avp-<model>)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--repo", type=Path, default=GIT / "EgoMemReason")
    ap.add_argument(
        "--ann",
        type=Path,
        default=GIT / "EgoMemReason" / "data" / "annotations_public.jsonl",
    )
    ap.add_argument(
        "--index", type=Path, default=GIT / "EgoLife" / "egolife_frames_index.json"
    )
    ap.add_argument("--max-frames", type=int, default=512)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--total-frame-budget", type=int, default=1024)
    ap.add_argument("--frame-size", type=int, default=384)
    a = ap.parse_args()

    run = a.run or PHD / "avp" / "results" / "egomem" / f"avp-{a.model}"
    (run / "logs").mkdir(parents=True, exist_ok=True)
    logf = open(
        run / "logs" / f"{datetime.datetime.now():%Y%m%dT%H%M%S}.log",
        "a",
        encoding="utf-8",
    )
    sys.stdout = Tee(sys.__stdout__, logf)
    sys.stderr = Tee(sys.__stderr__, logf)
    STATE["api_log"] = run / "api_calls.jsonl"

    settings = {k: getattr(a, k) for k in SETTINGS}
    cfg = run / "config.json"
    if cfg.exists():
        old = json.load(open(cfg, encoding="utf-8"))
        if {k: old.get(k) for k in SETTINGS} != settings:
            sys.exit(f"{run} was run with {old}, not {settings}: use another --run")
    else:
        json.dump(
            {
                **settings,
                "repo_commit": "2ea98f7",
                "started": datetime.datetime.now().isoformat(timespec="seconds"),
                "index": str(a.index),
                "questions": str(a.ann),
            },
            open(cfg, "w", encoding="utf-8"),
            indent=2,
        )

    import egomem_common as C

    qs = C.load_questions(str(a.ann))
    if a.limit:
        qs = qs[: a.limit]
    done = done_ids(run)
    todo = [q for q in qs if q["example_id"] not in done]
    STATE["done_before"], STATE["total"] = len(qs) - len(todo), len(qs)
    log(
        f"{a.model} on {run}: {len(qs) - len(todo)}/{len(qs)} done, {len(todo)} to run with {a.workers} workers"
    )

    if todo:
        t0 = time.time()
        index = json.load(open(a.index, encoding="utf-8"))
        log(
            f"frames index: {sum(map(len, index.values()))} frames, loaded in {time.time() - t0:.0f} s"
        )
        E = patch(a.repo, index)
        key = api_key()

        def worker(part: Path) -> None:
            try:
                E.evaluate(
                    dataset_path=str(part / "dataset.json"),
                    frames_index_path=str(a.index),
                    output_path=str(part / "output.json"),
                    model=a.model,
                    planner_model=None,
                    observer_model=None,
                    reflector_model=None,
                    synthesizer_model=None,
                    api_key=key,
                    max_frames=a.max_frames,
                    frame_size=a.frame_size,
                    max_rounds=a.max_rounds,
                    total_frame_budget=a.total_frame_budget,
                    limit=None,
                    num_jobs=1,
                    job_id=0,
                    save_every=1,
                    sleep_sec=0.0,
                    save_frame_paths=True,
                    default_query_type=None,
                )
            except DailyQuotaExhausted:
                pass
            except BaseException:
                log(f"worker {part} crashed:\n{traceback.format_exc()}")

        threads = []
        for i in range(a.workers):
            mine = C.shard(todo, i, a.workers)
            if not mine:
                continue
            part = C.next_part(run / f"shard_{i:03d}")
            json.dump(mine, open(part / "dataset.json", "w", encoding="utf-8"))
            threads.append(threading.Thread(target=worker, args=(part,), daemon=True))
        for t in threads:
            t.start()
        try:
            while any(t.is_alive() for t in threads):
                time.sleep(1)
        except KeyboardInterrupt:
            log("interrupted: finished questions are saved; rerun to resume")
            STATE["interrupted"] = True
            STOP.set()
            for t in threads:
                t.join(timeout=60)

    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(SCRIPTS / "merge_egomem.py"),
            str(run),
            "--ann",
            str(a.ann),
        ]
    )
    left = len(qs) - len(done_ids(run) & {q["example_id"] for q in qs})
    if not left:
        log(
            f"all {len(qs)} questions answered: score {run / 'submission.json'} with {SCRIPTS / 'score_egomem.py'}"
        )
        sys.exit(0)
    why = (
        ("interrupted" if STATE.get("interrupted") else "daily quota reached")
        if STOP.is_set()
        else "some questions failed"
    )
    log(
        f"{why}: {len(qs) - left}/{len(qs)} done, {left} left; run this again to resume"
    )
    sys.exit(3 if STOP.is_set() else 1)


if __name__ == "__main__":
    main()
