#!/usr/bin/env python3
"""Run the authors' DirectMe UCS-Bench evaluation, directme/eval/eval_ucsbench.py, on one shard.

That script builds each video's scene graph with the authors' perception settings (Objects365
vocabulary capped at 300 classes, YOLO-World, SAM2, DA3) and then answers its questions with
Qwen3-VL. This driver runs it in two phases so the perception models and the 8B VLM are never on
the GPU together:

    o365_driver.py build <eval_ucsbench.py args>   build graphs only (no VLM loaded)
    o365_driver.py eval  <eval_ucsbench.py args>   answer questions from the built graphs

The upstream source is loaded unmodified except for two edits, each asserted to match exactly once:
  1. drop `os.environ["CUDA_VISIBLE_DEVICES"] = "2"` (a pod has one GPU, index 0);
  2. the CLIP checkpoint path hard-coded in main() -> $CLIP_PATH.
Everything else is wrapping, which leaves the evaluation logic alone:
  - each graph gets a .complete marker, so a pod killed mid-video rebuilds that video instead of
    loading the partial scene_graph.json the engine saves after every chunk;
  - build_directme reuses one Qwen3-VL generator for all videos (upstream reloads 8B per video);
  - in the build phase build_directme/run_batch are stubbed, so main() only builds graphs;
  - in the eval phase every video must already have a complete graph; upstream would silently
    drop a video whose graph fails, shrinking the denominator;
  - scene_graph._semantic_compatible is memoised. It is a pure function of two label strings,
    and SceneGraph._find_match calls it for every (detection, node) pair, running four regexes
    each time; with the Objects365 vocabulary graphs reach thousands of nodes, so this dominated
    graph building. Benchmarked on a 4,561-node graph (400 sampled detections): 16.1 -> 1.9 ms
    per detection, identical matches;
  - the two per-detection colour functions composed.py calls (HSV histogram, dominant colour)
    are replaced by fast_color.py's bit-identical versions (29% of build time in a profile of
    video 6b70f1de; 33.7 -> 7.9 ms per detection; verified on 1,620 masks by
    verify_fast_color.py). As a guard, the first $O365_COLOR_CHECKS (default 200) detections
    of every video are also run through the upstream functions, and any difference fails it;
  - the DA3 giant model is loaded once per process instead of once per video (~47 s each in the
    profile). DepthAnything3Adapter.infer runs it under eval() + inference_mode, and DA3's
    inference() keeps no state between calls besides the cached device, so every video sees the
    same weights and the same computation. YOLO-World and SAM2 are still built per video as
    upstream does (their predictors carry state between calls).
"""

from __future__ import annotations

import collections
import functools
import os
import shutil
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

PHASE = sys.argv.pop(1)
assert PHASE in ("build", "eval"), PHASE
REPO = Path(os.environ.get("UCS_REPO", "/pvc/UCS-Bench"))
SCRIPT = REPO / "directme/eval/eval_ucsbench.py"
CLIP_PATH = os.environ["CLIP_PATH"]

src = SCRIPT.read_text(encoding="utf-8")
EDITS = [
    ('os.environ["CUDA_VISIBLE_DEVICES"] = "2"', "pass"),
    (
        '"/data/ywang/my_projects/VideoUnderstanding/Directme/ckpts/clip-vit-base-patch32"',
        repr(CLIP_PATH),
    ),
]
for old, new in EDITS:
    n = src.count(old)
    assert n == 1, f"expected exactly one {old!r} in {SCRIPT}, found {n}"
    src = src.replace(old, new)

import directme.mapping.scene_graph as _sg  # noqa: E402

_sg._semantic_compatible = functools.lru_cache(maxsize=None)(_sg._semantic_compatible)

import directme.perception.adapters.composed as _composed  # noqa: E402
import directme.perception.color_attributes as _ca  # noqa: E402
import fast_color  # noqa: E402  (beside this script in /scripts)

assert _composed.hsv_histogram_from_image_mask is _ca.hsv_histogram_from_image_mask
assert _composed.dominant_hsv_color is _ca.dominant_hsv_color
COLOR_CHECKS = int(os.environ.get("O365_COLOR_CHECKS", "200"))
_color_checked = [0]  # detections checked against upstream in the current video


def _check(name, fast, ref):
    key = (lambda x: [v.hex() for v in x]) if isinstance(fast, list) else (lambda x: x)
    if key(fast) != key(ref):
        raise RuntimeError(
            f"fast_color.{name} differs from upstream: {fast!r} vs {ref!r}"
        )


def _hist(image, mask, *a, **kw):
    out = fast_color.hsv_histogram_from_image_mask(image, mask, *a, **kw)
    if _color_checked[0] < COLOR_CHECKS:
        _check(
            "hsv_histogram_from_image_mask",
            out,
            _ca.hsv_histogram_from_image_mask(image, mask, *a, **kw),
        )
    return out


def _dominant(image, mask, *a, **kw):
    out = fast_color.dominant_hsv_color(image, mask, *a, **kw)
    if _color_checked[0] < COLOR_CHECKS:
        _check("dominant_hsv_color", out, _ca.dominant_hsv_color(image, mask, *a, **kw))
        _color_checked[0] += 1
    return out


_composed.hsv_histogram_from_image_mask = _hist
_composed.dominant_hsv_color = _dominant

import depth_anything_3.api as _da3api  # noqa: E402

_da3_from_pretrained = _da3api.DepthAnything3.from_pretrained  # bound to the class
_da3_models: dict = {}


def _cached_from_pretrained(*a, **kw):
    key = (a, tuple(sorted(kw.items())))
    if key not in _da3_models:
        _da3_models[key] = _da3_from_pretrained(*a, **kw)
    return _da3_models[key]


_da3api.DepthAnything3.from_pretrained = staticmethod(_cached_from_pretrained)

mod: Any = types.ModuleType("eval_ucsbench")  # Any: we set its functions below
mod.__file__ = str(SCRIPT)
sys.modules["eval_ucsbench"] = mod
exec(compile(src, str(SCRIPT), "exec"), mod.__dict__)


def log(msg: str) -> None:
    print(f"[o365 {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


class StackSampler(threading.Thread):
    """Samples the main thread's Python stack every `interval` s (py-spy cannot attach in our pods:
    ptrace is blocked). Counts, per function, samples where it is on the stack (cumulative) and
    where it is the innermost Python frame (self). Output-neutral; overhead is one stack walk per
    sample."""

    def __init__(self, interval: float = 0.05):
        super().__init__(daemon=True)
        self.interval = interval
        main_id = threading.main_thread().ident
        assert main_id is not None  # None only for a thread not yet started
        self.main_id = main_id
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.cum: collections.Counter = collections.Counter()
        self.own: collections.Counter = collections.Counter()

    def run(self) -> None:
        last_dump = time.time()
        while True:
            time.sleep(self.interval)
            if time.time() - last_dump > 120:  # live view of the video being built
                Path("/tmp/o365_profile_live.txt").write_text(self.report() + "\n")
                last_dump = time.time()
            frame = sys._current_frames().get(self.main_id)
            if frame is None:
                continue
            seen = set()
            leaf = True
            while frame is not None:
                code = frame.f_code
                key = f"{code.co_name} ({Path(code.co_filename).name}:{code.co_firstlineno})"
                if leaf:
                    self.own[f"{key} @{frame.f_lineno}"] += 1
                    leaf = False
                if key not in seen:
                    self.cum[key] += 1
                    seen.add(key)
                frame = frame.f_back
            self.n += 1

    def report(self, top: int = 25) -> str:
        n = max(self.n, 1)
        lines = [f"{self.n} samples every {self.interval}s", "-- cumulative --"]
        lines += [f"{100 * c / n:5.1f}%  {k}" for k, c in self.cum.most_common(top)]
        lines += ["-- self (innermost Python frame, line) --"]
        lines += [f"{100 * c / n:5.1f}%  {k}" for k, c in self.own.most_common(top)]
        return "\n".join(lines)


SAMPLER = StackSampler()
SAMPLER.start()


_orig_build = mod.build_graph_from_perception_for_uid


def build_graph(args, video_uid):
    import torch

    work = Path(args.perception_work_root) / video_uid
    marker = work / ".complete"
    if marker.exists():
        return _orig_build(args, video_uid)  # loads the cached scene_graph.json
    if PHASE == "eval":
        raise RuntimeError(f"no complete graph for {video_uid}")
    shutil.rmtree(work / "directme_mapping_run", ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    SAMPLER.reset()
    _color_checked[0] = 0
    t0 = time.time()
    try:
        out = _orig_build(args, video_uid)
    except Exception as exc:
        log(f"BUILD FAILED {video_uid}: {type(exc).__name__}: {exc}")
        (work / "FAILED").write_text(f"{type(exc).__name__}: {exc}\n")
        raise
    graph, _ = out
    peak = (
        torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    )
    n_frames = len(list((Path(args.frames_root) / video_uid).glob("*.jpg")))
    dt = time.time() - t0
    log(
        f"built {video_uid}: {n_frames} frames in {dt:.0f}s ({n_frames / max(dt, 1e-9):.2f} fps), "
        f"nodes={len(graph.nodes)} edges={len(graph.edges)} peak_gpu={peak:.1f}GiB "
        f"colour_checks={_color_checked[0]}"
    )
    (work / "profile.txt").write_text(SAMPLER.report() + "\n")
    (work / "FAILED").unlink(missing_ok=True)
    marker.touch()
    return out


mod.build_graph_from_perception_for_uid = build_graph

if PHASE == "build":
    mod.build_directme = lambda **kw: None
    mod.run_batch = lambda dm, items, **kw: []
else:
    _generator: dict[str, Any] = {}
    _orig_build_directme = mod.build_directme

    def build_directme(*, graph=None, **kw):
        if "dm" not in _generator:
            _generator["dm"] = _orig_build_directme(graph=graph, **kw)
            return _generator["dm"]
        from directme.pipeline import DirectMe

        first = _generator["dm"]
        # Fresh DirectMe per video as upstream does, sharing the already-loaded generator.
        return DirectMe(
            config=type(first.config)(), graph=graph, generator=first.generator
        )

    mod.build_directme = build_directme

sys.argv[0] = str(SCRIPT)
mod.main()
