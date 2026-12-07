# AVP with an open-source backbone (Qwen3-VL-8B)

Evaluation of [Active Video Perception](https://github.com/SalesforceAIResearch/ActiveVideoPerception)
(AVP, commit `a2b6f28`) on the EIDF GPU cluster, with **Qwen/Qwen3-VL-8B-Instruct** served
locally by vLLM 0.11.0 in place of Gemini. AVP's code, prompts and scoring are unchanged; only the
model transport is swapped. Every result below is a run from 2026-12-06/07. Each run's
`summary.json` is in `/pvc/runs/<run>/` on the PVC `s2992811-avp` (baselines:
`baseline-{low512,med128}-{lvbench,videomme}`; AVP: `Qwen3-VL-8B-Instruct-{lvbench,videomme}`).

## Results

Multiple-choice accuracy (%), all questions of each benchmark. Video-MME is without subtitles.

| Method (Qwen3-VL-8B-Instruct)                      | LVBench (1,549) | Video-MME (2,700) | short | medium | long |
|----------------------------------------------------|:---------------:|:-----------------:|:-----:|:------:|:----:|
| Single call, 512 uniform frames, low res           | **49.52**       | **70.96**         | 80.3  | **71.9** | **60.7** |
| Single call, 128 uniform frames, medium res        | 46.87           | 69.04             | **81.6** | 67.6 | 58.0 |
| AVP (R_max = 3, τ_conf = 0.7)                      | 45.51           | 64.04             | 71.0  | 66.4   | 54.7 |

All runs had 0 errors and answered every question.

The baselines use the same server, the same frame sampler and the same sampling parameters as AVP,
so the only difference is AVP's plan-observe-reflect loop. 512 low-res frames (~33K video tokens)
is the largest single view AVP itself takes (`max_frame_low = 512`), so the baselines see as much
video per call as any one AVP call.

**With this backbone, AVP is below a single call on uniform frames on both benchmarks:** 4.0
points under the 512-frame baseline on LVBench and 6.9 under it on Video-MME. The largest gap is on
Video-MME's short videos (9.3 points). AVP is ahead only on LVBench's summarization (+14.5) and
temporal grounding (+12.3), small groups of 55 and 65 questions. The 512-frame baseline's
Video-MME score (70.96) is close to the 71.4 that benchmark aggregators list for
Qwen3-VL-8B-Instruct (subtitle setting not confirmed). So the frame pipeline and server do not
seem to be holding the model back.

Untested explanations:
- One 8B model plays AVP's planner, observer, reflector and synthesizer. AVP's prompts were
  written for Gemini.
- AVP stops after round 1 for 77% of Video-MME questions. Its video calls average 273 frames
  there, against the baseline's 512.

### By task

**LVBench**

| Task | n | 512 low | 128 medium | AVP |
|---|--:|--:|--:|--:|
| key information retrieval | 196 | 48.5 | 53.1 | 54.1 |
| temporal grounding | 65 | 40.0 | 46.2 | 52.3 |
| summarization | 55 | 34.5 | 23.6 | 49.1 |
| entity recognition | 560 | 52.0 | 46.8 | 44.1 |
| event understanding | 526 | 50.4 | 47.9 | 44.1 |
| reasoning | 147 | 48.3 | 44.2 | 40.1 |

**Video-MME**

| Task | n | 512 low | 128 medium | AVP |
|---|--:|--:|--:|--:|
| Information Synopsis | 323 | 83.6 | 81.7 | 79.0 |
| Spatial Reasoning | 56 | 80.4 | 78.6 | 76.8 |
| Attribute Perception | 222 | 82.9 | 80.2 | 74.3 |
| OCR Problems | 139 | 76.3 | 79.9 | 73.4 |
| Object Recognition | 354 | 76.6 | 73.7 | 70.3 |
| Temporal Perception | 55 | 76.4 | 81.8 | 67.3 |
| Spatial Perception | 54 | 72.2 | 72.2 | 63.0 |
| Action Recognition | 313 | 69.6 | 70.6 | 61.3 |
| Object Reasoning | 454 | 70.5 | 66.3 | 61.0 |
| Action Reasoning | 285 | 61.4 | 60.7 | 55.4 |
| Temporal Reasoning | 177 | 61.6 | 53.7 | 49.7 |
| Counting Problem | 268 | 51.1 | 49.3 | 48.1 |

### How AVP spent its calls

| | LVBench | Video-MME |
|---|--:|--:|
| Questions answered after 1 / 2 / 3 rounds | 837 / 108 / 604 | 2071 / 109 / 520 |
| Model calls per question | 5.55 | 4.28 |
| Video calls (mean frames, mean prompt tokens) | 2,865 (457, 32.0K) | 3,849 (273, 19.7K) |
| Video tokens per question: AVP / 512-frame baseline | 59.2K / 33.5K | 28.1K / 33.3K |
| Outputs cut at 4,096 tokens | 21 of 8,595 | 33 of 11,547 |

A second or third round runs when the reflector's confidence is below τ_conf = 0.7. Rounds 2 and 3
were used on 46% of LVBench questions and 23% of Video-MME questions.

## Differences from the paper's setup

- **Backbone:** Qwen3-VL-8B-Instruct in place of Gemini, with its recommended sampling
  (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5) and a per-call seed.
- **Frame caps:** `max_frame_low/medium/high` = 512 / 128 / 32, a quarter of the README's Gemini
  config (2048 / 512 / 128), to fit a 49K-token context.
- **Video tokens:** each call is capped at 36K video tokens. Low res ≤ 128K px per frame (~60
  tokens) and medium ≤ 512K px (~240 tokens), close to Gemini 2.5's 66 / 258 tokens per frame.
- **Frame choice:** frames are decoded from the original video, never from `ffmpeg -c copy`
  clips. Qwen3-VL's per-frame timestamps are absolute times in the original video, which AVP's
  prompts expect. Bins at least 2 s wide use the keyframe nearest their centre, which makes
  hour-long scans 2.5–12× faster; the model is still told each frame's exact time.

The paper's numbers are with Gemini, so they are not comparable to these.

## EgoMemReason

[EgoMemReason](https://arxiv.org/abs/2605.09874) has 500 multiple-choice questions, each asked
at a query time t_q during one of six EgoLife participants' week of egocentric video (about 44 h
each). The answer key is private, so predictions were scored on the benchmark's leaderboard
Space (Score tab, 2026-12-07; it stores nothing and posts nothing to the leaderboard).

Accuracy (%). Runs from 2026-12-07; submissions and scores are in
[`results/egomem/`](results/egomem).

| Qwen3-VL-8B-Instruct | Overall | Cum. state tracking | Temporal counting | Event ordering | Event linking | Spatial pref. | Activity pattern |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| *n* | 500 | 100 | 100 | 100 | 100 | 50 | 50 |
| Single call, 256 uniform frames | **32.4** | 31.0 | **31.0** | **38.0** | **25.0** | **34.0** | **40.0** |
| Single call, 1024 uniform frames | 28.8 | 28.0 | 30.0 | 33.0 | 22.0 | 24.0 | 38.0 |
| AVP (authors' port) | 23.8 | **34.0** | 18.0 | 28.0 | 18.0 | 18.0 | 24.0 |

The paper's numbers (overall): random 16.8, Qwen-3-VL-8B 29.6 (256 frames), 28.3 at 1024 frames
(Table 4), AVP with Gemini-3-Flash 34.0, Gemini-3-Flash 39.6.

- **The baselines reproduce the paper:** 32.4 vs 29.6 at 256 frames and 28.8 vs 28.3 at 1024. With
  500 questions one standard error is about 2 points, so both are within about 1.4 standard errors.
  As in the paper, 1024 frames score lower than 256.
- **AVP with Qwen3-VL-8B is 8.6 points below the 256-frame single call**, and 7.0 above random.
  It is ahead only on cumulative state tracking (+3). On temporal counting, event linking and
  spatial preference (18.0 each) it is close to the overall random baseline of 16.8.
- **Why, as far as the traces show:** the observer reported no key evidence in 648 of 1,246
  observations. In 557 of those it says the frames show nothing relevant; 91 are outputs that did
  not parse (80 hit the 4,096-token limit). The reflector's confidence averaged 0.35, so most
  questions ran all 3 rounds (41 / 172 / 287 questions ended after 1 / 2 / 3 rounds).
- **The paper shows the same direction:** its AVP (34.0) is also below a single call to its own
  backbone, Gemini-3-Flash (39.6).
- **Cost:** AVP used 8.5 model calls and 129 s per question (2.5 observations; 511 frames on
  average, median 256). The baselines need one call: ~3 s at 256 frames and ~20 s at 1024 on an
  H200 / A100-80GB.

The setup follows the paper (§4.1) and the authors' code (`Ziyang412/EgoMemReason` @ `2ea98f7`):

- **Frames:** every EgoLife 30 s clip decoded at 1 fps (the first frame at or after each whole
  second), 512×512.
- **Baseline (Qwen3-VL-8B, one call):** frames spread evenly from the start of the week to t_q.
  Each frame is a separate 352×352 image (the reference script's `max_pixels` 151,200), images
  before text. It uses the reference "direct" prompt, greedy decoding and 64 new tokens. Two
  frame counts:
  - 256: the setting behind the paper's Table 1 row, 29.6
  - 1024: the paper's default count; Table 4 reports 28.3 at 1024
- **AVP:** the authors' own AVP port (`agentic/AVP`), with every Gemini call sent to
  Qwen3-VL-8B. It uses the port's standard settings: 512 frames per observation by default, 3
  rounds, a 1024-frame budget, 384 px frames, greedy decoding, up to 4,096 new tokens per call.
  One change: the port's planner may ask for up to 1,024 frames in one observation at 256–512 px,
  which fits Gemini's 1M-token context but not Qwen3-VL's 163,840. `egomem_avp.py` clamps such
  requests to what fits (905 frames at 384 px, 548 at 512 px). This happened in 34 of 1,246
  observations. The first two of the four pods ran before the clamp existed; their 15 questions
  that overflowed the context were rerun with it.
- **Answers:** all 500 questions have a parsed answer in both baselines. In AVP one synthesizer
  output gave no letter and was submitted as A (`merge_egomem.py` fills any missing answer so).

## Not run yet

- **LongVideoBench:** gated on Hugging Face. The download job needs a read-only token stored as
  `kubectl create secret generic s2992811-hf --from-literal=token=<hf_...>`.
- **HourVideo:** the Hugging Face repo holds only annotations and question images. The videos
  are Ego4D footage, which needs an Ego4D licence and the AWS keys that come with it. AVP has no
  HourVideo annotation template, and the image-option tasks (spatial layout, navigation) do not
  fit AVP's text-only options.

## How to run

Everything is in [`k8s/`](k8s); [`k8s/eval.yaml`](k8s/eval.yaml) explains the setup.

```bash
# videos onto the PVC (one CPU job per benchmark; resumable)
sed "s/value: BENCH_NAME/value: lvbench/" PhD/avp/k8s/prepare-data.yaml | kubectl create -f -
# AVP: 4 GPU pods, each a vLLM server + 16 AVP workers; results merged into /pvc/runs/<run>/
PhD/avp/k8s/submit.sh lvbench 4
# baseline without AVP
PhD/avp/k8s/submit.sh lvbench 1 MODE=baseline RUN_NAME=baseline-low512-lvbench
# EgoMemReason: EgoLife onto its own PVC, 1-fps frames extracted, then the runs (eval-egomem.yaml)
kubectl create -f PhD/avp/k8s/pvc-egolife.yaml
kubectl create -f PhD/avp/k8s/prepare-egolife.yaml   # then extract-egolife.yaml, one job per person
PhD/avp/k8s/submit.sh egomem 2 MODE=baseline FRAMES=256
PhD/avp/k8s/submit.sh egomem 4 MODE=baseline FRAMES=1024 WORKERS=2
PhD/avp/k8s/submit.sh egomem 4 MODE=avp
python PhD/avp/k8s/scripts/score_egomem.py <run>/submission.json   # on the login node
```

| File | Role |
|---|---|
| `k8s/scripts/avp_local.py` | patches AVP's Gemini client to call the local server; frame sampling; shard runner |
| `k8s/scripts/serve_qwen3vl.py` | vLLM server that takes frames with their original-video indices |
| `k8s/scripts/baseline.py` | one call per question on uniform frames (MODE=baseline) |
| `k8s/scripts/run_avp.sh` | pod entrypoint: setup, server, workers, merge |
| `k8s/scripts/merge_results.py` | merges shards; accuracy by split and task |
| `k8s/scripts/prepare_data.py`, `prepare_annotations.py` | video download; annotation paths |
| `k8s/scripts/egolife_frames.py` | EgoLife 1-fps frame extraction and index |
| `k8s/scripts/run_egomem.sh`, `egomem_baseline.py`, `egomem_avp.py` | EgoMemReason pod entrypoint; reference-style baseline; the authors' AVP port on the local server |
| `k8s/scripts/merge_egomem.py`, `score_egomem.py` | EgoMemReason submission file; scoring on the leaderboard Space |
| `results/egomem/<run>/` | EgoMemReason `submission.json`, `summary.json` and the Space's `score.json` per run |

Run times on A100-40GB, with 4 pods per benchmark: LVBench about 1 h 40 min, Video-MME about 2 h.
EgoMemReason, per pod on an H200 or A100-80GB: 256-frame baseline about 15 min (2 pods), 1024
frames about 1 h 30 min (4 pods), AVP 45 min to 1 h 50 min (4 pods). Building the frame index
took 40 min on its own.

vLLM 0.11 leaks host memory on multimodal requests when prefix caching is on
(vllm-project/vllm#28726). Because of it, both 512-frame Video-MME baseline pods were OOM-killed
once; they resumed with no lost answers. `serve_qwen3vl.py` now runs Python's garbage collector
in the engine process every 30 s, which keeps the engine at about 6.5 GiB.

vLLM 0.11's multimodal processor cache also broke on EgoMemReason's many-image requests: the
engine's input thread died ("Expected a cached item for mm_hash") and later requests hung until
the cluster stopped the idle job. The server now runs with that cache off, which does not change
outputs, and exits if requests stop finishing for 15 min so the Job retries.
