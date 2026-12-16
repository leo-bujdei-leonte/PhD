#!/usr/bin/env python3
"""Qwen3-VL baseline (64 uniform frames) with DirectMe's retrieval added on top.

Neither released UCS-Bench script does this. directme/eval/baselines/eval_qwen_vl.py sends only
frames; directme/eval/eval_ucsbench.py sends only what the scene graph retrieves (object text plus
the retrieved objects' keyframes). Paper Table 5's "Qwen3-VL (baseline) + Graph" reads like both
together, so this script tests that. Per question it sends, as variants:

  frames    the upstream baseline prompt and frames, unchanged (sanity check: should reproduce
            the earlier baseline's answers)
  text      the same frames + DirectMe's spatial-memory text
  text_kf   the same frames + the text + DirectMe's CLIP-reranked keyframes (up to 32)

    baseline_graph.py run   --qa_dir D --frames_dir F --directme R.json --out S.jsonl [--variants ...]
    baseline_graph.py merge OUT.json S1.jsonl [S2.jsonl ...]

What comes from where:
  - frames, resizing, model loading, decoding and answer parsing: the upstream baseline module
    eval_qwen_vl.py, imported unmodified (AutoModelForVision2Seq is aliased for transformers 5);
    the generate block is copied from its evaluate_video_ucsbench_qwen;
  - retrieval: the spatial_items DirectMe retrieved for the same question in the Objects365 run
    (/pvc/runs/o365/full/full.json: causal, top 32, 10 m), so retrieval is identical to that run.
    Distances are rounded at source (egocentric.py), so the stored items give the same text;
  - text and keyframes: eval_ucsbench.py's own build_directme_prior_text (32 items) and
    clip_rerank_keyframes (CLIP ViT-B/32, top 32), loaded with only its CUDA_VISIBLE_DEVICES line
    removed. The keyframe count is checked against the count that run recorded.
Results are appended per question, so a stopped pod resumes where it left off.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(os.environ.get("UCS_REPO", "/pvc/UCS-Bench"))
VARIANTS = ("frames", "text", "text_kf")


def log(msg: str) -> None:
    print(f"[bg {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def load_module(name: str, path: Path, edits=()):
    src = path.read_text(encoding="utf-8")
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"expected exactly one {old!r} in {path}, found {n}"
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def memory_prompt(qa, prior_text: str, n_frames: int, n_kf: int | None) -> str:
    """The baseline prompt with DirectMe's memory added. Wording for the memory is taken from
    eval_ucsbench.py's build_mc_prompt_with_prior; n_kf=None means no keyframes are sent."""
    options_text = "\n".join([f"{k}. {v}" for k, v in qa.options.items()])
    kf_intro = kf_count = ""
    if n_kf is not None:
        kf_intro = (
            "After them you will see keyframes retrieved from the video by DirectMe for the "
            "objects in the spatial memory, ordered by relevance to the question, not by time.\n"
        )
        kf_count = f", followed by {n_kf} retrieved keyframes"
    return (
        "You are an egocentric video QA assistant.\n"
        "This is a multiple-choice question answering task.\n"
        "You will see a sequence of frames sampled uniformly from the start of the video "
        f"up to the question time {qa.question_timestamp:.2f} seconds.\n"
        f"{kf_intro}"
        "You are also given DirectMe spatial memory retrieved from a 3D scene graph of the video. "
        "It contains object labels, colors, egocentric relations, distances, reachability, and "
        "natural-language spatial descriptions, relative to you at the question time.\n"
        "Use it as contextual evidence, but it may be incomplete or noisy.\n"
        "If visual evidence and spatial memory conflict, prefer visual evidence.\n\n"
        "Rules:\n"
        "- Rely on visible evidence and the spatial memory.\n"
        "- Do not hallucinate unseen objects or actions.\n"
        "- Use temporal reasoning if helpful.\n"
        "- Pay attention to egocentric relations such as left, right, front, behind, near, far, and reachable.\n"
        "- There is exactly one best answer.\n"
        "- Only output a single uppercase letter (A, B, C, ...).\n"
        "- Do not output any explanations or extra text.\n\n"
        f"DirectMe spatial memory:\n{prior_text}\n\n"
        f"Question:\n{qa.question}\n\n"
        f"Options:\n{options_text}\n\n"
        f"There are {n_frames} frames in temporal order{kf_count}.\n"
        "Only output the letter of the best option (A, B, C, ...). "
        "Note that there is only one best option."
    )


def baseline_prompt(qa, n_frames: int) -> str:
    """Byte-identical to eval_qwen_vl.py's uniform-mode prompt."""
    options_text = "\n".join([f"{k}. {v}" for k, v in qa.options.items()])
    sampling_desc = "sampled uniformly from the start of the video"
    return (
        "You are an egocentric video QA assistant.\n"
        "This is a multiple-choice question answering task based strictly on visual content.\n"
        f"You will see a sequence of frames {sampling_desc} "
        f"up to the question time {qa.question_timestamp:.2f} seconds.\n"
        "Use only the frames as evidence to answer the question.\n\n"
        "Rules:\n"
        "- Rely only on visible evidence.\n"
        "- Do not hallucinate unseen objects or actions.\n"
        "- Use temporal reasoning if helpful.\n"
        "- There is exactly one best answer.\n"
        "- Only output a single uppercase letter (A, B, C, ...).\n"
        "- Do not output any explanations or extra text.\n\n"
        "Your job is to choose the option that best matches the visual content.\n\n"
        f"Question:\n{qa.question}\n\n"
        f"Options:\n{options_text}\n\n"
        f"There are {n_frames} frames in temporal order.\n"
        "Only output the letter of the best option (A, B, C, ...). "
        "Note that there is only one best option."
    )


def keyframe_paths(spatial_items) -> list[str]:
    """eval_ucsbench.collect_keyframe_paths, on the stored spatial_items (it.node.keyframes)."""
    paths = []
    for it in spatial_items:
        for kf in it.get("keyframes") or []:
            p: str | None
            if isinstance(kf, str):
                p = kf
            elif isinstance(kf, dict):
                p = kf.get("path") or kf.get("image_path") or kf.get("frame_path")
            else:
                p = getattr(kf, "path", None) or getattr(kf, "image_path", None)
            if p and os.path.exists(p):
                paths.append(p)
    return list(dict.fromkeys(paths))


def frame_sec(path: str) -> int:
    m = re.search(r"frame_(\d+)\.jpg$", path)
    assert m, path
    return int(m.group(1)) - 1  # frame_000001 = 0 s


def run(args) -> None:
    import torch
    import transformers

    transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
    bq = load_module("eval_qwen_vl", REPO / "directme/eval/baselines/eval_qwen_vl.py")
    um = load_module(
        "eval_ucsbench",
        REPO / "directme/eval/eval_ucsbench.py",
        [('os.environ["CUDA_VISIBLE_DEVICES"] = "2"', "pass")],
    )
    variants = args.variants.split(",")
    assert set(variants) <= set(VARIANTS), variants

    done = set()
    out = Path(args.out)
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["video_uid"], r["qid"]))
    log(f"{len(done)} questions already done in {out}")

    dmres = json.load(open(args.directme))["details"]
    directme = {(d["video_uid"], d["qid"]): d for d in dmres}
    log(f"DirectMe records: {len(directme)} from {args.directme}")

    bq.set_seed()
    log(f"loading {args.model_path}")
    model = bq.AutoModelForVision2Seq.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor = bq.AutoProcessor.from_pretrained(args.model_path)
    clip_device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_processor = um.load_clip(
        os.environ["CLIP_PATH"], device=clip_device
    )

    def generate(images, text):
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": im} for im in images],
                    {"type": "text", "text": text},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = bq.process_vision_info(messages)
        inputs = processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            ids = model.generate(
                **inputs, max_new_tokens=32, do_sample=False, top_p=1.0, temperature=0.0
            )
        trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], ids)]
        resp = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return resp, int(inputs["input_ids"].shape[1])

    video2qas = bq.load_qa_items_from_dir(args.qa_dir)
    n_total = sum(len(v) for v in video2qas.values())
    log(f"{len(video2qas)} videos, {n_total} questions, variants {variants}")
    t_start, n_new = time.time(), 0
    fh = out.open("a")
    for uid, qas in video2qas.items():
        if all((um.strip_mcq_uid(uid), qa.qid) in done for qa in qas):
            continue
        frame_dir = bq.find_frame_dir(args.frames_dir, uid)
        frame_paths = bq.build_frame_paths_from_sec_map(
            bq.load_sec2path_from_index_jsonl_in_dir(
                frame_dir=frame_dir, index_name="index.jsonl", strict_exists=True
            )
        )
        qid2indices, all_indices = bq.compute_sample_indices_for_video(
            qas, 1.0, len(frame_paths), args.num_samples
        )
        cache = bq.build_frame_cache_pil_from_indexed_paths(
            frame_paths, all_indices, max_image_size=512
        )
        for qa in qas:
            key = (um.strip_mcq_uid(uid), qa.qid)
            if key in done:
                continue
            rec = directme.get(key)
            if rec is None:
                raise RuntimeError(f"no DirectMe record for {key}")
            assert rec["question"] == qa.question, key
            indices = qid2indices.get(qa.qid, [])
            frames = [cache[i] for i in indices if i in cache]
            row = {
                "video_uid": key[0],
                "qid": qa.qid,
                "qtype": qa.qtype,
                "category": qa.category,
                "subcategory": qa.subcategory,
                "gt_label": qa.answer_label,
                "question_timestamp": qa.question_timestamp,
                "n_frames": len(frames),
                "n_items": len(rec["spatial_items"]),
                "variants": {},
            }
            if not frames:  # upstream skips these (not counted); none expected
                row["skipped"] = "no frames"
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                continue
            items = rec["spatial_items"]
            prior = um.build_directme_prior_text(items, max_items=32)
            kf_imgs = []
            if "text_kf" in variants:
                paths = keyframe_paths(items)
                clip_query = (
                    qa.question
                    + "\n"
                    + "\n".join(f"{k}. {v}" for k, v in sorted(qa.options.items()))
                )
                kf_imgs = um.clip_rerank_keyframes(
                    question=clip_query,
                    keyframe_paths=paths,
                    clip_model=clip_model,
                    clip_processor=clip_processor,
                    top_k=32,
                    device=clip_device,
                )
                kf_imgs = [
                    bq.resize_image_if_needed(im, max_size=512) for im in kf_imgs
                ]
                row.update(
                    n_kf=len(kf_imgs),
                    n_kf_directme=rec.get("num_keyframes"),
                    n_kf_candidates=len(paths),
                    n_kf_candidates_future=sum(
                        frame_sec(p) > qa.question_timestamp for p in paths
                    ),
                )
            for v in variants:
                if v == "frames":
                    images, text = frames, baseline_prompt(qa, len(frames))
                elif v == "text":
                    images, text = frames, memory_prompt(qa, prior, len(frames), None)
                else:
                    images, text = (
                        frames + kf_imgs,
                        memory_prompt(qa, prior, len(frames), len(kf_imgs)),
                    )
                try:
                    resp, n_tok = generate(images, text)
                    pred = bq.parse_option_from_answer(resp)
                    row["variants"][v] = {
                        "pred": pred,
                        "ok": pred == qa.answer_label,
                        "raw": resp,
                        "n_images": len(images),
                        "n_tokens": n_tok,
                    }
                except Exception as exc:  # counted incorrect, as upstream
                    import traceback

                    traceback.print_exc()
                    row["variants"][v] = {
                        "pred": "",
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                torch.cuda.empty_cache()
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            n_new += 1
            if n_new % 25 == 0:
                rate = (time.time() - t_start) / n_new
                log(f"{len(done) + n_new}/{n_total} done, {rate:.1f} s/question")
            print(
                f"[Q] {key[1]} @ {qa.question_timestamp:.0f}s gt={qa.answer_label} "
                + " ".join(f"{v}={row['variants'][v]['pred']}" for v in variants)
                + f" kf={row.get('n_kf', '-')}",
                flush=True,
            )
    fh.close()
    log(f"finished: {n_new} new questions in {time.time() - t_start:.0f}s")


def merge(out_path: str, shard_paths: list[str]) -> None:
    rows = [json.loads(l) for p in shard_paths for l in open(p) if l.strip()]
    keys = [(r["video_uid"], r["qid"]) for r in rows]
    assert len(keys) == len(set(keys)), "duplicate questions across shards"
    variants = sorted({v for r in rows for v in r["variants"]}, key=VARIANTS.index)
    res: dict[str, Any] = {
        "questions": len(rows),
        "skipped": sum("skipped" in r for r in rows),
        "variants": {},
    }
    for v in variants:
        stats: dict[str, defaultdict[str, list[int]]] = {
            k: defaultdict(lambda: [0, 0])
            for k in ("by_qtype", "by_category", "by_subcategory")
        }
        c = t = errors = 0
        for r in rows:
            if v not in r["variants"]:
                continue
            ok = bool(r["variants"][v]["ok"])
            errors += "error" in r["variants"][v]
            c += ok
            t += 1
            for k, field in (
                ("by_qtype", "qtype"),
                ("by_category", "category"),
                ("by_subcategory", "subcategory"),
            ):
                stats[k][r[field]][0] += ok
                stats[k][r[field]][1] += 1
        res["variants"][v] = {
            "overall": {
                "correct": c,
                "total": t,
                "acc": c / t if t else 0.0,
                "errors": errors,
            },
            **{
                k: {
                    kk: {"correct": a, "total": b, "acc": a / b}
                    for kk, (a, b) in sorted(s.items())
                }
                for k, s in stats.items()
            },
        }
        print(f"[merge] {v:<8} {c}/{t} = {100 * c / max(t, 1):.2f}% (errors {errors})")
        for kk, d in res["variants"][v]["by_category"].items():
            print(
                f"[merge]     {kk:<45} {d['correct']}/{d['total']} = {100 * d['acc']:.1f}%"
            )
    res["details"] = rows
    json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
    print(f"[merge] -> {out_path}")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2], sys.argv[3:])
        sys.exit(0)
    assert sys.argv.pop(1) == "run"
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa_dir", required=True)
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--directme", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_path", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--variants", default="text,text_kf")
    run(ap.parse_args())
