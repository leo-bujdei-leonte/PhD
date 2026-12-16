#!/usr/bin/env python3
"""Download one benchmark's videos from Hugging Face onto the AVP PVC (run by prepare-data.yaml).

    python prepare_data.py --bench {lvbench,videomme,lvb} --data /pvc/data --dl /pvc/dl \
        --anno-dir /pvc/ActiveVideoPerception/avp/eval_anno

Sources (the videos AVP's shipped annotation files point at; see prepare_annotations.py):
  lvbench   AIWinter/LVBench             all_videos_split.zip.001-014: one *stored* zip cut into
                                         4.4 GB pieces (not a zip -s spanned archive), read here
                                         as one file without concatenating it on disk.
  videomme  lmms-lab/Video-MME           videos_chunked_01-20.zip, each holding data/<id>.mp4.
  egolife   lmms-lab/EgoLife             A1_JAKE..A6_SHURE/DAY<d>/*.mp4: the week-long EgoLife videos
                                         (32K 30-s clips, 512 GB) that EgoMemReason samples frames
                                         from. Goes on its own PVC (prepare-egolife.yaml), downloaded
                                         with --threads parallel requests.
  lvb       longvideobench/LongVideoBench (gated: HF_TOKEN must have accepted its terms)
                                         videos.tar.part.aa-be, one 162 GB tar of val + test
                                         videos. It is streamed one part at a time and only the
                                         ~750 val videos eval_lvb.json uses are written, so at most
                                         one 5 GB part sits in --dl at once.
Each step skips what is already on disk (files of the right size, chunks with a .done marker),
so a rerun after a crash resumes; except lvb, whose tar stream restarts from the first part
(already extracted videos are skipped, but the parts are downloaded again). Writes
<data>/<Bench>/.complete when done.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import BinaryIO

import requests
from huggingface_hub import HfApi, RepoFile, get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import build_hf_headers

VIDEO_EXT = (".mp4", ".mkv", ".webm", ".avi", ".mov")
FLUSH_EVERY = 256 << 20


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class FlushingWriter:
    """File writer that fsyncs and drops its pages from the page cache every 256 MB.

    Writing at ~150 MB/s to CephFS piled up dirty page cache, which counts against the pod's
    memory limit: hf_hub_download and plain copies were OOM-killed at 8 and 12 Gi (2026-12-06).
    """

    def __init__(self, path: Path, mode: str = "wb"):
        self.f = open(path, mode)
        self.pending = 0

    def write(self, b) -> int:
        n = self.f.write(b)
        self.pending += n
        if self.pending >= FLUSH_EVERY:
            self.flush_drop()
        return n

    def flush_drop(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())
        if sys.platform == "linux":  # not on Windows or macOS
            os.posix_fadvise(self.f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.pending = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush_drop()
        self.f.close()


def download(
    repo: str,
    filename: str,
    dl: Path,
    attempts: int = 8,
    size: int | None = None,
    quiet: bool = False,
) -> Path:
    """Stream one file of a dataset repo to dl/filename, resuming a partial download."""
    t = time.time()
    url = hf_hub_url(repo, filename, repo_type="dataset")
    size = size or get_hf_file_metadata(url).size
    dest = dl / filename
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".incomplete")
    for attempt in range(attempts):
        pos = tmp.stat().st_size if tmp.exists() else 0
        headers = build_hf_headers()
        if pos:
            headers["Range"] = f"bytes={pos}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                r.raise_for_status()
                with FlushingWriter(tmp, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            if tmp.stat().st_size == size:
                break
        except (requests.RequestException, OSError) as e:
            log(
                f"{filename}: attempt {attempt + 1} failed at {pos / 1e9:.1f} GB: {e!r}"
            )
            time.sleep(min(60, 5 * 2**attempt))
    if not tmp.exists() or tmp.stat().st_size != size:
        raise IOError(f"could not download {filename}")
    os.replace(tmp, dest)
    if not quiet:
        log(f"downloaded {filename} ({size / 1e9:.1f} GB, {time.time() - t:.0f}s)")
    return dest


def copy_member(src, dest: Path, size: int) -> None:
    """Write a file atomically (tmp + rename), so a killed job never leaves a truncated video."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with FlushingWriter(tmp) as f:
        shutil.copyfileobj(src, f, 16 << 20)
    if tmp.stat().st_size != size:
        raise IOError(f"{dest}: wrote {tmp.stat().st_size} bytes, expected {size}")
    os.replace(tmp, dest)


def have(dest: Path, size: int) -> bool:
    return dest.exists() and dest.stat().st_size == size


class ConcatFile(io.RawIOBase):
    """Read-only seekable view of several files as one (for a zip split into pieces)."""

    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        self.sizes = [os.fstat(f.fileno()).st_size for f in self.files]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.total = sum(self.sizes)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.total + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.total:
            return 0
        i = max(k for k, s in enumerate(self.starts) if s <= self.pos)
        f = self.files[i]
        f.seek(self.pos - self.starts[i])
        n = f.readinto(
            memoryview(b)[: min(len(b), self.sizes[i] - (self.pos - self.starts[i]))]
        )
        self.pos += n
        return n

    def close(self):
        for f in self.files:
            f.close()
        super().close()


class PartStream(io.RawIOBase):
    """Sequential stream over parts that are downloaded on demand and deleted once read."""

    def __init__(self, repo: str, parts: list[str], dl: Path):
        self.repo, self.parts, self.dl = repo, list(parts), dl
        self.cur: BinaryIO | None = None
        self.cur_path: Path | None = None

    def readable(self):
        return True

    def _next(self) -> bool:
        if self.cur and self.cur_path:
            self.cur.close()
            self.cur_path.unlink()
            self.cur = None
        if not self.parts:
            return False
        self.cur_path = download(self.repo, self.parts.pop(0), self.dl)
        self.cur = open(self.cur_path, "rb")
        return True

    def readinto(self, b):
        while True:
            if self.cur is None and not self._next():
                return 0
            assert self.cur is not None  # _next() opened the next part
            n = self.cur.readinto(b)
            if n:
                return n
            if not self._next():
                return 0

    def close(self):
        # tarfile stops at the end-of-archive blocks, before EOF of the last part.
        if self.cur and self.cur_path:
            self.cur.close()
            self.cur_path.unlink()
            self.cur = None
        if self.parts:
            log(f"warning: tar ended before parts {self.parts}")
        super().close()


def needed_basenames(anno_dir: Path, ann_file: str) -> set[str]:
    return {
        os.path.basename(s["path"])
        for s in json.load(open(anno_dir / ann_file))
        if s.get("path")
    }


def lvbench(data: Path, dl: Path, anno_dir: Path) -> None:
    repo = "AIWinter/LVBench"
    out = data / "LVBench"
    parts = sorted(
        f
        for f in HfApi().list_repo_files(repo, repo_type="dataset")
        if f.startswith("all_videos_split.zip.")
    )
    log(f"{repo}: {len(parts)} parts")
    paths = [download(repo, p, dl / "LVBench") for p in parts]
    need = needed_basenames(anno_dir, "eval_lvbench.json")
    with zipfile.ZipFile(io.BufferedReader(ConcatFile(paths), 16 << 20)) as z:
        members = [
            m
            for m in z.infolist()
            if not m.is_dir() and m.filename.lower().endswith(VIDEO_EXT)
        ]
        log(f"zip holds {len(members)} videos; annotation uses {len(need)}")
        for m in members:
            dest = out / m.filename
            if have(dest, m.file_size):
                continue
            with z.open(m) as src:
                copy_member(src, dest, m.file_size)
    got = {p.name for p in out.rglob("*") if p.suffix.lower() in VIDEO_EXT}
    missing = need - got
    log(
        f"{len(got)} videos in {out}; {len(missing)} used by the annotation are missing {sorted(missing)[:10]}"
    )
    shutil.rmtree(
        dl / "LVBench", ignore_errors=True
    )  # the parts, and hf_hub_download leftovers


def videomme(data: Path, dl: Path, anno_dir: Path) -> None:
    repo = "lmms-lab/Video-MME"
    out = data / "VideoMME"
    chunks = sorted(
        f
        for f in HfApi().list_repo_files(repo, repo_type="dataset")
        if f.startswith("videos_chunked_") and f.endswith(".zip")
    )
    log(f"{repo}: {len(chunks)} chunks")
    (dl / "VideoMME").mkdir(parents=True, exist_ok=True)
    for c in chunks:
        done = dl / "VideoMME" / (c + ".done")
        if done.exists():
            continue
        p = download(repo, c, dl / "VideoMME")
        with zipfile.ZipFile(p) as z:
            for m in z.infolist():
                if m.is_dir() or not m.filename.lower().endswith(VIDEO_EXT):
                    continue
                dest = out / m.filename
                if not have(dest, m.file_size):
                    with z.open(m) as src:
                        copy_member(src, dest, m.file_size)
        p.unlink()
        done.touch()
        log(f"extracted {c}")
    shutil.rmtree(dl / "VideoMME", ignore_errors=True)
    got = {p.stem for p in out.rglob("*") if p.suffix.lower() in VIDEO_EXT}
    need = {s["videoID"] for s in json.load(open(anno_dir / "eval_videomme.json"))}
    log(
        f"{len(got)} videos in {out}; {len(need - got)} used by the annotation are missing {sorted(need - got)[:10]}"
    )


def lvb(data: Path, dl: Path, anno_dir: Path) -> None:
    repo = "longvideobench/LongVideoBench"
    out = data / "LongVideoBench"
    parts = sorted(
        f
        for f in HfApi().list_repo_files(repo, repo_type="dataset")
        if f.startswith("videos.tar.part.")
    )
    need = needed_basenames(anno_dir, "eval_lvb.json")
    log(
        f"{repo}: {len(parts)} parts; keeping the {len(need)} videos eval_lvb.json uses"
    )
    (dl / "LongVideoBench").mkdir(parents=True, exist_ok=True)
    kept = 0
    stream = io.BufferedReader(PartStream(repo, parts, dl / "LongVideoBench"), 16 << 20)
    with stream, tarfile.open(fileobj=stream, mode="r|") as t:
        for m in t:
            if not m.isfile() or os.path.basename(m.name) not in need:
                continue
            dest = out / "videos" / os.path.basename(m.name)
            if not have(dest, m.size):
                copy_member(t.extractfile(m), dest, m.size)
            kept += 1
            if kept % 100 == 0:
                log(f"{kept} videos kept")
    got = {p.name for p in out.rglob("*") if p.suffix.lower() in VIDEO_EXT}
    log(
        f"{len(got)} videos in {out}; {len(need - got)} used by the annotation are missing {sorted(need - got)[:10]}"
    )


def egolife(data: Path, dl: Path, anno_dir: Path, threads: int = 16) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    repo = "lmms-lab/EgoLife"
    out = data / "EgoLife"
    api = HfApi()
    files = []
    for ident in (
        "A1_JAKE",
        "A2_ALICE",
        "A3_TASHA",
        "A4_LUCIA",
        "A5_KATRINA",
        "A6_SHURE",
    ):
        files += [
            (f.path, f.size)
            for f in api.list_repo_tree(
                repo, path_in_repo=ident, repo_type="dataset", recursive=True
            )
            if isinstance(f, RepoFile) and f.size and f.path.lower().endswith(".mp4")
        ]
    todo = [(p, s) for p, s in files if not have(out / p, s)]
    log(
        f"{repo}: {len(files)} clips, {sum(s for _, s in files) / 1e9:.0f} GB; {len(todo)} to download"
    )
    done, nbytes, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(download, repo, p, out, 8, s, True): (p, s) for p, s in todo}
        for f in as_completed(futs):
            f.result()  # a file that failed 8 attempts stops the job; rerunning resumes
            done += 1
            nbytes += futs[f][1]
            if done % 500 == 0 or done == len(todo):
                log(
                    f"{done}/{len(todo)} clips, {nbytes / 1e9:.0f} GB, {nbytes / 1e6 / (time.time() - t0):.0f} MB/s"
                )
    missing = [p for p, s in files if not have(out / p, s)]
    log(
        f"{len(files) - len(missing)}/{len(files)} clips on disk; missing {missing[:5]}"
    )
    if missing:
        raise IOError(f"{len(missing)} clips missing")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--bench", required=True, choices=["lvbench", "videomme", "lvb", "egolife"]
    )
    ap.add_argument(
        "--threads", type=int, default=16, help="egolife: parallel downloads"
    )
    ap.add_argument("--data", default="/pvc/data", type=Path)
    ap.add_argument("--dl", default="/pvc/dl", type=Path)
    ap.add_argument("--anno-dir", required=True, type=Path)
    a = ap.parse_args()
    dirname = {
        "lvbench": "LVBench",
        "videomme": "VideoMME",
        "lvb": "LongVideoBench",
        "egolife": "EgoLife",
    }[a.bench]
    marker = a.data / dirname / ".complete"
    if marker.exists():
        log(f"{marker} exists; nothing to do")
        return
    (a.data / dirname).mkdir(parents=True, exist_ok=True)
    if a.bench == "egolife":
        egolife(a.data, a.dl, a.anno_dir, a.threads)
    else:
        {"lvbench": lvbench, "videomme": videomme, "lvb": lvb}[a.bench](
            a.data, a.dl, a.anno_dir
        )
    marker.touch()
    log("done")


if __name__ == "__main__":
    main()
