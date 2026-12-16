#!/usr/bin/env python3
"""Put a GitHub repository (default SalesforceAIResearch/ActiveVideoPerception) at a pinned commit
into DEST (no git needed).

    python fetch_avp.py COMMIT DEST [OWNER/REPO]

Downloads GitHub's tarball of COMMIT, unpacks it beside DEST and renames it into place, writing
DEST/.commit. Does nothing if DEST/.commit already names COMMIT, so concurrent jobs are safe.
"""

import io
import os
import shutil
import sys
import tarfile
import urllib.request
import uuid

REPO = "SalesforceAIResearch/ActiveVideoPerception"


def current(dest: str) -> str:
    try:
        return open(os.path.join(dest, ".commit")).read().strip()
    except OSError:
        return ""


def main() -> None:
    commit, dest = sys.argv[1], sys.argv[2].rstrip("/")
    repo = sys.argv[3] if len(sys.argv) > 3 else REPO
    if current(dest) == commit:
        print(f"{dest} already at {commit}")
        return
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    data = urllib.request.urlopen(url, timeout=600).read()
    tmp = f"{dest}.tmp-{uuid.uuid4().hex[:8]}"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        top = t.getmembers()[0].name.split("/")[0]
        t.extractall(tmp, filter="data")
    src = os.path.join(tmp, top)
    with open(os.path.join(src, ".commit"), "w") as f:
        f.write(commit + "\n")
    if os.path.exists(dest):
        old = f"{dest}.old-{uuid.uuid4().hex[:8]}"
        os.rename(dest, old)
        shutil.rmtree(old, ignore_errors=True)
    try:
        os.rename(src, dest)
    except OSError:
        if (
            current(dest) != commit
        ):  # lost a race to another job that fetched another commit
            raise
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{repo}@{commit} -> {dest}")


if __name__ == "__main__":
    main()
