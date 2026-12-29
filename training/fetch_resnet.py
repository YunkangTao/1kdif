"""Download the optional ResNet-18 training guide and verify it."""

import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import benchmark

RESNET_URL = "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/ccacbae365101b9bfa45e1f17f4acac30c2601b2/"


def get(url, path, digest):
    if path.exists():
        if benchmark.sha(path) != digest:
            raise ValueError(
                f"Existing file failed validation. Inspect {path} before retrying."
            )
        print("verified", path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, filename = tempfile.mkstemp(dir=path.parent, suffix=".part")
    tmp = Path(filename)
    try:
        with os.fdopen(fd, "wb") as dst, urlopen(url, timeout=180) as src:
            shutil.copyfileobj(src, dst, length=2**20)
        if benchmark.sha(tmp) != digest:
            raise ValueError(f"Invalid download for {path.name}")
        tmp.replace(path)
        print("downloaded and verified", path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    get(RESNET_URL + "pytorch_model.bin", benchmark.RESNET, benchmark.RESNET_HASH)
