"""Read the official CIFAR-10 binary archive for training and scoring."""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "cifar-10-binary.tar.gz"
URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"


def check(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != MD5:
        raise ValueError(f"{path} does not match the official CIFAR-10 binary release")


def load(split, path=ARCHIVE):
    """Return uint8 NHWC images and labels in the original order. Reuse the local cache."""
    if split not in ("train", "test"):
        raise ValueError(split)
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".gz.part")
        urllib.request.urlretrieve(URL, part)
        check(part)
        part.replace(path)
    else:
        check(path)
    names = (
        ["test_batch"] if split == "test" else [f"data_batch_{i}" for i in range(1, 6)]
    )
    chunks = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            key = Path(member.name).stem
            if key in names and member.name == f"cifar-10-batches-bin/{key}.bin":
                buf = archive.extractfile(member).read()
                chunks[key] = np.frombuffer(buf, np.uint8).reshape(10000, 3073)
    data = np.concatenate([chunks[key] for key in names])
    y = data[:, 0].copy()
    if not np.array_equal(np.bincount(y), np.full(10, len(y) // 10)):
        raise ValueError("Unexpected label histogram")
    x = data[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    return x, y


if __name__ == "__main__":
    for name in ("train", "test"):
        images, labels = load(name)
        print(name, images.shape, images.dtype, np.bincount(labels))
