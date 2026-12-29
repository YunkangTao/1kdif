"""Check that a replacement checkpoint uses the published Y34 sampler."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def embedded(name):
    page = (ROOT.parent / "neural.html").read_text(encoding="utf-8")
    tag = f'<script id="js-{Path(name).stem}">\n'
    return page.split(tag, 1)[1].split("</script>", 1)[0].encode()


def verify(checkpoint):
    spec = json.loads((ROOT / "architecture.json").read_text())
    for name, digest in spec["sha256"].items():
        content = embedded(name) if name.endswith(".js") else (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Frozen architecture file changed: {name}")

    # Use the same import path as the browser. The checkpoint is data only.
    import subprocess

    js = embedded("web/neural.js").decode()
    path = Path(checkpoint)
    raw = (path.read_text("utf-8-sig").strip().encode("ascii")
           if path.suffix.lower() == ".txt" else path.read_bytes())
    if len(raw) != spec["bytes"]:
        raise ValueError("Expected a 1,024-byte binary or text checkpoint")
    if max(raw) <= 63:
        raw = bytes(spec["alphabet"].encode("ascii")[i] for i in raw)
    if not raw.startswith(spec["format"].encode()) or any(
        c not in spec["alphabet"].encode("ascii") for c in raw
    ):
        raise ValueError("Expected Y34 symbols")
    test = """
const text = require("fs").readFileSync(0,"ascii");
const {models} = createSampler(text);
if (models.length !== 10) throw Error("Invalid class records");
"""
    subprocess.run(["node", "-e", js + test], input=raw, check=True)
    print("Y34 sampler verified. Ten classes, 1,024 bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights", nargs="?", type=Path, default=ROOT.parent / "weights.txt"
    )
    verify(parser.parse_args().weights)
