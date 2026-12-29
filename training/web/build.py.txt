"""Encode vector candidates with the exact codec from the vector page."""

import subprocess
from pathlib import Path


def codec():
    page = (Path(__file__).resolve().parents[2] / "vector.html").read_text(encoding="utf-8")
    return page.split('<script id="js-codec">', 1)[1].split("</script>", 1)[0]


def encode(raw):
    script = codec() + """
const b=require('fs').readFileSync(0);
const t=Codec.encode(b);
if (!b.equals(Codec.decode(t))) throw Error('Round trip failed');
process.stdout.write(t);
"""
    payload = subprocess.run(
        ["node", "-e", script], input=raw, stdout=subprocess.PIPE, check=True
    ).stdout
    if len(payload) != 1024 or not all(33 <= n <= 126 for n in payload):
        raise ValueError("Invalid ASCII payload")
    if b"</" in payload or b"<!--" in payload:
        raise ValueError("Cannot inline this text as a raw script")
    return payload
