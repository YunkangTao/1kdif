"""Choose one candidate per class under a text budget without using the test set."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import sample
import train
from web import build

CAPACITY = 1023 * math.log2(94)


def lengths(blobs):
    # Reset the prior for each class and use the browser tables to score relative length.
    program = (
        build.codec()
        + """
const bytes = require('fs').readFileSync(0);
for (let p=0; p<bytes.length; p+=1024)
  console.log(Codec.bits(bytes.subarray(p,p+1024)));
"""
    )
    output = subprocess.run(
        ["node", "-e", program], input=b"".join(blobs), capture_output=True, check=True
    )
    return list(map(float, output.stdout.splitlines()))


def candidates(folder, source):
    rows = []
    raw = [source]
    for path in sorted(folder.glob("[0-9].json")):
        label = int(path.stem)
        for record in json.loads(path.read_text()):
            name = record["name"]
            blob = (folder / name).read_bytes()
            if len(blob) != 1024:
                raise ValueError(name)
            raw.append(blob)
            hit, risk, spread, mmd, cost = record["metrics"]
            summary = dict(
                name=name,
                accuracy=hit,
                risk=risk,
                spread=spread,
                loss=mmd,
                objective=cost,
            )
            rows.append((label, summary, blob))
    base, *bits = lengths(raw)
    groups = {}
    for (label, summary, blob), total in zip(rows, bits):
        summary.update(delta_bits=total - base)
        groups.setdefault(label, []).append((summary, blob))
    return groups, base


def choose(folder, source):
    groups, base = candidates(folder, source)
    # Group knapsack with costs rounded up to 0.01 bit. Reserve two bits and confirm by encoding.
    paths = {0: (0.0, [])}
    for label, group in sorted(groups.items()):
        prior = next(summary for summary, b in group if b == source)
        pool = {}
        for summary, b in group:
            # Combine hard-case margins, training MMD and pixel variation.
            if (
                summary["accuracy"] < prior["accuracy"] - 0.004
                or summary["spread"] < 0.96 * prior["spread"]
            ):
                continue
            if summary["loss"] > prior["loss"] + 0.012:
                continue
            obj = (
                summary["objective"]
                - prior["objective"]
                + 1.8 * max(0, 0.985 - summary["accuracy"])
            )
            bits = math.ceil(summary["delta_bits"] * 100)
            for old, (score, which) in paths.items():
                new = old + bits
                if new not in pool or score + obj < pool[new][0]:
                    pool[new] = (score + obj, which + [(label, summary, b)])
        # Discard more expensive combinations that do not improve the score.
        best = float("inf")
        paths = {}
        for used, pair in sorted(pool.items()):
            if pair[0] < best:
                best = pair[0]
                paths[used] = pair
    _, selection = min(
        (pair for b, pair in paths.items() if b / 100 + base <= CAPACITY - 2),
        key=lambda p: p[0],
    )
    weights = sample.read(source)
    stats = {}
    for label, entry, b in selection:
        weights[label] = sample.read(b)[label]
        prior = next(s for s, blob in groups[label] if blob == source)
        stats[sample.CLASSES[label]] = dict(selected=entry, base=prior)
        print(
            label,
            entry["name"],
            round(entry["accuracy"] * 100, 2),
            round(entry["loss"] - prior["loss"], 4),
            round(entry["delta_bits"], 2),
        )
    blob = train.encode(weights)
    text = build.encode(blob)
    report = dict(
        sha256=hashlib.sha256(blob).hexdigest(),
        bytes=len(blob),
        ascii_bytes=len(text),
        estimated_bits=lengths([blob])[0],
        capacity=CAPACITY,
        classes=stats,
    )
    return blob, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("refined.bin"))
    args = parser.parse_args()
    blob, report = choose(args.folder, sample.DEFAULT.read_bytes())
    args.out.write_bytes(blob)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out, report["sha256"], round(report["estimated_bits"], 2))
