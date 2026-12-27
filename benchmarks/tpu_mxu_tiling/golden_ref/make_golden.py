"""Computes the expected outputs of the TPU benchmark without its simulator. Python 3.9+, no packages.

    python3 make_golden.py BENCHMARK_DIR > expected.json

This is a second implementation, written from the definition of the layer in exact integers. It
shares no code with sim/, so the two only agree if both are right. `pins` records which simulator
and baseline the results are for: change either and this file has to be made again by a human.
"""
import hashlib
import json
import struct
import sys
from operator import mul
from pathlib import Path

BLOCK, MASK = 64, (1 << 64) - 1


def splitmix(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def values(rng, count):
    """`count` signed bytes, eight to a draw."""
    out = bytearray()
    while len(out) < count:
        out += next(rng).to_bytes(8, "little")
    return [b - 256 if b > 127 else b for b in out[:count]]


def outputs(seqs, base, tail, d_in, d_out, seed):
    """The output bytes and the number of multiply-accumulates they take."""
    shape, inputs, weights = (splitmix((seed << 8) + i) for i in (1, 2, 3))
    tokens = 0
    for _ in range(seqs):
        a, b = next(shape), next(shape)
        tokens += (base + a % base) << min(tail, (b & -b).bit_length() - 1 if b else tail)
    x, w = values(inputs, tokens * d_in), values(weights, d_in * d_out)
    columns = [w[o::d_out] for o in range(d_out)]
    out = bytearray()
    for t in range(tokens):
        row = x[t * d_in : (t + 1) * d_in]
        out += struct.pack(f"<{d_out}i", *(sum(map(mul, row, column)) for column in columns))
    return bytes(out), tokens * d_in * d_out


def expected(spec):
    data, macs = outputs(**spec)
    size = BLOCK * spec["d_out"] * 4
    digests = [hashlib.sha256(data[i : i + size]).hexdigest() for i in range(0, len(data), size)]
    return {"spec": spec, "bytes": len(data), "block_bytes": size, "macs": macs, "digests": digests}


def main(bench):
    pinned = [bench / "bench.json", *sorted((bench / "sim").glob("*.[ch]*"))]
    workloads = {
        **json.loads((bench / "bench.json").read_text())["search"],
        **json.loads((Path(__file__).parent / "holdout.json").read_text()),
    }
    result = {
        "pins": {str(p.relative_to(bench)): hashlib.sha256(p.read_bytes()).hexdigest() for p in pinned},
        "workloads": {name: expected(spec) for name, spec in workloads.items()},
    }
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
