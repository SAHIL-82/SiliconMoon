"""Computes the expected outputs of the GPU benchmark without its simulator. Python 3.9+, no packages.

    python3 make_golden.py BENCHMARK_DIR > expected.json

This is a second implementation, written from the definition of the layer in exact integers. It
shares no code with sim/, so the two only agree if both are right. `pins` records which simulator
and baseline the results are for: change either and this file has to be made again by a human.
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

H, BLOCK, MASK = 32, 64, (1 << 64) - 1


def splitmix(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


SIGMOID = [math.floor(65536 / (1 + math.exp(8 - i / 32)) + 0.5) for i in range(513)]


def sigmoid(u):
    """`u` in units of 1/1024; the result is an exact multiple of 2**-21."""
    x = u + 8 * 1024
    if x <= 0:
        return SIGMOID[0] / 65536
    if x >= 16 * 1024:
        return SIGMOID[512] / 65536
    i, f = x >> 5, x & 31
    return (SIGMOID[i] * (32 - f) + SIGMOID[i + 1] * f) / (65536 * 32)


def table(rng, cols):
    flat = []
    for _ in range(cols * H // 8):
        q = next(rng)
        flat += [((q >> (8 * b)) & 127) - 64 for b in range(8)]
    return [flat[c * H : (c + 1) * H] for c in range(cols)]


def outputs(rows, cols, base, tail, local, seed):
    """The output bytes and the number of multiply-accumulates they take."""
    shape, entries, weights = (splitmix((seed << 8) + i) for i in (1, 2, 3))
    w, v = table(weights, cols), table(weights, cols)
    half, out, macs = cols // 2, bytearray(), 0
    for _ in range(rows):
        a, b = next(shape), next(shape)
        doublings = min(tail, (b & -b).bit_length() - 1 if b else tail)
        home, nnz = b >> 63, (base + a % base) << doublings
        macs += 2 * H * nnz
        u_sum, v_sum = [0] * H, [0] * H  # in units of 1/1024
        for _ in range(nnz):
            q = next(entries)
            side = home if (q & 255) < local else 1 - home
            col = side * half + (q >> 16) % (half // 16 if (q >> 8) & 1 else half)
            x = ((q >> 9) & 127) - 64
            u_sum = [s + x * t for s, t in zip(u_sum, w[col])]
            v_sum = [s + x * t for s, t in zip(v_sum, v[col])]
        row = [f32(f32(u / 1024 * sigmoid(u)) * (g / 1024)) for u, g in zip(u_sum, v_sum)]
        out += struct.pack(f"<{H}f", *row)
    return bytes(out), macs


def expected(spec):
    data, macs = outputs(**spec)
    size = BLOCK * H * 4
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
