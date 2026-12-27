"""Reference model: RISC-V DIVU/REMU. Writes `rs1 rs2 quotient remainder` (hex) per line."""
import random

rng = random.Random(56)
corner = [(0, 0), (14, 0), (0xFFFFFFFF, 0), (0, 7), (7, 7), (6, 7), (0xFFFFFFFF, 1), (0xFFFFFFFF, 0xFFFFFFFF)]
ops = corner + [(rng.getrandbits(32), rng.getrandbits(rng.randint(1, 32))) for _ in range(40)]
for a, b in ops:
    q, r = (a // b, a % b) if b else (0xFFFFFFFF, a)
    print(f"{a:08x} {b:08x} {q:08x} {r:08x}")
