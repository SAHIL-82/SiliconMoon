"""Writes vectors.txt: PC INSTR READS A B, one line per instruction. A and B are the operands that
sequential execution gives it. The handler at 0 uses registers of its own, and is not checked."""
import random
from pathlib import Path

MASK = 0xFFFFFFFF
OPS = {
    "add": (0x00, 0, lambda a, b: a + b), "sub": (0x20, 0, lambda a, b: a - b), "xor": (0x00, 4, lambda a, b: a ^ b),
    "divu": (0x01, 5, lambda a, b: a // b if b else MASK), "remu": (0x01, 7, lambda a, b: a % b if b else a),
}  # fmt: skip


def encode(op, rd, rs1, rs2):
    funct7, funct3, _ = OPS[op]
    return funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | 0x33


rng = random.Random(56)
handler = [encode("sub", 28, 28, 29), encode("xor", 29, 28, 30), encode("divu", 30, 28, 29), 0x30200073]
lines = [f"{4 * i:08x} {word:08x} 0 {0:08x} {0:08x}" for i, word in enumerate(handler)]

regs = [0] * 32
last = 1
for i in range(400):
    if i == 0:  # all registers are zero, and x / 0 is the only way to get anything else
        op, rd, rs1, rs2 = "divu", 1, 2, 3
    elif i < 8:
        op, rd, rs1, rs2 = rng.choice(["add", "sub"]), i % 7 + 1, last, rng.randint(1, 7)
    else:
        op = rng.choice(["add", "sub", "xor", "divu", "divu", "remu"])
        rs1, rs2 = rng.sample(range(1, 8), 2)
        rs1 = last if rng.random() < 0.5 else rs1  # depends on the instruction before
        rd = rs1 if rng.random() < 0.4 else rng.randint(1, 7)
    a, b = regs[rs1], regs[rs2]
    lines.append(f"{0x88 + 4 * i:08x} {encode(op, rd, rs1, rs2):08x} 1 {a:08x} {b:08x}")
    regs[rd] = OPS[op][2](a, b) & MASK
    last = rd
Path(__file__).with_name("vectors.txt").write_text("\n".join(lines) + "\n")
