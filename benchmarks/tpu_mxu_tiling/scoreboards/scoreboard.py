"""Compares one output of the simulator with the golden reference, bit for bit."""
import hashlib


def mismatches(output: bytes, expected: dict) -> list:
    """What is wrong with `output`, given its entry in expected.json. Empty if it is exactly right."""
    if len(output) != expected["bytes"]:
        return [f"{len(output)} bytes of output instead of {expected['bytes']}"]
    size = expected["block_bytes"]
    blocks = [output[i : i + size] for i in range(0, len(output), size)]
    if len(blocks) != len(expected["digests"]):
        return ["the golden reference does not cover the whole output"]
    return [
        f"rows {64 * i} to {64 * i + 63} differ"
        for i, (block, digest) in enumerate(zip(blocks, expected["digests"]))
        if hashlib.sha256(block).hexdigest() != digest
    ]
