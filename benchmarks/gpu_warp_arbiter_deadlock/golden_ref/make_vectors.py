"""Reference: every memory op reaches memory exactly once. Writes `warp ops` per line."""
for warp, ops in enumerate((32, 28, 32, 24)):
    print(warp, ops)
