"""Reference model: C = A * B on signed 8-bit operands.

Per tile: a line with K, K beats (column k of A, then row k of B), then C in row-major order.
"""
import random

N = 4
rng = random.Random(4)
for k in (4, 8, 4, 2, 1, 7, 3, 8):
    a = [[rng.randint(-128, 127) for _ in range(k)] for _ in range(N)]
    b = [[rng.randint(-128, 127) for _ in range(N)] for _ in range(k)]
    print(k)
    for t in range(k):
        print(*(a[i][t] for i in range(N)), *(b[t][j] for j in range(N)))
    print(*(sum(a[i][t] * b[t][j] for t in range(k)) for i in range(N) for j in range(N)))
