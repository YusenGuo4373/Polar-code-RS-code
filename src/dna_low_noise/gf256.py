from __future__ import annotations


PRIMITIVE_POLY = 0x11D


EXP = [0] * 512
LOG = [0] * 256


def _build_tables() -> None:
    x = 1
    for i in range(255):
        EXP[i] = x
        LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= PRIMITIVE_POLY
    for i in range(255, 512):
        EXP[i] = EXP[i - 255]


_build_tables()


def add(a: int, b: int) -> int:
    return a ^ b


def sub(a: int, b: int) -> int:
    return a ^ b


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % 255]


def pow_(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * power) % 255]


def solve_linear_system(matrix: list[list[int]], vector: list[int]) -> list[int]:
    n = len(matrix)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = None
        for row in range(col, n):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            raise ValueError("singular matrix in GF(256)")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        inv_pivot = div(1, aug[col][col])
        for j in range(col, n + 1):
            aug[col][j] = mul(aug[col][j], inv_pivot)

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0:
                continue
            for j in range(col, n + 1):
                aug[row][j] = sub(aug[row][j], mul(factor, aug[col][j]))

    return [aug[i][n] for i in range(n)]

