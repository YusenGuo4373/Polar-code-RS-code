from __future__ import annotations

from typing import Sequence

from . import gf256


class ReedSolomonErasureCodec:
    """RS-style GF(256) erasure codec using polynomial evaluations.

    Message bytes are polynomial coefficients. Codeword bytes are evaluations at
    x=1..n. Decoding from any k known positions recovers the original message.
    """

    def __init__(self, data_symbols: int, parity_symbols: int) -> None:
        if data_symbols <= 0:
            raise ValueError("data_symbols must be positive")
        if parity_symbols < 0:
            raise ValueError("parity_symbols must be non-negative")
        if data_symbols + parity_symbols > 255:
            raise ValueError("GF(256) RS length must be <= 255")
        self.data_symbols = data_symbols
        self.parity_symbols = parity_symbols
        self.total_symbols = data_symbols + parity_symbols

    def encode(self, message: bytes) -> bytes:
        if len(message) != self.data_symbols:
            raise ValueError(
                f"message must contain exactly {self.data_symbols} bytes"
            )
        codeword = bytearray()
        for x in range(1, self.total_symbols + 1):
            y = 0
            x_power = 1
            for coeff in message:
                y ^= gf256.mul(coeff, x_power)
                x_power = gf256.mul(x_power, x)
            codeword.append(y)
        return bytes(codeword)

    def decode(self, symbols: Sequence[int | None]) -> bytes:
        if len(symbols) != self.total_symbols:
            raise ValueError(
                f"symbols must contain exactly {self.total_symbols} entries"
            )
        known = [
            (index + 1, value)
            for index, value in enumerate(symbols)
            if value is not None
        ]
        if len(known) < self.data_symbols:
            raise ValueError("not enough known symbols for erasure decoding")

        selected = known[: self.data_symbols]
        matrix = [
            [gf256.pow_(x, power) for power in range(self.data_symbols)]
            for x, _ in selected
        ]
        vector = [value for _, value in selected]
        coeffs = gf256.solve_linear_system(matrix, vector)
        return bytes(coeffs)

    def decode_errors(
        self,
        symbols: Sequence[int | None],
        *,
        max_errors: int | None = None,
    ) -> bytes:
        """Decode with known erasures and unknown symbol errors.

        This is a Berlekamp-Welch style decoder for the polynomial-evaluation
        RS code used by this class. ``None`` entries are treated as erasures.
        """

        if len(symbols) != self.total_symbols:
            raise ValueError(
                f"symbols must contain exactly {self.total_symbols} entries"
            )
        known = [
            (index + 1, int(value))
            for index, value in enumerate(symbols)
            if value is not None
        ]
        if len(known) < self.data_symbols:
            raise ValueError("not enough known symbols for decoding")
        error_limit = (len(known) - self.data_symbols) // 2
        if max_errors is not None:
            if max_errors < 0:
                raise ValueError("max_errors must be non-negative")
            error_limit = min(error_limit, int(max_errors))

        last_error: ValueError | None = None
        for errors in range(error_limit + 1):
            try:
                message = self._decode_berlekamp_welch(known, errors)
            except ValueError as exc:
                last_error = exc
                continue
            codeword = self.encode(message)
            mismatches = sum(
                codeword[x - 1] != value for x, value in known
            )
            if mismatches <= errors:
                return message
        if last_error is not None:
            raise ValueError("could not decode within error radius") from last_error
        raise ValueError("could not decode within error radius")

    def _decode_berlekamp_welch(
        self,
        known: Sequence[tuple[int, int]],
        errors: int,
    ) -> bytes:
        if errors == 0:
            symbols: list[int | None] = [None] * self.total_symbols
            for x, value in known:
                symbols[x - 1] = value
            return self.decode(symbols)

        q_degree = self.data_symbols + errors - 1
        unknown_count = q_degree + 1 + errors
        matrix: list[list[int]] = []
        vector: list[int] = []
        for x, y in known:
            row = [gf256.pow_(x, power) for power in range(q_degree + 1)]
            row.extend(
                gf256.mul(y, gf256.pow_(x, power))
                for power in range(errors)
            )
            matrix.append(row)
            vector.append(gf256.mul(y, gf256.pow_(x, errors)))

        solution = _solve_rectangular_system(matrix, vector, unknown_count)
        q_coeffs = solution[: q_degree + 1]
        locator = solution[q_degree + 1 :] + [1]
        message_coeffs = _divide_by_monic(q_coeffs, locator)
        if len(message_coeffs) > self.data_symbols:
            if any(message_coeffs[self.data_symbols :]):
                raise ValueError("decoded polynomial degree is too high")
            message_coeffs = message_coeffs[: self.data_symbols]
        message_coeffs.extend([0] * (self.data_symbols - len(message_coeffs)))
        return bytes(message_coeffs)


def _solve_rectangular_system(
    matrix: Sequence[Sequence[int]],
    vector: Sequence[int],
    unknown_count: int,
) -> list[int]:
    if len(matrix) != len(vector):
        raise ValueError("matrix and vector row counts differ")
    aug = [list(row) + [int(value)] for row, value in zip(matrix, vector)]
    if any(len(row) != unknown_count + 1 for row in aug):
        raise ValueError("matrix has inconsistent row width")

    pivot_row = 0
    pivots: list[int] = []
    for col in range(unknown_count):
        pivot = None
        for row in range(pivot_row, len(aug)):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        aug[pivot_row], aug[pivot] = aug[pivot], aug[pivot_row]
        inv_pivot = gf256.div(1, aug[pivot_row][col])
        for j in range(col, unknown_count + 1):
            aug[pivot_row][j] = gf256.mul(aug[pivot_row][j], inv_pivot)
        for row in range(len(aug)):
            if row == pivot_row:
                continue
            factor = aug[row][col]
            if factor == 0:
                continue
            for j in range(col, unknown_count + 1):
                aug[row][j] = gf256.sub(
                    aug[row][j],
                    gf256.mul(factor, aug[pivot_row][j]),
                )
        pivots.append(col)
        pivot_row += 1
        if pivot_row == len(aug):
            break

    for row in aug:
        if all(value == 0 for value in row[:unknown_count]) and row[unknown_count] != 0:
            raise ValueError("inconsistent linear system")

    solution = [0] * unknown_count
    for row, col in enumerate(pivots):
        solution[col] = aug[row][unknown_count]
    return solution


def _divide_by_monic(dividend: Sequence[int], divisor: Sequence[int]) -> list[int]:
    if not divisor or divisor[-1] != 1:
        raise ValueError("divisor must be monic")
    work = list(dividend)
    while work and work[-1] == 0:
        work.pop()
    degree_divisor = len(divisor) - 1
    if len(work) < len(divisor):
        if any(work):
            raise ValueError("division has nonzero remainder")
        return []
    quotient = [0] * (len(work) - degree_divisor)
    for degree in range(len(work) - 1, degree_divisor - 1, -1):
        factor = work[degree]
        if factor == 0:
            continue
        q_index = degree - degree_divisor
        quotient[q_index] = factor
        for j, coeff in enumerate(divisor):
            work[q_index + j] = gf256.sub(
                work[q_index + j],
                gf256.mul(factor, coeff),
            )
    if any(work[:degree_divisor]):
        raise ValueError("division has nonzero remainder")
    while quotient and quotient[-1] == 0:
        quotient.pop()
    return quotient
