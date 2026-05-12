from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import ceil, log2, sqrt
from typing import Sequence

import numpy as np


def _check_power_of_two(n: int) -> None:
    if n <= 0 or n & (n - 1):
        raise ValueError("N must be a positive power of two")


def _validate_reliability_order(order: Sequence[int] | np.ndarray, n: int) -> np.ndarray:
    raw = np.asarray(order)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError("reliability_order_override must contain exactly N entries")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("reliability_order_override must contain integer indices")
    values = raw.astype(np.int64)
    if not np.array_equal(np.sort(values), np.arange(n, dtype=np.int64)):
        raise ValueError("reliability_order_override must be a permutation of 0..N-1")
    return values


def polar_transform(u: np.ndarray) -> np.ndarray:
    """Return u * F^{tensor n} over GF(2), with F=[[1,0],[1,1]]."""
    x = np.asarray(u, dtype=np.uint8).copy()
    n = len(x)
    _check_power_of_two(n)
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            x[start : start + step] ^= x[start + step : start + 2 * step]
        step *= 2
    return x


def balance_to_half(bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Flip one prefix so an even-length binary word is as close to half ones as possible."""
    x = np.asarray(bits, dtype=np.uint8)
    n = len(x)
    if n % 2:
        raise ValueError("balance_to_half requires an even word length")

    best_prefix = 0
    best_imbalance = abs(int(x.sum()) - n // 2)
    prefix_ones = 0
    for prefix in range(1, n + 1):
        prefix_ones += int(x[prefix - 1])
        weight = int(x.sum()) + prefix - 2 * prefix_ones
        imbalance = abs(weight - n // 2)
        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_prefix = prefix
            if best_imbalance == 0:
                break

    balanced = x.copy()
    if best_prefix:
        balanced[:best_prefix] ^= 1
    return balanced, best_prefix


def _polar_encode_node(u: np.ndarray) -> np.ndarray:
    """Recursive equivalent of polar_transform, used by the SC decoder."""
    n = len(u)
    if n == 1:
        return np.asarray(u, dtype=np.uint8).copy()
    half = n // 2
    left = _polar_encode_node(u[:half])
    right = _polar_encode_node(u[half:])
    return np.concatenate((left ^ right, right))


def bsc_bhattacharyya_order(n: int, crossover: float) -> np.ndarray:
    """Return channel indices ordered from most to least reliable for a BSC."""
    _check_power_of_two(n)
    p = min(max(float(crossover), 1e-12), 0.499999)
    z = np.array([2.0 * sqrt(p * (1.0 - p))], dtype=np.float64)
    stages = int(log2(n))
    for _ in range(stages):
        bad = 2.0 * z - z * z
        good = z * z
        z = np.ravel(np.column_stack((bad, good)))
    return np.argsort(z, kind="stable")


def _sc_decode_node(llr: np.ndarray, frozen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(llr)
    if n == 1:
        bit = 0 if frozen[0] or llr[0] >= 0 else 1
        out = np.array([bit], dtype=np.uint8)
        return out, out.copy()

    half = n // 2
    a = llr[:half]
    b = llr[half:]
    left_llr = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
    u_left, x_left = _sc_decode_node(left_llr, frozen[:half])
    right_llr = b + (1 - 2 * x_left.astype(np.int8)) * a
    u_right, x_right = _sc_decode_node(right_llr, frozen[half:])
    u = np.concatenate((u_left, u_right))
    x = np.concatenate((x_left ^ x_right, x_right))
    return u, x


def sc_decode(llr: np.ndarray, frozen: np.ndarray) -> np.ndarray:
    """Successive-cancellation decoder for the transform used here."""
    values = np.asarray(llr, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("llr must be one-dimensional")
    _check_power_of_two(len(values))
    if len(values) != len(frozen):
        raise ValueError("llr and frozen masks must have the same length")
    decoded, _ = _sc_decode_node(np.clip(values, -80.0, 80.0), frozen.astype(bool))
    return decoded


def _bit_metric(llr_value: float, bit: int) -> float:
    signed = (1 - 2 * int(bit)) * float(llr_value)
    return float(np.logaddexp(0.0, -signed))


def _sc_bit_llr(llr: np.ndarray, decisions: np.ndarray, bit_index: int) -> float:
    n = len(llr)
    if n == 1:
        return float(llr[0])

    half = n // 2
    a = llr[:half]
    b = llr[half:]
    if bit_index < half:
        left_llr = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
        return _sc_bit_llr(left_llr, decisions[:half], bit_index)

    x_left = polar_transform(decisions[:half])
    right_llr = b + (1 - 2 * x_left.astype(np.int8)) * a
    return _sc_bit_llr(right_llr, decisions[half:], bit_index - half)


def scl_decode_candidates(
    llr: np.ndarray,
    frozen: np.ndarray,
    *,
    list_size: int,
) -> list[np.ndarray]:
    """Return SCL-decoded `u` candidates sorted by path metric."""
    if list_size <= 0:
        raise ValueError("list_size must be positive")
    values = np.asarray(llr, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("llr must be one-dimensional")
    _check_power_of_two(len(values))
    if len(values) != len(frozen):
        raise ValueError("llr and frozen masks must have the same length")
    channel_llr = np.clip(values, -80.0, 80.0)
    frozen_mask = frozen.astype(bool)
    paths: list[tuple[np.ndarray, float]] = [
        (np.zeros(len(channel_llr), dtype=np.uint8), 0.0)
    ]
    for bit_index in range(len(channel_llr)):
        next_paths: list[tuple[np.ndarray, float]] = []
        for decisions, metric in paths:
            bit_llr = _sc_bit_llr(channel_llr, decisions, bit_index)
            allowed = (0,) if frozen_mask[bit_index] else (0, 1)
            for bit in allowed:
                candidate = decisions.copy()
                candidate[bit_index] = bit
                next_paths.append(
                    (
                        candidate,
                        metric + _bit_metric(bit_llr, bit),
                    )
                )
        next_paths.sort(key=lambda item: item[1])
        paths = next_paths[:list_size]
    return [u for u, _ in paths]


@dataclass(frozen=True)
class PolarBPCode:
    """GC-balanced polar code used by the reproduction scripts.

    K is the number of non-frozen polar positions. A small subset of those
    positions is reserved for balancing bits, so data_size is K-|B|.

    Supports multiple decoders: SC (default), BP, CA-SCL, SC-Flip.
    Supports multiple construction methods: Bhattacharyya (default),
    Gaussian Approximation, Tal-Vardy, and IDS Monte Carlo.
    """

    n: int
    k: int
    design_error: float = 0.01
    use_balancing: bool = True
    exact_balance_limit: int = 4096
    reliability_order_override: Sequence[int] | np.ndarray | None = None
    # CRC parameters for CA-SCL / SC-Flip decoders
    crc_poly: int | None = None
    crc_len: int = 0

    def __post_init__(self) -> None:
        _check_power_of_two(self.n)
        if not 1 <= self.k <= self.n:
            raise ValueError("k must satisfy 1 <= k <= n")
        if self.data_size <= 0:
            raise ValueError("k must exceed the number of balancing positions")
        if self.reliability_order_override is not None:
            _validate_reliability_order(self.reliability_order_override, self.n)
        if self.crc_len > 0 and self.crc_poly is None:
            raise ValueError("crc_poly must be provided when crc_len > 0")
        if self.crc_len > self.data_size:
            raise ValueError("crc_len must not exceed data_size")

    @cached_property
    def reliability_order(self) -> np.ndarray:
        if self.reliability_order_override is not None:
            return _validate_reliability_order(
                self.reliability_order_override,
                self.n,
            )
        return bsc_bhattacharyya_order(self.n, self.design_error)

    @cached_property
    def info_set(self) -> np.ndarray:
        return np.sort(self.reliability_order[: self.k])

    @cached_property
    def balance_set(self) -> np.ndarray:
        if not self.use_balancing:
            return np.array([], dtype=np.int64)
        # One more auxiliary bit than ceil(log2(N)) makes exact 50/50 balance
        # reliable for the finite lengths used in the paper figures.
        count = ceil(log2(self.n)) + 1
        reliable = self.reliability_order[: self.k]
        return np.sort(reliable[:count])

    @cached_property
    def data_set(self) -> np.ndarray:
        if len(self.balance_set) == 0:
            return self.info_set
        return np.array(
            [idx for idx in self.info_set if idx not in set(self.balance_set)],
            dtype=np.int64,
        )

    @cached_property
    def frozen_mask(self) -> np.ndarray:
        frozen = np.ones(self.n, dtype=bool)
        frozen[self.info_set] = False
        return frozen

    @cached_property
    def data_size(self) -> int:
        return self.k - (ceil(log2(self.n)) + 1 if self.use_balancing else 0)

    @cached_property
    def _balance_rows(self) -> np.ndarray:
        rows = []
        for idx in self.balance_set:
            basis = np.zeros(self.n, dtype=np.uint8)
            basis[idx] = 1
            rows.append(polar_transform(basis))
        if not rows:
            return np.zeros((0, self.n), dtype=np.uint8)
        return np.asarray(rows, dtype=np.uint8)

    def encode(self, message: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bits = np.asarray(message, dtype=np.uint8)
        if len(bits) != self.data_size:
            raise ValueError(f"message must contain {self.data_size} bits")

        u = np.zeros(self.n, dtype=np.uint8)
        u[self.data_set] = bits

        if self.use_balancing and len(self.balance_set):
            c_prime = polar_transform(u)
            coeffs = self._choose_balance_coefficients(c_prime)
            u[self.balance_set] = coeffs

        codeword = polar_transform(u)
        return codeword, u

    # ---- Decoders ----

    def decode(self, llr: np.ndarray) -> np.ndarray:
        """Standard SC decode (default)."""
        u_hat = sc_decode(np.asarray(llr, dtype=np.float64), self.frozen_mask)
        return u_hat[self.data_set]

    def decode_candidates(self, llr: np.ndarray, *, list_size: int) -> list[np.ndarray]:
        """SCL decode returning a list of data-word candidates."""
        candidates = scl_decode_candidates(
            np.asarray(llr, dtype=np.float64),
            self.frozen_mask,
            list_size=list_size,
        )
        return [u_hat[self.data_set] for u_hat in candidates]

    def decode_bp(
        self,
        llr: np.ndarray,
        *,
        max_iter: int = 50,
        early_stop: bool = True,
        damping: float | None = 0.7,
    ) -> tuple[np.ndarray, bool]:
        """BP decode returning (data_word, converged)."""
        from .polar_decoders import bp_decode

        u_hat, converged = bp_decode(
            np.asarray(llr, dtype=np.float64),
            self.frozen_mask,
            max_iter=max_iter,
            early_stop=early_stop,
            damping=damping,
        )
        return u_hat[self.data_set], converged

    def decode_ca_scl(
        self,
        llr: np.ndarray,
        *,
        list_size: int = 8,
        adaptive: bool = False,
        max_list_size: int = 32,
    ) -> tuple[np.ndarray, int]:
        """CRC-aided SCL decode returning (data_word, path_index).

        Uses the code's CRC parameters (crc_poly, crc_len).  If no CRC is
        configured, falls back to plain SCL returning the best path.
        """
        from .polar_decoders import ca_scl_decode

        u_hat, path_idx = ca_scl_decode(
            np.asarray(llr, dtype=np.float64),
            self.frozen_mask,
            list_size=list_size,
            crc_poly=self.crc_poly,
            crc_len=self.crc_len,
            adaptive=adaptive,
            max_list_size=max_list_size,
        )
        return u_hat[self.data_set], path_idx

    def decode_sc_flip(
        self,
        llr: np.ndarray,
        *,
        max_flips: int = 8,
        flip_candidates: int = 16,
    ) -> tuple[np.ndarray, int]:
        """SC-Flip decode returning (data_word, flips_used).

        Uses the code's CRC parameters for validation.  Without CRC, the
        first SC attempt is returned immediately.
        """
        from .polar_decoders import sc_flip_decode

        u_hat, flips = sc_flip_decode(
            np.asarray(llr, dtype=np.float64),
            self.frozen_mask,
            max_flips=max_flips,
            flip_candidates=flip_candidates,
            crc_poly=self.crc_poly,
            crc_len=self.crc_len,
        )
        return u_hat[self.data_set], flips

    def decode_with(
        self,
        llr: np.ndarray,
        *,
        decoder: str = "sc",
        list_size: int = 8,
        adaptive_scl: bool = False,
        max_list_size: int = 32,
        bp_max_iter: int = 50,
        bp_damping: float | None = 0.7,
        flip_max_flips: int = 8,
        flip_candidates: int = 16,
    ) -> np.ndarray:
        """Unified decoder dispatch.

        Parameters
        ----------
        decoder : str
            One of ``"sc"``, ``"scl"``, ``"ca_scl"``, ``"bp"``, ``"sc_flip"``.
        list_size : int
            List size for SCL / CA-SCL.
        adaptive_scl : bool
            Enable adaptive list doubling for CA-SCL.
        max_list_size : int
            Upper bound for adaptive CA-SCL.
        bp_max_iter : int
            Max iterations for BP.
        bp_damping : float or None
            Damping factor for BP.
        flip_max_flips : int
            Max flip attempts for SC-Flip.
        flip_candidates : int
            Candidate positions for SC-Flip.

        Returns
        -------
        data_word : shape (data_size,)
        """
        values = np.asarray(llr, dtype=np.float64)
        _decoder = decoder.lower()

        if _decoder == "sc":
            return self.decode(values)
        if _decoder == "scl":
            candidates = self.decode_candidates(values, list_size=list_size)
            return candidates[0]
        if _decoder in ("ca_scl", "cascl"):
            data, _ = self.decode_ca_scl(
                values,
                list_size=list_size,
                adaptive=adaptive_scl,
                max_list_size=max_list_size,
            )
            return data
        if _decoder == "bp":
            data, _ = self.decode_bp(
                values,
                max_iter=bp_max_iter,
                damping=bp_damping,
            )
            return data
        if _decoder in ("sc_flip", "scflip"):
            data, _ = self.decode_sc_flip(
                values,
                max_flips=flip_max_flips,
                flip_candidates=flip_candidates,
            )
            return data
        raise ValueError(f"unknown decoder: {decoder!r}")

    # ---- Construction helpers ----

    @staticmethod
    def bhattacharyya_order(n: int, crossover: float) -> np.ndarray:
        """Bhattacharyya-parameter reliability order for BSC."""
        return bsc_bhattacharyya_order(n, crossover)

    @staticmethod
    def ga_order(
        n: int,
        *,
        design_snr_db: float | None = None,
        bsc_crossover: float | None = None,
        rate: float = 1.0,
    ) -> np.ndarray:
        """Gaussian-Approximation reliability order."""
        from .construction import gaussian_approximation_order
        return gaussian_approximation_order(
            n,
            design_snr_db=design_snr_db,
            bsc_crossover=bsc_crossover,
            rate=rate,
        )

    @staticmethod
    def tal_vardy_order(
        n: int,
        crossover: float,
        *,
        quality_samples: int = 256,
    ) -> np.ndarray:
        """Tal-Vardy reliability order for BSC."""
        from .construction import tal_vardy_bsc_order
        return tal_vardy_bsc_order(
            n,
            crossover,
            quality_samples=quality_samples,
        )

    # ---- Balance & encode ----

    def _choose_balance_coefficients(self, c_prime: np.ndarray) -> np.ndarray:
        rows = self._balance_rows
        if len(rows) == 0:
            return np.array([], dtype=np.uint8)

        if self.n <= self.exact_balance_limit:
            return self._choose_balance_exact(c_prime, rows)
        return self._choose_balance_greedy(c_prime, rows)

    def _choose_balance_exact(self, c_prime: np.ndarray, rows: np.ndarray) -> np.ndarray:
        m = len(rows)
        candidate = c_prime.copy()
        best = candidate.copy()
        best_mask = 0
        best_imbalance = abs(int(candidate.sum()) - self.n / 2.0)
        previous_gray = 0

        for mask in range(1, 1 << m):
            gray = mask ^ (mask >> 1)
            changed = gray ^ previous_gray
            bit_index = int(changed.bit_length() - 1)
            candidate ^= rows[bit_index]
            imbalance = abs(int(candidate.sum()) - self.n / 2.0)
            if imbalance < best_imbalance:
                best_imbalance = imbalance
                best_mask = gray
                best = candidate.copy()
                if best_imbalance == 0:
                    break
            previous_gray = gray

        del best
        return np.array([(best_mask >> i) & 1 for i in range(m)], dtype=np.uint8)

    def _choose_balance_greedy(self, c_prime: np.ndarray, rows: np.ndarray) -> np.ndarray:
        candidate = c_prime.copy()
        coeffs = np.zeros(len(rows), dtype=np.uint8)
        best_imbalance = abs(int(candidate.sum()) - self.n / 2.0)
        improved = True
        while improved:
            improved = False
            for i, row in enumerate(rows):
                flipped = candidate ^ row
                imbalance = abs(int(flipped.sum()) - self.n / 2.0)
                if imbalance < best_imbalance:
                    candidate = flipped
                    coeffs[i] ^= 1
                    best_imbalance = imbalance
                    improved = True
                    if best_imbalance == 0:
                        return coeffs
        return coeffs


def bsc_llr(received: np.ndarray, crossover: float) -> np.ndarray:
    p = min(max(float(crossover), 1e-12), 0.499999)
    magnitude = np.log((1.0 - p) / p)
    y = np.asarray(received, dtype=np.uint8)
    return np.where(y == 0, magnitude, -magnitude).astype(np.float64)
