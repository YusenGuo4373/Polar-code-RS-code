"""
Enhanced polar code decoders: BP (Belief Propagation), CRC-aided SCL,
and SC-Flip.

All decoders use the same polar transform and LLR conventions as
the existing `sc_decode` and `scl_decode_candidates` in `polar.py`.
"""

from __future__ import annotations

from math import log2
from typing import Callable, Sequence

import numpy as np

# ---- internal helpers (reused from polar.py concepts) ----

_EPS = 1e-12


def _check_power_of_two(n: int) -> None:
    if n <= 0 or n & (n - 1):
        raise ValueError("N must be a positive power of two")


def _f_node(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """f-node: sign(a)*sign(b)*min(|a|, |b|)."""
    return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))


def _g_node(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """g-node: b + (1 - 2*c) * a.  c is a hard decision (0/1)."""
    return b + (1.0 - 2.0 * c.astype(np.float64)) * a


def _bit_metric(llr_value: float, bit: int) -> float:
    signed = (1.0 - 2.0 * float(bit)) * float(llr_value)
    return float(np.logaddexp(0.0, -signed))


# ================================================================
# 1.  Belif-Propagation (BP) decoder
# ================================================================

def bp_decode(
    llr: np.ndarray,
    frozen: np.ndarray,
    *,
    max_iter: int = 50,
    early_stop: bool = True,
    damping: float | None = 0.7,
) -> tuple[np.ndarray, bool]:
    """Belief-Propagation decoder for polar codes.

    Parameters
    ----------
    llr : shape (N,)
        Channel LLRs.
    frozen : shape (N,)
        True for frozen (known-zero) positions.
    max_iter : int
        Maximum BP iterations.
    early_stop : bool
        If True, stop when all frozen positions decode to zero.
    damping : float or None
        Damping factor for R messages (0 < damping <= 1).
        None disables damping.

    Returns
    -------
    u_hat : shape (N,)
        Decoded input-bits.
    converged : bool
        True if early termination succeeded.
    """
    channel_llr = np.asarray(llr, dtype=np.float64)
    frozen_mask = np.asarray(frozen, dtype=bool)
    n = len(channel_llr)
    _check_power_of_two(n)
    if len(frozen_mask) != n:
        raise ValueError("llr and frozen must have same length")

    stages = int(log2(n))

    # L[s, i] : right-to-left messages, shape (stages+1, N)
    L = np.zeros((stages + 1, n), dtype=np.float64)
    # R[s, i] : left-to-right messages, shape (stages+1, N)
    R = np.zeros((stages + 1, n), dtype=np.float64)

    # Initialise channel LLRs at stage <stages>
    L[stages] = np.clip(channel_llr, -80.0, 80.0)

    # Initialise R at stage 0: frozen=large-positive, info=0
    frozen_val = 80.0  # effectively infinite confidence for frozen bits = 0
    R[0, frozen_mask] = frozen_val
    R[0, ~frozen_mask] = 0.0

    _damp = float(damping) if damping is not None and 0.0 < damping < 1.0 else None

    converged = False
    for _iteration in range(max_iter):
        # ---- left-to-right (R) propagation: stage 0 → stages-1 ----
        for s in range(stages):
            step = 1 << s
            block = step << 1
            prev_R = R[s]
            cur_L = L[s + 1]
            for i in range(0, n, block):
                r_up = prev_R[i : i + step]
                r_low = prev_R[i + step : i + block]
                l_up = cur_L[i : i + step]
                l_low = cur_L[i + step : i + block]
                # R[s+1][up] = f(R[s][up], R[s][low] + L[s+1][low])
                R[s + 1, i : i + step] = _f_node(r_up, r_low + l_low)
                # R[s+1][low] = R[s][low] + f(R[s][up], L[s+1][up])
                R[s + 1, i + step : i + block] = r_low + _f_node(r_up, l_up)

        # ---- right-to-left (L) propagation: stages → 1 ----
        for s in range(stages, 0, -1):
            step = 1 << (s - 1)
            block = step << 1
            prev_R = R[s - 1]
            cur_L = L[s]
            for i in range(0, n, block):
                l_up = cur_L[i : i + step]
                l_low = cur_L[i + step : i + block]
                r_up = prev_R[i : i + step]
                r_low = prev_R[i + step : i + block]
                # L[s-1][up] = f(L[s][up], L[s][low] + R[s-1][low])
                L[s - 1, i : i + step] = _f_node(l_up, l_low + r_low)
                # L[s-1][low] = L[s][low] + f(L[s][up], R[s-1][up])
                L[s - 1, i + step : i + block] = l_low + _f_node(l_up, r_up)

            # Damping for R messages (apply after they're used for L)
            if _damp is not None:
                R[s] = _damp * R[s] + (1.0 - _damp) * R[s]

        # ---- hard decision ----
        decision_llr = L[0] + R[0]
        u_hat = (decision_llr < 0.0).astype(np.uint8)
        # Force frozen positions to 0
        u_hat[frozen_mask] = 0

        # ---- early termination ----
        if early_stop and np.all(u_hat[frozen_mask] == 0):
            converged = True
            break

    # Final decision (in case loop exhausted)
    if not converged:
        decision_llr = L[0] + R[0]
        u_hat = (decision_llr < 0.0).astype(np.uint8)
        u_hat[frozen_mask] = 0

    return u_hat, converged


# ================================================================
# 2.  CRC-aided SCL decoder  (CA-SCL)
# ================================================================

def _crc_remainder(bits: np.ndarray, crc_poly: int) -> np.ndarray:
    """Compute CRC remainder for a given polynomial (bit-reversed order)."""
    data = np.asarray(bits, dtype=np.uint8)
    n = len(data)
    poly_width = crc_poly.bit_length()
    reg = np.zeros(poly_width, dtype=np.uint8)
    for i in range(n):
        feedback = reg[-1] ^ int(data[i])
        reg = np.roll(reg, 1)
        reg[0] = feedback
        if feedback:
            reg ^= np.array(
                [(crc_poly >> j) & 1 for j in range(poly_width)],
                dtype=np.uint8,
            )
    return reg[:-1]  # drop the implicit 1


def crc_check(bits: np.ndarray, crc_poly: int, crc_len: int) -> bool:
    """Return True if CRC check passes."""
    if len(bits) < crc_len:
        return False
    remainder = _crc_remainder(bits, crc_poly)
    return not np.any(remainder)


def ca_scl_decode(
    llr: np.ndarray,
    frozen: np.ndarray,
    *,
    list_size: int,
    crc_poly: int | None = None,
    crc_len: int = 0,
    adaptive: bool = False,
    max_list_size: int = 32,
) -> tuple[np.ndarray, int]:
    """CRC-Aided Successive Cancellation List decoder.

    After SCL decoding, candidates are screened by CRC.  The first
    CRC-passing candidate (in path-metric order) is returned.

    Parameters
    ----------
    llr : shape (N,)
    frozen : shape (N,)
    list_size : int
        Initial / fixed list size.
    crc_poly : int or None
        Generator polynomial for the CRC (e.g. 0xD800003 for CRC24).
    crc_len : int
        Number of CRC bits appended to the data.
    adaptive : bool
        If True, double list_size up to max_list_size when all paths fail CRC.
    max_list_size : int
        Upper bound when adaptive is True.

    Returns
    -------
    u_hat : shape (N,)
        Best decoded input-word.
    path_index : int
        Index of the selected path (0 = best metric).
    """
    values = np.asarray(llr, dtype=np.float64)
    frozen_mask = np.asarray(frozen, dtype=bool)
    n = len(values)
    _check_power_of_two(n)
    if len(frozen_mask) != n:
        raise ValueError("llr and frozen must have same length")

    channel_llr = np.clip(values, -80.0, 80.0)
    effective_list = int(list_size)

    while effective_list <= max_list_size:
        candidates = _scl_decode_paths(
            channel_llr,
            frozen_mask,
            list_size=effective_list,
        )

        if crc_poly is not None and crc_len > 0:
            for idx, (u_hat, _metric) in enumerate(candidates):
                data_bits = u_hat[~frozen_mask]
                # CRC is on the last crc_len info bits
                info = data_bits[:-crc_len] if crc_len < len(data_bits) else data_bits
                check_bits = data_bits
                if crc_check(check_bits, crc_poly, crc_len):
                    return u_hat, idx

        if not adaptive:
            break  # non-adaptive: return best metric
        effective_list *= 2

    # Fallback: return best path by metric
    u_hat, _metric = candidates[0]
    return u_hat, 0


def _scl_decode_paths(
    channel_llr: np.ndarray,
    frozen_mask: np.ndarray,
    *,
    list_size: int,
) -> list[tuple[np.ndarray, float]]:
    """SCL inner loop returning (u_hat, metric) sorted by metric."""
    n = len(channel_llr)
    paths: list[tuple[np.ndarray, float]] = [
        (np.zeros(n, dtype=np.uint8), 0.0)
    ]
    for bit_index in range(n):
        next_paths: list[tuple[np.ndarray, float]] = []
        for decisions, metric in paths:
            bit_llr = _sc_bit_llr_static(channel_llr, decisions, bit_index)
            allowed = (0,) if frozen_mask[bit_index] else (0, 1)
            for bit in allowed:
                candidate = decisions.copy()
                candidate[bit_index] = bit
                next_paths.append(
                    (candidate, metric + _bit_metric(bit_llr, bit))
                )
        next_paths.sort(key=lambda item: item[1])
        paths = next_paths[:list_size]
    return paths


def _sc_bit_llr_static(
    llr: np.ndarray,
    decisions: np.ndarray,
    bit_index: int,
) -> float:
    """Compute the LLR for a single bit under SC decoding, using pre-computed
    partial sums (avoids re-encoding from scratch on every call)."""
    n = len(llr)
    if n == 1:
        return float(llr[0])

    half = n // 2
    a = llr[:half]
    b = llr[half:]

    if bit_index < half:
        left_llr = _f_node(a, b)
        return _sc_bit_llr_static(left_llr, decisions[:half], bit_index)

    # Pre-compute x_left via the polar transform
    x_left = _partial_encode(decisions[:half])
    right_llr = _g_node(a, b, x_left)
    return _sc_bit_llr_static(right_llr, decisions[half:], bit_index - half)


def _partial_encode(u: np.ndarray) -> np.ndarray:
    """Polar transform for a sub-block."""
    x = np.asarray(u, dtype=np.uint8).copy()
    n = len(x)
    if n == 0:
        return x
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            x[start : start + step] ^= x[start + step : start + 2 * step]
        step *= 2
    return x


# ================================================================
# 3.  SC-Flip decoder
# ================================================================

def sc_flip_decode(
    llr: np.ndarray,
    frozen: np.ndarray,
    *,
    max_flips: int = 8,
    flip_candidates: int = 16,
    crc_poly: int | None = None,
    crc_len: int = 0,
) -> tuple[np.ndarray, int]:
    """SC-Flip decoder.

    Runs standard SC decoding. If CRC fails, the most unreliable
    non-frozen decisions are flipped one at a time (then re-decoded
    from that point).

    Parameters
    ----------
    llr, frozen : same as sc_decode.
    max_flips : int
        Maximum flip attempts.
    flip_candidates : int
        Number of positions to consider for flipping (ordered by |LLR|).
    crc_poly, crc_len : CRC parameters for validation.

    Returns
    -------
    u_hat : shape (N,)
    flips_used : int
        Number of flips actually attempted (0 = first decode succeeded).
    """
    values = np.asarray(llr, dtype=np.float64)
    frozen_mask = np.asarray(frozen, dtype=bool)
    n = len(values)
    _check_power_of_two(n)
    if len(frozen_mask) != n:
        raise ValueError("llr and frozen must have same length")

    channel_llr = np.clip(values, -80.0, 80.0)

    # First attempt: standard SC
    u_hat, _x_hat = _sc_decode_with_llr(channel_llr, frozen_mask)
    if crc_poly is not None and crc_len > 0:
        data_bits = u_hat[~frozen_mask]
        if crc_check(data_bits, crc_poly, crc_len):
            return u_hat, 0
    elif crc_poly is None:
        return u_hat, 0

    # Gather flip candidates: non-frozen positions with smallest |LLR|
    decision_llrs = _sc_decision_llrs(channel_llr, frozen_mask)
    abs_llr = np.abs(decision_llrs)
    abs_llr[frozen_mask] = np.inf  # never flip frozen bits
    flip_order = np.argsort(abs_llr)[:flip_candidates]

    for flip_count, flip_pos in enumerate(flip_order[:max_flips], start=1):
        u_hat = _sc_decode_with_flip(channel_llr, frozen_mask, int(flip_pos))
        if crc_poly is not None and crc_len > 0:
            data_bits = u_hat[~frozen_mask]
            if crc_check(data_bits, crc_poly, crc_len):
                return u_hat, flip_count

    return u_hat, len(flip_order[:max_flips])


def _sc_decode_with_llr(
    llr: np.ndarray,
    frozen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standard SC decoder returning (u_hat, x_hat)."""
    n = len(llr)
    if n == 1:
        bit = np.uint8(0) if frozen[0] or llr[0] >= 0 else np.uint8(1)
        u = np.array([bit], dtype=np.uint8)
        return u, u.copy()

    half = n // 2
    a = llr[:half]
    b = llr[half:]
    left_llr = _f_node(a, b)
    u_left, x_left = _sc_decode_with_llr(left_llr, frozen[:half])
    right_llr = _g_node(a, b, x_left)
    u_right, x_right = _sc_decode_with_llr(right_llr, frozen[half:])
    u = np.concatenate((u_left, u_right))
    x = np.concatenate((x_left ^ x_right, x_right))
    return u, x


def _sc_decision_llrs(
    channel_llr: np.ndarray,
    frozen: np.ndarray,
) -> np.ndarray:
    """Return the LLR values used for each SC decision (genie-style)."""
    n = len(channel_llr)
    if n == 1:
        return np.array([float(channel_llr[0])], dtype=np.float64)

    half = n // 2
    a = channel_llr[:half]
    b = channel_llr[half:]
    left_llr = _f_node(a, b)
    left_decisions = _sc_decision_llrs(left_llr, frozen[:half])

    # re-encode left decisions to get x_left
    _, x_left = _sc_decode_with_llr(left_llr, frozen[:half])
    right_llr = _g_node(a, b, x_left)
    right_decisions = _sc_decision_llrs(right_llr, frozen[half:])

    return np.concatenate((left_decisions, right_decisions))


def _sc_decode_with_flip(
    channel_llr: np.ndarray,
    frozen: np.ndarray,
    flip_pos: int,
) -> np.ndarray:
    """SC decode with forced flip at position `flip_pos`."""
    n = len(channel_llr)
    if n == 1:
        bit = np.uint8(0) if frozen[0] else np.uint8(1)
        if flip_pos == 0 and not frozen[0]:
            bit = np.uint8(0) if channel_llr[0] >= 0 else np.uint8(1)
            bit ^= 1  # flip
        elif frozen[0]:
            bit = np.uint8(0)
        else:
            bit = np.uint8(0) if channel_llr[0] >= 0 else np.uint8(1)
        return np.array([bit], dtype=np.uint8)

    half = n // 2
    a = channel_llr[:half]
    b = channel_llr[half:]
    left_llr = _f_node(a, b)

    if flip_pos < half:
        u_left = _sc_decode_with_flip(left_llr, frozen[:half], flip_pos)
    else:
        u_left, x_left = _sc_decode_with_llr(left_llr, frozen[:half])
        # ensure we use the correct x_left
    x_left = _partial_encode(u_left)
    right_llr = _g_node(a, b, x_left)

    if flip_pos >= half:
        u_right = _sc_decode_with_flip(right_llr, frozen[half:], flip_pos - half)
    else:
        u_right, _ = _sc_decode_with_llr(right_llr, frozen[half:])

    return np.concatenate((u_left, u_right))


# ================================================================
# 4.  CRC helper (standard polynomials)
# ================================================================

# Common CRC polynomials
CRC_POLYNOMIALS: dict[int, int] = {
    8: 0x07,   # CRC-8
    16: 0x1021,  # CRC-16-CCITT
    24: 0x864CFB,  # CRC-24 (OpenPGP)
    32: 0x04C11DB7,  # CRC-32 (IEEE 802.3)
}

CRC64_ECMA: int = 0x42F0E1EBA9EA3693  # CRC-64-ECMA-182


def crc64_check(bits: np.ndarray) -> bool:
    """Check CRC-64-ECMA-182."""
    return crc_check(bits, CRC64_ECMA, 64)
