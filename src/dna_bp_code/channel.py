from __future__ import annotations

from math import ceil, log, sqrt
from typing import Sequence

import numpy as np


NEG_INF = -1.0e300


def transmit_ids(
    bits: np.ndarray,
    insertion_prob: float,
    deletion_prob: float,
    substitution_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Transmit bits through a one-step IDS channel.

    Each input bit is deleted, transmitted once, or transmitted with one random
    inserted bit before it. The emitted data bit is then substituted with ps.
    """
    out: list[int] = []
    pi = float(insertion_prob)
    pd = float(deletion_prob)
    ps = float(substitution_prob)
    stay_prob = max(0.0, 1.0 - pi - pd)
    thresholds = (pd, pd + stay_prob)

    for raw in np.asarray(bits, dtype=np.uint8):
        bit = int(raw)
        r = rng.random()
        if r < thresholds[0]:
            continue
        if r >= thresholds[1]:
            out.append(int(rng.integers(0, 2)))
        emitted = bit ^ int(rng.random() < ps)
        out.append(emitted)
    return np.asarray(out, dtype=np.uint8)


def transmit_ids_position_dependent(
    bits: np.ndarray,
    insertion_probs: Sequence[float] | np.ndarray,
    deletion_probs: Sequence[float] | np.ndarray,
    substitution_probs: Sequence[float] | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Transmit bits through an IDS channel with per-position probabilities."""

    values = np.asarray(bits, dtype=np.uint8)
    pi, pd, ps = _validate_position_probabilities(
        len(values),
        insertion_probs,
        deletion_probs,
        substitution_probs,
    )
    out: list[int] = []
    for index, raw in enumerate(values):
        bit = int(raw)
        stay_prob = max(0.0, 1.0 - float(pi[index]) - float(pd[index]))
        delete_threshold = float(pd[index])
        emit_threshold = delete_threshold + stay_prob
        r = rng.random()
        if r < delete_threshold:
            continue
        if r >= emit_threshold:
            out.append(int(rng.integers(0, 2)))
        emitted = bit ^ int(rng.random() < float(ps[index]))
        out.append(emitted)
    return np.asarray(out, dtype=np.uint8)


def _logsumexp_pair(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + log(1.0 + np.exp(b - a))
    return b + log(1.0 + np.exp(a - b))


def _logsumexp(values: list[float]) -> float:
    if not values:
        return NEG_INF
    m = max(values)
    if m <= NEG_INF / 2:
        return NEG_INF
    return m + log(sum(np.exp(v - m) for v in values))


def _segment_log_emission(y: np.ndarray, start: int, length: int, bit: int, ps: float) -> float:
    if length == 0:
        return 0.0
    if start < 0 or start + length > len(y):
        return NEG_INF

    p_match = max(1e-12, 1.0 - ps)
    p_flip = max(1e-12, ps)
    if length == 1:
        return log(p_match if int(y[start]) == bit else p_flip)

    # The inserted symbol is random and carries no information about this bit.
    return log(0.5) + log(p_match if int(y[start + 1]) == bit else p_flip)


def _transition_specs(pi: float, pd: float) -> tuple[tuple[int, int, float], ...]:
    stay = max(1e-12, 1.0 - pi - pd)
    return (
        (-1, 0, log(max(1e-12, pd))),
        (0, 1, log(stay)),
        (1, 2, log(max(1e-12, pi))),
    )


def ids_log_likelihood_ratios(
    received: np.ndarray,
    n: int,
    insertion_prob: float,
    deletion_prob: float,
    substitution_prob: float,
    max_drift: int | None = None,
) -> np.ndarray:
    """Approximate per-bit LLRs by marginalizing a bounded drift HMM."""
    pi = np.full(int(n), float(insertion_prob), dtype=np.float64)
    pd = np.full(int(n), float(deletion_prob), dtype=np.float64)
    ps = np.full(int(n), float(substitution_prob), dtype=np.float64)
    return ids_log_likelihood_ratios_position_dependent(
        received,
        n,
        pi,
        pd,
        ps,
        max_drift=max_drift,
    )


def ids_log_likelihood_ratios_position_dependent(
    received: np.ndarray,
    n: int,
    insertion_probs: Sequence[float] | np.ndarray,
    deletion_probs: Sequence[float] | np.ndarray,
    substitution_probs: Sequence[float] | np.ndarray,
    max_drift: int | None = None,
) -> np.ndarray:
    """Approximate per-bit LLRs for an IDS channel with per-position rates."""

    y = np.asarray(received, dtype=np.uint8)
    pi, pd, ps = _validate_position_probabilities(
        int(n),
        insertion_probs,
        deletion_probs,
        substitution_probs,
    )

    observed_drift = len(y) - n
    if max_drift is None:
        sigma = sqrt(max(1.0, float(np.sum(pi + pd))))
        max_drift = int(ceil(max(abs(observed_drift) + 2, 6.0 * sigma + 2)))
    max_drift = max(int(max_drift), abs(observed_drift))

    states = np.arange(-max_drift, max_drift + 1, dtype=np.int64)
    offset = max_drift
    width = len(states)

    alpha = np.full((n + 1, width), NEG_INF, dtype=np.float64)
    alpha[0, offset] = 0.0
    for i in range(n):
        transitions = _transition_specs(float(pi[i]), float(pd[i]))
        for si, d in enumerate(states):
            base = alpha[i, si]
            if base <= NEG_INF / 2:
                continue
            for delta, length, log_p in transitions:
                nd = int(d + delta)
                if nd < -max_drift or nd > max_drift:
                    continue
                start = int(i + d)
                e0 = _segment_log_emission(y, start, length, 0, float(ps[i]))
                e1 = _segment_log_emission(y, start, length, 1, float(ps[i]))
                mix = _logsumexp_pair(log(0.5) + e0, log(0.5) + e1)
                if mix <= NEG_INF / 2:
                    continue
                target = nd + offset
                alpha[i + 1, target] = _logsumexp_pair(
                    alpha[i + 1, target],
                    base + log_p + mix,
                )

    beta = np.full((n + 1, width), NEG_INF, dtype=np.float64)
    beta[n, observed_drift + offset] = 0.0
    for i in range(n - 1, -1, -1):
        transitions = _transition_specs(float(pi[i]), float(pd[i]))
        for si, d in enumerate(states):
            terms: list[float] = []
            for delta, length, log_p in transitions:
                nd = int(d + delta)
                if nd < -max_drift or nd > max_drift:
                    continue
                tail = beta[i + 1, nd + offset]
                if tail <= NEG_INF / 2:
                    continue
                start = int(i + d)
                e0 = _segment_log_emission(y, start, length, 0, float(ps[i]))
                e1 = _segment_log_emission(y, start, length, 1, float(ps[i]))
                mix = _logsumexp_pair(log(0.5) + e0, log(0.5) + e1)
                if mix > NEG_INF / 2:
                    terms.append(log_p + mix + tail)
            beta[i, si] = _logsumexp(terms)

    llr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        transitions = _transition_specs(float(pi[i]), float(pd[i]))
        bit_terms = [[], []]
        for si, d in enumerate(states):
            head = alpha[i, si]
            if head <= NEG_INF / 2:
                continue
            for delta, length, log_p in transitions:
                nd = int(d + delta)
                if nd < -max_drift or nd > max_drift:
                    continue
                tail = beta[i + 1, nd + offset]
                if tail <= NEG_INF / 2:
                    continue
                start = int(i + d)
                for bit in (0, 1):
                    emission = _segment_log_emission(y, start, length, bit, float(ps[i]))
                    if emission > NEG_INF / 2:
                        bit_terms[bit].append(head + log_p + log(0.5) + emission + tail)
        log0 = _logsumexp(bit_terms[0])
        log1 = _logsumexp(bit_terms[1])
        llr[i] = np.clip(log0 - log1, -80.0, 80.0)
    return llr


def _validate_position_probabilities(
    n: int,
    insertion_probs: Sequence[float] | np.ndarray,
    deletion_probs: Sequence[float] | np.ndarray,
    substitution_probs: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("n must be positive")
    pi = _probability_vector(insertion_probs, n, "insertion_probs")
    pd = _probability_vector(deletion_probs, n, "deletion_probs")
    ps = _probability_vector(substitution_probs, n, "substitution_probs")
    if np.any(pi + pd >= 1.0):
        raise ValueError("insertion_probs + deletion_probs must be < 1 at every position")
    if np.any(ps >= 0.5):
        raise ValueError("substitution_probs must be < 0.5 at every position")
    return pi, pd, np.clip(ps, 1e-12, 0.499999)


def _probability_vector(
    values: Sequence[float] | np.ndarray,
    n: int,
    name: str,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} must contain exactly n entries")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} must be finite probabilities in [0, 1]")
    return arr
