from __future__ import annotations

from dataclasses import dataclass
from math import log2
from typing import Sequence

import numpy as np

from .channel import (
    ids_log_likelihood_ratios,
    ids_log_likelihood_ratios_position_dependent,
    transmit_ids,
    transmit_ids_position_dependent,
)
from .polar import bsc_bhattacharyya_order, polar_transform


@dataclass(frozen=True)
class IDSChannelConfig:
    insertion_prob: float
    deletion_prob: float
    substitution_prob: float
    extra_dropout_prob: float = 0.0
    max_drift: int | None = None
    position_profile: str = "uniform"
    position_strength: float = 0.0
    position_error_bins: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (
            ("insertion_prob", self.insertion_prob),
            ("deletion_prob", self.deletion_prob),
            ("substitution_prob", self.substitution_prob),
            ("extra_dropout_prob", self.extra_dropout_prob),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.insertion_prob + self.deletion_prob >= 1.0:
            raise ValueError("insertion_prob + deletion_prob must be < 1")
        if self.substitution_prob >= 0.5:
            raise ValueError("substitution_prob must be < 0.5")
        if self.max_drift is not None and self.max_drift < 0:
            raise ValueError("max_drift must be non-negative")
        if self.position_profile not in {"uniform", "right_tail", "edge_heavy"}:
            raise ValueError("position_profile must be uniform, right_tail, or edge_heavy")
        if self.position_strength < 0:
            raise ValueError("position_strength must be non-negative")
        bins = tuple(float(value) for value in self.position_error_bins)
        if any(value < 0.0 for value in bins):
            raise ValueError("position_error_bins must be non-negative")
        object.__setattr__(self, "position_error_bins", bins)

    @property
    def uses_position_profile(self) -> bool:
        return (
            bool(self.position_error_bins)
            or (self.position_profile != "uniform" and self.position_strength > 0.0)
        )


def estimate_ids_reliability_order(
    n: int,
    channel: IDSChannelConfig,
    *,
    trials: int,
    seed: int,
    llr_mode: str = "hmm",
    tie_break_order: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Estimate polar input-bit reliability under an IDS channel.

    The estimator samples random polar input words, transmits their codewords
    through the configured IDS channel, converts each received sequence to HMM
    bit LLRs, and SC-decodes with no frozen positions. Positions with fewer
    observed input-bit errors are ranked as more reliable.
    """

    if n <= 0 or n & (n - 1):
        raise ValueError("n must be a positive power of two")
    if trials <= 0:
        raise ValueError("trials must be positive")
    if llr_mode not in {"hmm", "aligned"}:
        raise ValueError("llr_mode must be 'hmm' or 'aligned'")
    tie_break = _validate_tie_break(
        tie_break_order
        if tie_break_order is not None
        else bsc_bhattacharyya_order(n, 0.01),
        n,
    )
    tie_rank = np.empty(n, dtype=np.int64)
    tie_rank[tie_break] = np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    errors = np.zeros(n, dtype=np.int64)

    for _ in range(trials):
        u = rng.integers(0, 2, size=n, dtype=np.uint8)
        if rng.random() < channel.extra_dropout_prob:
            errors += 1
            continue

        codeword = polar_transform(u)
        if llr_mode == "aligned":
            llr = aligned_ids_log_likelihood_ratios(codeword, channel, rng)
        elif channel.uses_position_profile:
            pi, pd, ps = position_dependent_channel_probabilities(n, channel)
            received = transmit_ids_position_dependent(codeword, pi, pd, ps, rng)
            llr = ids_log_likelihood_ratios_position_dependent(
                received,
                n,
                pi,
                pd,
                ps,
                max_drift=channel.max_drift,
            )
        else:
            received = transmit_ids(
                codeword,
                channel.insertion_prob,
                channel.deletion_prob,
                channel.substitution_prob,
                rng,
            )
            llr = ids_log_likelihood_ratios(
                received,
                n,
                channel.insertion_prob,
                channel.deletion_prob,
                channel.substitution_prob,
                max_drift=channel.max_drift,
            )
        errors += _genie_sc_decision_errors(llr, u)

    return np.lexsort((tie_rank, errors)).astype(np.int64)


# ================================================================
#  Gaussian Approximation (GA) construction for BSC / AWGN
# ================================================================

def _phi_ga(x: np.ndarray) -> np.ndarray:
    r"""Approximate :math:`\phi(x) = 1 - \mathbb{E}[\tanh(x/2)]`.

    Uses the standard piecewise approximation from
    Chung et al., "Analysis of sum-product decoding..." (2001),
    refined for polar construction in Trifonov (2012) / Vangala et al. (2015).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)
    small = x < 10.0
    xs = x[small]
    y[small] = np.exp(-0.4527 * xs**0.86 + 0.0218)
    large = ~small
    xl = x[large]
    y[large] = np.sqrt(np.pi / xl) * np.exp(-xl / 4.0) * (1.0 - 1.0 / (2.0 * xl))
    return np.clip(y, 1e-12, 1.0)


def _phi_inv_ga(y: np.ndarray) -> np.ndarray:
    """Inverse of _phi_ga via a robust bracketed Newton + lookup fallback."""
    y = np.asarray(y, dtype=np.float64)
    y = np.clip(y, 1e-12, 0.999999)
    out = np.zeros_like(y)

    # For large x we have φ(x) ≈ sqrt(π/x) * exp(-x/4)
    # →  solve via Newton
    for i in range(len(y)):
        if y[i] >= 0.999:
            out[i] = 0.0
            continue
        # Bracket
        lo, hi = 0.0, 100.0
        while _phi_ga(np.array([hi]))[0] > y[i]:
            hi *= 2.0
            if hi > 1e6:
                out[i] = 0.0
                break
        else:
            for _ in range(30):
                mid = (lo + hi) / 2.0
                if _phi_ga(np.array([mid]))[0] < y[i]:
                    hi = mid
                else:
                    lo = mid
            out[i] = (lo + hi) / 2.0
    return np.maximum(out, 0.0)


def _bsc_initial_mean(crossover: float) -> float:
    """LLR mean for a binary symmetric channel."""
    p = min(max(float(crossover), 1e-12), 0.499999)
    return float(np.log((1.0 - p) / p))


def _awgn_initial_mean(snr_db: float, rate: float = 1.0) -> float:
    """LLR mean for AWGN channel (BPSK, 0→+1, 1→-1)."""
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    sigma2 = 1.0 / (2.0 * float(rate) * snr_linear)
    return 2.0 / sigma2


def gaussian_approximation_order(
    n: int,
    *,
    design_snr_db: float | None = None,
    bsc_crossover: float | None = None,
    rate: float = 1.0,
) -> np.ndarray:
    """Construct polar reliability order via Gaussian Approximation.

    Provide **one** of `design_snr_db` (AWGN) or `bsc_crossover` (BSC).

    Parameters
    ----------
    n : int
        Block length (power of two).
    design_snr_db : float or None
        Design SNR in dB for AWGN.
    bsc_crossover : float or None
        Crossover probability for BSC.
    rate : float
        Code rate (used for SNR → sigma² conversion).

    Returns
    -------
    order : shape (n,)
        Indices sorted from most reliable (best) to least reliable (worst).
    """
    if n <= 0 or n & (n - 1):
        raise ValueError("n must be a positive power of two")
    if (design_snr_db is None) == (bsc_crossover is None):
        raise ValueError(
            "Provide exactly one of design_snr_db or bsc_crossover"
        )

    if bsc_crossover is not None:
        mean = _bsc_initial_mean(bsc_crossover)
    else:
        mean = _awgn_initial_mean(float(design_snr_db), float(rate))

    means = np.array([mean], dtype=np.float64)
    stages = int(log2(n))
    for _ in range(stages):
        phi_vals = _phi_ga(means)
        phi_inv_arg = 1.0 - (1.0 - phi_vals) ** 2
        bad_means = _phi_inv_ga(phi_inv_arg)
        good_means = 2.0 * means
        means = np.ravel(np.column_stack((bad_means, good_means)))

    # Higher mean → more reliable
    return np.argsort(-means, kind="stable").astype(np.int64)


# ================================================================
#  Tal-Vardy construction (channel degradation / upgrading for BSC)
# ================================================================

def _tal_vardy_bsc_degrading(
    n: int,
    crossover: float,
    *,
    quality_samples: int = 256,
) -> np.ndarray:
    """Tal-Vardy construction via channel degradation for a BSC.

    This implements the "degrading merge" algorithm from
    Tal & Vardy, "How to Construct Polar Codes" (IEEE TIT, 2013),
    specialised to the binary symmetric channel.

    The channel is represented by a probability mass function over
    `quality_samples` log-likelihood ratio values.  At each
    polarization step, the distribution is split and merged to
    produce a degraded (upper-bound) estimate of the error
    probability for each bit-channel.

    Returns
    -------
    errors : shape (n,)
        Upper-bound Bhattacharyya parameters (≈error probability) for
        each bit-channel.  Smaller is more reliable.
    """
    p = min(max(float(crossover), 1e-12), 0.499999)
    Q = int(quality_samples)

    # Initial channel: BSC(p) → two mass points for the LLR
    #  LLR = +log((1-p)/p) for 0, -log((1-p)/p) for 1
    llr_val = float(np.log((1.0 - p) / p))
    # Probability mass function: prob[LLR value]
    # We work with log-probabilities for numerical stability.
    # Represent the channel as a sorted list of (llr, log_prob).

    log_half = float(np.log(0.5))
    channels: list[tuple[np.ndarray, np.ndarray]] = [
        (
            np.array([llr_val, -llr_val], dtype=np.float64),
            np.array([log_half, log_half], dtype=np.float64),
        )
        for _ in range(n)
    ]

    stages = int(log2(n))
    for s in range(stages):
        half = n // (2 << s)
        new_channels: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(half):
            # Polarize pair (i, i+half)
            lr_a, lp_a = channels[i]
            lr_b, lp_b = channels[i + half]

            # Worse channel W⁻
            lr_minus, lp_minus = _degrading_worse(lr_a, lp_a, lr_b, lp_b, Q)
            # Better channel W⁺
            lr_plus, lp_plus = _degrading_better(lr_a, lp_a, lr_b, lp_b, Q)

            new_channels.append((lr_minus, lp_minus))
            new_channels.append((lr_plus, lp_plus))
        channels = new_channels

    # Bhattacharyya parameter for each bit-channel
    z_params = np.empty(n, dtype=np.float64)
    for i, (lr, lp) in enumerate(channels):
        # Stable computation of Z = Σ p(y) * exp(-|LR|/2)
        # p(y) = exp(lp); compute in log-space
        log_contrib = lp - np.abs(lr) / 2.0
        max_log = float(np.max(log_contrib))
        if max_log < -300:
            z_params[i] = 0.0
        else:
            z_params[i] = float(np.sum(np.exp(log_contrib - max_log))) * np.exp(max_log)
    return z_params


def _degrading_worse(
    lr_a: np.ndarray, lp_a: np.ndarray,
    lr_b: np.ndarray, lp_b: np.ndarray,
    Q: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Degrading merge for the worse channel W⁻."""
    # W⁻(y₁,y₂|u₁) = ½ Σ_{u₂} W(y₁|u₁⊕u₂) W(y₂|u₂)
    # The output alphabet is the Cartesian product; we degrade (merge)
    # to keep at most Q mass points.
    raw_lr, raw_lp = _convolve_worse(lr_a, lp_a, lr_b, lp_b)
    return _degrading_merge(raw_lr, raw_lp, Q)


def _degrading_better(
    lr_a: np.ndarray, lp_a: np.ndarray,
    lr_b: np.ndarray, lp_b: np.ndarray,
    Q: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Degrading merge for the better channel W⁺."""
    raw_lr, raw_lp = _convolve_better(lr_a, lp_a, lr_b, lp_b)
    return _degrading_merge(raw_lr, raw_lp, Q)


def _convolve_worse(
    lr_a: np.ndarray, lp_a: np.ndarray,
    lr_b: np.ndarray, lp_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the output distribution of the worse polarized channel."""
    lr_list = []
    lp_list = []
    log_half = float(np.log(0.5))
    for ia in range(len(lr_a)):
        for ib in range(len(lr_b)):
            # u₂ = 0  contribution
            lr0 = lr_a[ia] + lr_b[ib]
            lp0 = lp_a[ia] + lp_b[ib] + log_half
            lr_list.append(lr0)
            lp_list.append(lp0)
            # u₂ = 1  contribution
            lr1 = -lr_a[ia] + lr_b[ib]
            lp1 = lp_a[ia] + lp_b[ib] + log_half
            lr_list.append(lr1)
            lp_list.append(lp1)
    lr_arr = np.array(lr_list, dtype=np.float64)
    lp_arr = np.array(lp_list, dtype=np.float64)
    return _log_sum_exp_merge(lr_arr, lp_arr)


def _convolve_better(
    lr_a: np.ndarray, lp_a: np.ndarray,
    lr_b: np.ndarray, lp_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the output distribution of the better polarized channel W⁺."""
    lr_list = []
    lp_list = []
    for ia in range(len(lr_a)):
        for ib in range(len(lr_b)):
            lr = lr_a[ia] + lr_b[ib]
            lp = lp_a[ia] + lp_b[ib]
            lr_list.append(lr)
            lp_list.append(lp)
    lr_arr = np.array(lr_list, dtype=np.float64)
    lp_arr = np.array(lp_list, dtype=np.float64)
    return _log_sum_exp_merge(lr_arr, lp_arr)


def _log_sum_exp_merge(
    lr: np.ndarray,
    lp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate LLR values by summing their probabilities in log-space."""
    order = np.argsort(lr, kind="stable")
    lr_sorted = lr[order]
    lp_sorted = lp[order]
    unique_lr = [lr_sorted[0]]
    unique_lp = [lp_sorted[0]]
    for i in range(1, len(lr_sorted)):
        if lr_sorted[i] == unique_lr[-1]:
            unique_lp[-1] = np.logaddexp(unique_lp[-1], lp_sorted[i])
        else:
            unique_lr.append(lr_sorted[i])
            unique_lp.append(lp_sorted[i])
    return np.array(unique_lr, dtype=np.float64), np.array(unique_lp, dtype=np.float64)


def _degrading_merge(
    lr: np.ndarray,
    lp: np.ndarray,
    Q: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Degrading merge: keep at most Q mass points by merging adjacent bins.

    Merges the pair with smallest |LR difference|, using a numerically stable
    weighted average computed in log-space.
    """
    if len(lr) <= Q:
        return lr.copy(), lp.copy()

    lr = lr.copy()
    lp = lp.copy()
    while len(lr) > Q:
        diffs = np.abs(np.diff(lr))
        idx = int(np.argmin(diffs))
        # Stable weighted average in log-space:
        # w0 ∝ exp(lp[idx]), w1 ∝ exp(lp[idx+1])
        lp_max = max(lp[idx], lp[idx + 1])
        w0 = np.exp(lp[idx] - lp_max)
        w1 = np.exp(lp[idx + 1] - lp_max)
        w_sum = w0 + w1
        if w_sum > 1e-30:
            merged_lr = (w0 * lr[idx] + w1 * lr[idx + 1]) / w_sum
        else:
            merged_lr = (lr[idx] + lr[idx + 1]) / 2.0
        merged_lp = np.logaddexp(lp[idx], lp[idx + 1])
        lr = np.concatenate([lr[:idx], [merged_lr], lr[idx + 2:]])
        lp = np.concatenate([lp[:idx], [merged_lp], lp[idx + 2:]])
    return lr, lp


def tal_vardy_bsc_order(
    n: int,
    crossover: float,
    *,
    quality_samples: int = 256,
) -> np.ndarray:
    """Tal-Vardy reliability order for a BSC.

    Parameters
    ----------
    n : int
        Block length (power of two).
    crossover : float
        BSC crossover probability.
    quality_samples : int
        Number of mass points kept during degrading merges.

    Returns
    -------
    order : shape (n,)
        Indices from most reliable to least reliable.
    """
    z_params = _tal_vardy_bsc_degrading(
        n,
        crossover,
        quality_samples=int(quality_samples),
    )
    # Smaller Bhattacharyya parameter → more reliable
    return np.argsort(z_params, kind="stable").astype(np.int64)


def _validate_tie_break(order: Sequence[int] | np.ndarray, n: int) -> np.ndarray:
    raw = np.asarray(order)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError("tie_break_order must contain exactly n entries")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("tie_break_order must contain integer indices")
    values = raw.astype(np.int64)
    if not np.array_equal(np.sort(values), np.arange(n, dtype=np.int64)):
        raise ValueError("tie_break_order must be a permutation of 0..n-1")
    return values


def position_error_multipliers(n: int, channel: IDSChannelConfig) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive")
    if channel.position_error_bins:
        return _bin_error_multipliers(n, channel.position_error_bins)

    strength = float(channel.position_strength)
    if channel.position_profile == "uniform" or strength == 0.0:
        return np.ones(n, dtype=np.float64)

    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if channel.position_profile == "right_tail":
        raw = 1.0 + strength * (x - 0.5)
    elif channel.position_profile == "edge_heavy":
        raw = 1.0 + strength * (2.0 * np.abs(x - 0.5))
    else:
        raise ValueError("unsupported position_profile")

    raw = np.clip(raw, 0.05, None)
    return raw / float(raw.mean())


def position_dependent_channel_probabilities(
    n: int,
    channel: IDSChannelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-position IDS probabilities induced by a channel profile."""

    multipliers = position_error_multipliers(n, channel)
    pi = np.clip(channel.insertion_prob * multipliers, 0.0, 0.999999)
    pd = np.clip(channel.deletion_prob * multipliers, 0.0, 0.999999)
    total = pi + pd
    too_large = total >= 0.999999
    if np.any(too_large):
        scale = 0.999999 / total[too_large]
        pi[too_large] *= scale
        pd[too_large] *= scale
    ps = np.clip(channel.substitution_prob * multipliers, 1e-12, 0.499999)
    return pi.astype(np.float64), pd.astype(np.float64), ps.astype(np.float64)


def _bin_error_multipliers(n: int, bins: Sequence[float]) -> np.ndarray:
    values = np.asarray(tuple(float(value) for value in bins), dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        return np.ones(n, dtype=np.float64)
    if np.any(values < 0.0):
        raise ValueError("position_error_bins must be non-negative")
    if float(values.max()) == 0.0:
        return np.ones(n, dtype=np.float64)

    positive = values[values > 0.0]
    floor = float(np.median(positive) * 0.1) if len(positive) else 1e-6
    smoothed = np.maximum(values, max(floor, 1e-9))
    if len(smoothed) == n:
        raw = smoothed
    else:
        source_x = np.linspace(0.0, 1.0, len(smoothed), dtype=np.float64)
        target_x = np.linspace(0.0, 1.0, n, dtype=np.float64)
        raw = np.interp(target_x, source_x, smoothed)
    raw = np.clip(raw, 1e-9, None)
    return raw / float(raw.mean())


def aligned_ids_log_likelihood_ratios(
    codeword: np.ndarray,
    channel: IDSChannelConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    bits = np.asarray(codeword, dtype=np.uint8)
    multipliers = position_error_multipliers(len(bits), channel)
    ps = np.clip(
        channel.substitution_prob * multipliers,
        1e-12,
        0.499999,
    )
    pd = np.clip(channel.deletion_prob * multipliers, 0.0, 1.0)
    magnitude = np.log((1.0 - ps) / ps)
    deleted = rng.random(len(bits)) < pd
    flipped = rng.random(len(bits)) < ps
    observed = bits ^ flipped.astype(np.uint8)
    llr = np.where(observed == 0, magnitude, -magnitude).astype(np.float64)
    llr[deleted] = 0.0
    if channel.insertion_prob > 0:
        insertion_prob = np.clip(channel.insertion_prob * multipliers, 0.0, 1.0)
        _ = rng.random(len(bits)) < insertion_prob
    return llr


def _genie_sc_decision_errors(llr: np.ndarray, true_u: np.ndarray) -> np.ndarray:
    values = np.asarray(llr, dtype=np.float64)
    bits = np.asarray(true_u, dtype=np.uint8)
    if values.ndim != 1 or bits.ndim != 1 or len(values) != len(bits):
        raise ValueError("llr and true_u must be one-dimensional arrays of equal length")
    _, _, errors = _genie_sc_node(np.clip(values, -80.0, 80.0), bits)
    return errors


def _genie_sc_node(llr: np.ndarray, true_u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(llr)
    if n == 1:
        decision = 0 if llr[0] >= 0 else 1
        bit = np.asarray(true_u, dtype=np.uint8).copy()
        error = np.array([decision != int(bit[0])], dtype=np.int64)
        return bit, bit.copy(), error

    half = n // 2
    a = llr[:half]
    b = llr[half:]
    left_llr = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
    u_left, x_left, left_errors = _genie_sc_node(left_llr, true_u[:half])
    right_llr = b + (1 - 2 * x_left.astype(np.int8)) * a
    u_right, x_right, right_errors = _genie_sc_node(right_llr, true_u[half:])
    u = np.concatenate((u_left, u_right))
    x = np.concatenate((x_left ^ x_right, x_right))
    return u, x, np.concatenate((left_errors, right_errors))
