from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Sequence


DNA_BASES = ("A", "C", "G", "T")


@dataclass(frozen=True)
class ReadRecord:
    read_id: str
    seq: str
    quality: Sequence[int] | None = None
    bucket_id: str | None = None


@dataclass
class PositionErrorStats:
    position: int
    reference_base: str
    matches: int = 0
    substitutions: int = 0
    deletions: int = 0
    observed_bases: Counter[str] = field(default_factory=Counter)

    @property
    def coverage(self) -> int:
        return self.matches + self.substitutions + self.deletions

    @property
    def error_rate(self) -> float:
        return (self.substitutions + self.deletions) / max(self.coverage, 1)


@dataclass(frozen=True)
class ChannelProfile:
    read_count: int
    reference_length: int
    substitution_rate: float
    insertion_rate: float
    deletion_rate: float
    dropout_rate: float
    mean_coverage: float
    coverage_by_position: Sequence[int]
    position_stats: Sequence[PositionErrorStats]


@dataclass(frozen=True)
class BasePosterior:
    position: int
    probabilities: Mapping[str, float]
    deletion_probability: float
    confidence: float
    coverage: int

    @property
    def best_base(self) -> str:
        if not self.probabilities:
            return "N"
        return max(self.probabilities.items(), key=lambda item: item[1])[0]


@dataclass(frozen=True)
class ConsensusResult:
    consensus: str
    posteriors: Sequence[BasePosterior]
    low_confidence_positions: Sequence[int]
    suspected_indel_positions: Sequence[int]
    read_count: int


@dataclass(frozen=True)
class BitLLR:
    bit_index: int
    llr: float
    confidence: float
    erasure: bool


@dataclass(frozen=True)
class SoftSymbol:
    index: int
    hard_value: int | None
    reliability: float
    erasure: bool
    candidates: Sequence[tuple[int, float]]


@dataclass(frozen=True)
class DecodeOutcome:
    success: bool
    payload: bytes | None
    reason: str
    corrected_erasures: int = 0
    trials: int = 0


@dataclass(frozen=True)
class FountainShard:
    shard_id: int
    source_count: int
    total_length: int
    indices: tuple[int, ...]
    data: bytes

