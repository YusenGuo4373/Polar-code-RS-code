"""
长极化码(N=1024) + Plain RS外码 — 统一默认方案
================================================

架构:
  数据 → 分块 → CRC32 → N=1024 Polar → 4×128nt DNA → 通道
  解码: 加权多read IDS LLR → SC → CRC32验证 → Plain RS擦除恢复

优化点:
  - CRC32 (省 50% vs CRC64, 每块多 4B 载荷)
  - IDS Monte Carlo 构造 (精确信息位选择)
  - 加权多 read HMM LLR (利用覆盖度冗余)
  - Plain RS 25% 外码 (消除 Grouped RS 填充浪费)
"""

from __future__ import annotations

import csv, json, time
from dataclasses import dataclass, field, replace
from math import ceil
from pathlib import Path
from typing import Sequence

import numpy as np

from .polar_long_segment import (
    LongPolarConfig,
    LongPolarSegmentCodec,
    construct_nbt17_ids_order,
    _NBT17_CHANNEL_BASE,
    _crc32_remainder,
)
from .channel import transmit_ids, ids_log_likelihood_ratios
from .construction import IDSChannelConfig, gaussian_approximation_order
from .polar import PolarBPCode

from dna_low_noise.rs_codec import ReedSolomonErasureCodec
from dna_low_noise.datatypes import FountainShard

BASES = "ACGT"

# ================================================================
# 配置
# ================================================================

DEFAULT_COVERAGES = (2, 5, 10)
DEFAULT_REPAIR_OVERHEADS = (0.15, 0.25, 0.35)


@dataclass(frozen=True)
class LongPolarRSConfig:
    """长极化码 + RS 外码配置。"""
    # 内码
    polar_n: int = 1024
    polar_k: int = 620
    segment_bases: int = 128          # 每段 DNA 碱基数
    # 外码
    rs_parity_ratio: float = 0.25
    # 构造
    construction_trials: int = 128
    construction_seed: int = 42
    # 仿真
    trials: int = 10
    file_bytes: int = 256
    coverage_values: tuple = DEFAULT_COVERAGES
    repair_overheads: tuple = DEFAULT_REPAIR_OVERHEADS
    seed: int = 20260505
    dropout: float = 0.02

    @property
    def payload_bytes(self) -> int:
        """每块有效载荷 (CRC32 后)。"""
        code = PolarBPCode(n=self.polar_n, k=self.polar_k)
        return code.data_size // 8 - 4  # CRC32 = 4 bytes


# ================================================================
# CRC32 工具
# ================================================================

def append_crc32(data: bytes) -> bytes:
    crc = _crc32_remainder(data)
    return data + crc.to_bytes(4, "little")


def verify_crc32(data_with_crc: bytes) -> bool:
    if len(data_with_crc) < 4:
        return False
    payload = data_with_crc[:-4]
    expected = int.from_bytes(data_with_crc[-4:], "little")
    return _crc32_remainder(payload) == expected


# ================================================================
# 编解码核心
# ================================================================

class LongPolarRSCodec:
    """长极化码(N=1024) + Plain RS 外码完整编解码器。"""

    def __init__(self, config: LongPolarRSConfig):
        self.cfg = config

        # IDS Monte Carlo 构造 (使用缓存)
        print(f"  [构造] IDS MC trials={config.construction_trials}...")
        order = construct_nbt17_ids_order(
            config.polar_n,
            trials=config.construction_trials,
            seed=config.construction_seed,
        )
        self._polar = PolarBPCode(
            n=config.polar_n, k=config.polar_k,
            reliability_order_override=order,
        )
        self._data_bits = self._polar.data_size
        self._payload_bytes = config.payload_bytes
        self._n_segments = config.polar_n // (config.segment_bases * 2)
        self._seg_bits = config.segment_bases * 2

        print(f"  Polar(N={config.polar_n},K={config.polar_k}) "
              f"payload={self._payload_bytes}B "
              f"segments={self._n_segments}×{config.segment_bases}nt")

    @staticmethod
    def _parity_count(source_count: int, parity_ratio: float) -> int:
        if source_count <= 0:
            raise ValueError("source_count must be positive")
        if parity_ratio < 0:
            raise ValueError("parity_ratio must be non-negative")
        if parity_ratio == 0:
            return 0
        return max(1, ceil(source_count * parity_ratio))

    @staticmethod
    def _validate_rs_shape(source_count: int, parity_count: int) -> None:
        total = source_count + parity_count
        if total > 255:
            raise ValueError(
                "Plain GF(256) RS can protect at most 255 source+parity "
                f"blocks; got {source_count}+{parity_count}={total}. "
                "Use grouped RS or split the file into RS windows."
            )

    # ---- 编码 ----

    def encode_block(self, payload: bytes) -> list[str]:
        """编码一个数据块为 DNA 序列列表。

        Parameters
        ----------
        payload : 长度 = payload_bytes 的原始数据

        Returns
        -------
        dna_segments : 长度为 n_segments 的 DNA 字符串列表
        """
        # CRC32 + 极化编码
        protected = append_crc32(payload[:self._payload_bytes])
        bits = np.unpackbits(
            np.frombuffer(protected, dtype=np.uint8)
        ).astype(np.uint8)
        if len(bits) < self._data_bits:
            bits = np.pad(bits, (0, self._data_bits - len(bits)))
        cw, _ = self._polar.encode(bits)

        # 分段 → DNA
        segs = []
        for i in range(0, self.cfg.polar_n, self._seg_bits):
            chunk = cw[i:i + self._seg_bits]
            dna = "".join(
                "ACGT"[(int(chunk[j*2]) << 1) | int(chunk[j*2+1])]
                for j in range(self._seg_bits // 2)
            )
            segs.append(dna)
        return segs

    def encode_file(
        self,
        data: bytes,
        *,
        rs_parity_ratio: float | None = None,
    ) -> tuple[list[list[str]], int, int, int]:
        """编码文件: 分块 → 内码 → Plain RS 外码。

        Returns
        -------
        all_seqs : 外码编码后的所有 DNA 序列 (按 RS 索引组织)
        n_src, n_par, total : RS 参数
        """
        # 分块
        blocks = [
            data[i:i + self._payload_bytes]
            for i in range(0, len(data), self._payload_bytes)
        ]
        if not blocks:
            blocks = [b'\x00' * self._payload_bytes]
        n_src = len(blocks)
        parity_ratio = (
            self.cfg.rs_parity_ratio
            if rs_parity_ratio is None
            else float(rs_parity_ratio)
        )
        n_par = self._parity_count(n_src, parity_ratio)
        self._validate_rs_shape(n_src, n_par)
        total = n_src + n_par

        self._n_src = n_src
        self._n_par = n_par
        self._total = total

        # Plain RS 列级编码 (每字节位置独立)
        rs = ReedSolomonErasureCodec(n_src, n_par)
        rs_blocks = [bytearray(self._payload_bytes) for _ in range(total)]
        for col in range(self._payload_bytes):
            src_col = bytes(
                (blocks[i][col] if col < len(blocks[i]) else 0)
                for i in range(n_src)
            )
            cw = rs.encode(src_col)
            for s in range(total):
                rs_blocks[s][col] = cw[s]

        # 每个 RS 块做长极化码编码
        all_seqs = []
        for s in range(total):
            segs = self.encode_block(bytes(rs_blocks[s]))
            all_seqs.append(segs)

        return all_seqs, n_src, n_par, total

    # ---- 解码 ----

    def decode_block(
        self,
        segment_reads: list[list[str]],
        *,
        pi: float = 0.00066,
        pd: float = 0.00072,
        ps: float = 0.00203,
    ) -> bytes | None:
        """解码一个块 (4 段 noisy reads → 原始载荷)。

        segment_reads[seg_idx] = [noisy_read_1, ...]
        """
        # 加权多 read HMM LLR
        llr = np.zeros(self.cfg.polar_n, dtype=np.float64)
        for si in range(self._n_segments):
            reads = segment_reads[si] if si < len(segment_reads) else []
            llr[si * self._seg_bits:(si + 1) * self._seg_bits] = (
                self._weighted_multi_read_llr(reads, pi, pd, ps)
            )

        try:
            data_bits = self._polar.decode(llr)
            decoded = np.packbits(data_bits.astype(np.uint8)).tobytes()
            if verify_crc32(decoded[:self._payload_bytes + 4]):
                return decoded[:self._payload_bytes]
        except Exception:
            pass
        return None

    def decode_file(
        self,
        labeled_segment_reads: list[list[list[str]]],
        *,
        pi: float = 0.00066,
        pd: float = 0.00072,
        ps: float = 0.00203,
        data_len: int | None = None,
    ) -> bytes | None:
        """解码文件: 内码解码 → CRC32 过滤 → Plain RS 擦除恢复。

        labeled_segment_reads[idx] = [seg0_reads, seg1_reads, seg2_reads, seg3_reads]
        """
        rs = ReedSolomonErasureCodec(self._n_src, self._n_par)

        # Step 1: 每个 RS 块独立做长极化码解码
        recovered = {}
        for idx in range(self._total):
            if idx >= len(labeled_segment_reads):
                continue
            seg_reads = labeled_segment_reads[idx]
            result = self.decode_block(seg_reads, pi=pi, pd=pd, ps=ps)
            if result is not None:
                recovered[idx] = result

        # Step 2: Plain RS 列级恢复
        if len(recovered) < self._n_src:
            return None

        rec_blocks = [bytearray(self._payload_bytes) for _ in range(self._n_src)]
        for col in range(self._payload_bytes):
            syms = [
                recovered[s][col] if s in recovered and col < len(recovered[s])
                else None
                for s in range(self._total)
            ]
            try:
                col_data = rs.decode(syms)
                for i in range(min(self._n_src, len(col_data))):
                    rec_blocks[i][col] = col_data[i]
            except Exception:
                return None
        return b"".join(bytes(b) for b in rec_blocks)

    def _weighted_multi_read_llr(
        self,
        reads: list[str],
        pi: float, pd: float, ps: float,
    ) -> np.ndarray:
        """多 read 共识投票 + BSC LLR (快速准确)。"""
        return LongPolarSegmentCodec._compute_segment_llr(
            self, reads, pi, pd, ps, self._seg_bits,
        )


# ================================================================
# 通道模拟
# ================================================================

def simulate_ids_channel(
    all_seqs: list[list[str]],
    pi: float, pd: float, ps: float,
    coverage: float, dropout: float,
    rng: np.random.Generator,
) -> list[list[list[str]]]:
    """模拟 IDS 通道, 返回 labeled_segment_reads。

    Returns
    -------
    labeled_segment_reads[idx][seg] = [noisy_reads...]
    """
    result = []
    for block_seqs in all_seqs:
        block_reads = []
        for seq in block_seqs:
            if rng.random() < dropout:
                block_reads.append([])
                continue
            reads = []
            for _ in range(rng.poisson(coverage)):
                out = []
                for base in seq:
                    r = rng.random()
                    if r < pd:
                        continue
                    stay = pd + max(0.0, 1.0 - pd - pi)
                    if r < stay:
                        out.append(
                            rng.choice([b for b in BASES if b != base])
                            if rng.random() < ps else base
                        )
                    else:
                        out.append(rng.choice(list(BASES)))
                        out.append(
                            rng.choice([b for b in BASES if b != base])
                            if rng.random() < ps else base
                        )
                if out:
                    reads.append("".join(out))
            block_reads.append(reads)
        result.append(block_reads)
    return result


# ================================================================
# 仿真运行器
# ================================================================

def run_long_polar_simulation(
    codec: LongPolarRSCodec,
    config: LongPolarRSConfig,
    *,
    pi: float = 0.00066,
    pd: float = 0.00072,
    ps: float = 0.00203,
) -> list[dict]:
    """运行长极化码仿真。"""
    rng = np.random.default_rng(config.seed)
    rows = []

    name = f"LongPolar(N={config.polar_n},K={config.polar_k})+PlainRS"

    for repair_oh in config.repair_overheads:
        planned_source_blocks = max(1, ceil(config.file_bytes / codec._payload_bytes))
        planned_parity_blocks = codec._parity_count(
            planned_source_blocks,
            float(repair_oh),
        )
        codec._validate_rs_shape(planned_source_blocks, planned_parity_blocks)
        planned_total_blocks = planned_source_blocks + planned_parity_blocks
        actual_overhead = planned_parity_blocks / planned_source_blocks

        for coverage in config.coverage_values:
            succ = 0
            et_sum = 0.0
            dt_sum = 0.0
            bases_sum = 0.0

            for trial in range(config.trials):
                data = rng.bytes(config.file_bytes)
                try:
                    t0 = time.perf_counter()
                    all_seqs, ns, np_, tt = codec.encode_file(
                        data,
                        rs_parity_ratio=repair_oh,
                    )
                    et_sum += time.perf_counter() - t0
                    bases_sum += sum(
                        sum(len(s) for s in block) for block in all_seqs
                    )

                    labeled = simulate_ids_channel(
                        all_seqs, pi, pd, ps, coverage, config.dropout, rng,
                    )

                    t1 = time.perf_counter()
                    rec = codec.decode_file(
                        labeled, pi=pi, pd=pd, ps=ps,
                        data_len=len(data),
                    )
                    dt_sum += time.perf_counter() - t1

                    if rec is not None and rec[:len(data)] == data:
                        succ += 1
                except Exception:
                    pass

            n = config.trials
            avg_bases = bases_sum / max(n, 1)
            rate = 8 * config.file_bytes / max(avg_bases, 1)
            rows.append(dict(
                scheme=name,
                coverage=coverage,
                repair_overhead=repair_oh,
                actual_repair_overhead=actual_overhead,
                source_blocks=planned_source_blocks,
                parity_blocks=planned_parity_blocks,
                total_blocks=planned_total_blocks,
                successes=succ,
                trials=n,
                recovery_rate=succ / n,
                code_rate=rate,
                mean_bases=avg_bases,
                encode_ms=et_sum / max(n, 1) * 1000,
                decode_ms=dt_sum / max(n, 1) * 1000,
            ))

            bar = "#" * int(succ / n * 20) + "-" * (20 - int(succ / n * 20))
            print(
                f"  cov={coverage:.0f} oh={repair_oh:.0%}"
                f" actual={actual_overhead:.1%}  "
                f"{succ}/{n}  rate={rate:.4f}  {bar}"
            )

    return rows


# ================================================================
# CLI 入口
# ================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="长极化码 + RS 外码仿真")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--file-bytes", type=int, default=256)
    parser.add_argument("--polar-n", type=int, default=1024)
    parser.add_argument("--polar-k", type=int, default=620)
    parser.add_argument("--segment-bases", type=int, default=128)
    parser.add_argument("--rs-parity-ratio", type=float, default=0.25)
    parser.add_argument("--construction-trials", type=int, default=128)
    parser.add_argument("--coverage-values", type=str, default="2,5,10")
    parser.add_argument("--repair-overheads", type=str, default="0.15,0.25,0.35")
    parser.add_argument("--dropout", type=float, default=0.02)
    parser.add_argument("--pi", type=float, default=0.00066)
    parser.add_argument("--pd", type=float, default=0.00072)
    parser.add_argument("--ps", type=float, default=0.00203)
    parser.add_argument("--seed", type=int, default=20260505)
    parser.add_argument("--output-dir", default="outputs/long_polar_rs")
    args = parser.parse_args()

    cfg = LongPolarRSConfig(
        polar_n=args.polar_n, polar_k=args.polar_k,
        segment_bases=args.segment_bases,
        rs_parity_ratio=args.rs_parity_ratio,
        construction_trials=args.construction_trials,
        trials=args.trials, file_bytes=args.file_bytes,
        coverage_values=tuple(float(v) for v in args.coverage_values.split(",")),
        repair_overheads=tuple(float(v) for v in args.repair_overheads.split(",")),
        seed=args.seed, dropout=args.dropout,
    )

    print(f"长极化码 + RS 外码")
    print(f"  N={cfg.polar_n} K={cfg.polar_k} payload={cfg.payload_bytes}B")
    print(f"  分段={cfg.polar_n//(cfg.segment_bases*2)}×{cfg.segment_bases}nt")
    print(f"  外码=Plain RS({cfg.rs_parity_ratio:.0%})")
    print()

    codec = LongPolarRSCodec(cfg)
    rows = run_long_polar_simulation(
        codec, cfg,
        pi=args.pi, pd=args.pd, ps=args.ps,
    )

    out = Path(args.output_dir) / "results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
