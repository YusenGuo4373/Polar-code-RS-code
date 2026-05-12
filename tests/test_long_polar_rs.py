import unittest
from unittest.mock import patch

import numpy as np

from dna_bp_code.long_polar_rs import (
    LongPolarRSCodec,
    LongPolarRSConfig,
    run_long_polar_simulation,
)


class LongPolarRSTests(unittest.TestCase):
    def _small_codec(self) -> LongPolarRSCodec:
        config = LongPolarRSConfig(
            polar_n=64,
            polar_k=48,
            segment_bases=16,
            rs_parity_ratio=0.25,
            construction_trials=1,
            file_bytes=3,
            coverage_values=(1.0,),
            repair_overheads=(0.0,),
            dropout=0.0,
        )
        with patch(
            "dna_bp_code.long_polar_rs.construct_nbt17_ids_order",
            return_value=np.arange(config.polar_n),
        ):
            return LongPolarRSCodec(config)

    def test_encode_file_uses_requested_repair_overhead(self):
        codec = self._small_codec()

        _, source, parity, total = codec.encode_file(b"abc", rs_parity_ratio=0.0)
        self.assertEqual((source, parity, total), (3, 0, 3))

        _, source, parity, total = codec.encode_file(b"abc", rs_parity_ratio=0.5)
        self.assertEqual((source, parity, total), (3, 2, 5))

    def test_plain_rs_limit_is_reported_before_encoding(self):
        codec = self._small_codec()

        with self.assertRaisesRegex(ValueError, "at most 255"):
            codec.encode_file(bytes(255), rs_parity_ratio=0.1)

    def test_zero_noise_roundtrip_without_rs_parity(self):
        codec = self._small_codec()
        data = b"abc"
        all_seqs, _, _, _ = codec.encode_file(data, rs_parity_ratio=0.0)
        reads = [[[segment] for segment in block] for block in all_seqs]

        recovered = codec.decode_file(reads, pi=0.0, pd=0.0, ps=0.0)

        self.assertIsNotNone(recovered)
        self.assertEqual(recovered[: len(data)], data)

    def test_simulation_rows_report_actual_overhead(self):
        config = LongPolarRSConfig(
            polar_n=64,
            polar_k=48,
            segment_bases=16,
            construction_trials=1,
            trials=1,
            file_bytes=3,
            coverage_values=(1.0,),
            repair_overheads=(0.0, 0.5),
            dropout=0.0,
        )
        with patch(
            "dna_bp_code.long_polar_rs.construct_nbt17_ids_order",
            return_value=np.arange(config.polar_n),
        ):
            codec = LongPolarRSCodec(config)

        rows = run_long_polar_simulation(
            codec,
            config,
            pi=0.0,
            pd=0.0,
            ps=0.0,
        )

        self.assertEqual([row["parity_blocks"] for row in rows], [0, 2])
        self.assertEqual([row["total_blocks"] for row in rows], [3, 5])
        self.assertEqual([row["actual_repair_overhead"] for row in rows], [0.0, 2 / 3])


if __name__ == "__main__":
    unittest.main()
