# LongPolar + Plain RS Bundle

This folder is a minimal upload bundle for the long polar code plus Plain
Reed-Solomon outer-code prototype.

## Contents

- `src/dna_bp_code/long_polar_rs.py`: main LongPolar+RS codec and CLI.
- `src/dna_bp_code/polar_long_segment.py`: long polar segment codec helpers.
- `src/dna_bp_code/polar.py`: polar encoder/decoder implementation.
- `src/dna_bp_code/channel.py`: IDS channel and LLR utilities.
- `src/dna_bp_code/construction.py`: IDS reliability-order construction.
- `src/dna_bp_code/polar_decoders.py`: CA-SCL and related polar decoders.
- `src/dna_low_noise/rs_codec.py`: GF(256) RS erasure/error decoder.
- `src/dna_low_noise/gf256.py`: GF(256) arithmetic.
- `src/dna_low_noise/datatypes.py`: lightweight shared dataclasses.
- `tests/test_long_polar_rs.py`: focused tests for the LongPolar+RS path.

## Run Tests

From this folder:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```

If `python` is not on PATH, replace it with your Python executable path.

## Run A Smoke Simulation

```powershell
$env:PYTHONPATH = "src"
python -m dna_bp_code.long_polar_rs --polar-n 64 --polar-k 48 --segment-bases 16 --trials 2 --file-bytes 3 --coverage-values 20 --repair-overheads 0,0.5 --construction-trials 1 --dropout 0 --pi 0 --pd 0 --ps 0 --output-dir outputs/smoke
```

For the default N=1024 path:

```powershell
$env:PYTHONPATH = "src"
python -m dna_bp_code.long_polar_rs --trials 10 --file-bytes 256 --coverage-values 2,5,10 --repair-overheads 0.15,0.25,0.35 --output-dir outputs/long_polar_rs
```

The Plain RS outer code uses GF(256), so one RS window can contain at most 255
source+parity blocks. Larger files need grouped RS or multiple RS windows.
# Polar-code-RS-code
# Polar-code-RS-code
