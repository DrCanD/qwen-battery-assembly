# Repeat the measurements on a Raspberry Pi 5

The NASM executable in this study runs on x86-64. The physical Pi 5 measurements use ARM64 llama.cpp, NumPy regression and ExecuTorch/XNNPACK. Each timed request starts with a prepared measurement row and ends when the client receives SoC and SoH. To verify published numbers on a laptop, run `python replay.py` from the repository root.

## Board and inputs

Run the commands below on the Pi from the root of a fresh clone unless a step names an export host. The study used a Pi 5 Model B running 64-bit Debian 12. Have four accessible cores, a working `taskset` and `vcgencmd pmic_read_adc`. The power samples pair current and voltage readings across 12 supply rails. The worker's resident memory and the rail readings cover different boundaries. Keep the board free of other benchmark jobs during measurement.

Use Python 3.11 with the numerical dependencies in `requirements-replay.txt`. The ExecuTorch test also needs a C++17 compiler and compatible ARM64 packages. From a virtual environment:

```sh
python -m pip install -r requirements-replay.txt
python pi/battery_pi.zip verify
vcgencmd pmic_read_adc
```

The input archive checked by `verify` contains the 1,473 XJTU and 168 KIT test rows, with their fixed order and capacity references. The dynamic pass uses `pi/work/dynamic_inputs.zip`. The held-out regression rows and fitted coefficients are under `pi/work/regression/`. The Oxford run uses the feature rows and measured trajectories under `pi/work/oxford/`. These four experiments can start from the prepared inputs.

To inspect the transformation from instrument records, use `pi/work/dynamic_prepare.py` and `pi/work/oxford_prepare.py`. The former expects the original Wang and TU Berlin CSVs plus the corresponding frozen development/test bundles under `pi/work/inputs/{wang,tu}/`. The latter expects the Oxford MAT file at `pi/work/Oxford.mat` and uses SciPy. The expected Oxford MAT SHA-256 is `a8f0b928f4ea77d7ba98b97194b78cc77336f2338fee8b57573d043f0cf26781`. Run preparation in a separate working copy if you want to retain the archived inputs for byte comparison.

## Baseline and model

Download the study's [ARM64 model archive](https://drive.google.com/file/d/1xb9vxqGJkAjiT48vTx2LTZVP1wNyitif/view). Keep the tar file intact. It includes the exact Q8 GGUF, ARM64 executable and readout heads. The launcher verifies the following digests against its input lock.

| File | SHA-256 |
| --- | --- |
| `ARM64_Qwen_Batarya.tar` | `6e90d954d3564d0838dd0cd41f328d5d1fba98978fb3c1c6b4eb8fdef4ee6db7` |
| `battery-qwen-q8.gguf` | `302d667e892b66fba517ae32c83ba7fae584dc7b0decf193883ef3aeda0205a0` |

```sh
python pi/battery_pi.zip auto --archive /path/to/ARM64_Qwen_Batarya.tar --new
run_id=$(python -c "import json,pathlib; print(json.loads((pathlib.Path.home()/'qwen_pi5_batarya/latest.json').read_text())['id'])")
python pi/battery_pi.zip status "$run_id"
```

The launcher starts a background worker and prints its directory. Repeat the status command until its `status` field is `complete`. The readiness check can download a checksum-verified private glibc package if the board's installed glibc is too old. The deployment for subsequent experiments is recorded in `~/qwen_pi5_batarya/deployment.json`.

Create a run directory for the new measurements and export the completed baseline:

```sh
mkdir -p board-runs
python pi/battery_pi.zip export "$run_id" > "board-runs/baseline-$run_id.zip"
```

## Four follow-up experiments

Each `run_board.py` call runs in the foreground and needs a new destination directory. Keep the baseline ZIP and the following results together.

1. **Initial SoC during a drive.** The two passes share the input and reference trajectory. The second pass starts two percentage points lower. The scoring command checks every pair of raw trajectories and writes group statistics to `01_dinamik_ozet.csv`. The run also retains record-level errors and the full raw and bounded SoC arrays.

   ```sh
   python pi/run_board.py dynamic board-runs/dynamic
   python pi/work/audit_dynamic.py board-runs/dynamic
   ```

2. **Partial-charge regression.** The driver first checks predictions against the Colab references. It records single-request latency separately from repeated inference for energy, which runs for at least 30 seconds per condition.

   ```sh
   python pi/run_board.py regression board-runs/regression
   ```

3. **ExecuTorch/XNNPACK.** On a compatible export host, extract the exact GGUF from the ARM64 tar into the path shown below. The export environment requires Python 3.11, CPU PyTorch 2.15.0, ExecuTorch 1.6.0 with export support, NumPy and the GGUF reader. The export expands Q8 weights to FP32, builds 28 block programs and records their digests. On the Pi, install the matching CPU runtime in the interpreter that runs the board command. Stage the exported programs in memory-backed storage to reproduce the study's storage condition. The 28 files alone occupy about 1.76 GB.

   ```sh
   # Export host, repository root
   tar -xOf /path/to/ARM64_Qwen_Batarya.tar ARM64_Qwen_Batarya/battery-qwen-q8.gguf > pi/work/inputs/et/battery-qwen-q8.gguf
   python pi/work/et_export.py
   # Copy pi/work/et_blocks/ to the Pi, including export_check.csv.

   # Pi, repository root (adjust this path to the transferred directory)
   python pi/run_board.py executorch board-runs/executorch --blocks /dev/shm/et_blocks
   ```

   The Pi verifies every program, checks two predefined examples per dataset against the Colab outputs, and runs both the transported NASM readout and the readout fitted for ExecuTorch. Software export or CPU wheel differences can prevent byte agreement. The accuracy and timing phases begin only after the recorded checks pass.

4. **Oxford transfer.** Both estimators receive the same target capacity measurements at budgets of 0, 2, 4, 8 and 16. The first command runs the models on the Pi. The second applies the frozen protocol and writes the per-record, per-cell and aggregate errors alongside the new capacity predictions.

   ```sh
   python pi/run_board.py oxford board-runs/oxford
   python pi/work/oxford_score.py board-runs/oxford
   ```

## Compare the fresh runs

```sh
python pi/work/combined.py \
    --baseline "board-runs/baseline-$run_id.zip" \
    --regression board-runs/regression \
    --executorch board-runs/executorch \
    --output board-runs/comparison
```

`Pi5_dogruluk_hucreleri.csv` contains the per-cell errors. `Pi5_dogruluk_ozeti.csv` gives each cell equal weight. `Pi5_donanim_ozeti.csv` reports p50 and p95 latency, worker peak resident memory, and gross and idle-adjusted energy. The fresh board values will depend on the operating system, scheduling, thermal conditions and power supply. If you need input energy for the whole board, use an independent input meter.
