# Estimating Battery State with Qwen3-0.6B in x86-64 Assembly

This repository accompanies *A Small Language Model in x86-64 Assembly for Battery State Estimation* by İsmail Can Dikmen and Aybars Yunusoğlu. It contains the battery-specific NASM code, the two comparison runtimes, the direct regression and the recorded predictions and power samples used in the study.

The estimator reads voltage, current and temperature measurements from the preceding charge and the first five minutes of discharge. Qwen3-0.6B uses these measurements to estimate usable capacity. That estimate gives the state of health (SoH). The state of charge (SoC) is updated from the starting charge and the measured current, so subsequent updates can reuse the same capacity. The assembly program ran on x86-64. On the physical Raspberry Pi 5, the same workload was evaluated with ARM64 llama.cpp, ExecuTorch/XNNPACK and direct regression.

[![DOI](https://zenodo.org/badge/github/1480504857.svg)](https://doi.org/10.5281/zenodo.24745215)


## Reproduce the reported numbers

The quickest route is the [Colab notebook](https://colab.research.google.com/github/DrCanD/qwen-battery-assembly/blob/main/Battery_Replay.ipynb). Select a CPU runtime and run all cells. For a local run, clone this repository and run the following commands in a Python 3.11 environment.

```sh
git clone https://github.com/DrCanD/qwen-battery-assembly.git
cd qwen-battery-assembly
python -m pip install -r requirements-replay.txt
python replay.py
```

The replay recomputes errors from individual predictions and energy from measured supply-rail samples. It also executes the fitted direct regression on the held-out inputs. Once the repository and Python packages are present, it runs offline without a Pi or a model download. To check just the two accuracy panels and the Pi resource measurements, run `python replay.py x86 pi`.

| Check | What is reproduced |
| --- | --- |
| `x86` | Six estimator configurations on the same 1,473 XJTU and 168 KIT test records. Errors are averaged within each cell before cells are given equal weight. |
| `pi` | Accuracy for four estimator configurations and timing, peak resident memory and gross and idle-adjusted energy for 16 dataset, method and thread combinations. |
| `dynamic` | Paired SoC trajectories on 43 Wang and TU Berlin records. Each pair uses identical current and reference values. The two starting charges differ by two percentage points. |
| `regression` | A fresh evaluation of the fitted partial-charge and telemetry regressions, checked against predictions made on the Pi. |
| `oxford` | Cell-level SoC and SoH errors on four held-out Oxford cells at budgets of 0, 2, 4, 8 and 16 target capacity measurements. |

## Reference results

Mean absolute errors below are in **percentage points**. The table gives equal weight to each of the six XJTU test cells and each of the twelve KIT test cells.

| Implementation | XJTU SoC | XJTU SoH | KIT SoC | KIT SoH |
| --- | ---: | ---: | ---: | ---: |
| x86-64 NASM, Qwen Q8 | 0.445 | 0.769 | 0.401 | 0.685 |
| Pi 5, llama.cpp Q8 | 0.451 | 0.773 | 0.375 | 0.659 |
| Pi 5, direct regression | 0.222 | 0.395 | 0.079 | 0.125 |

On the Pi, four-thread llama.cpp took about 359 ms per prepared request. The timing starts when the client sends a prepared row to a worker with the model loaded and ends when the client receives both outputs. Gross energy was 2.03 to 2.18 J per request across twelve monitored power rails. The study did not measure total energy at the board input.

Before the estimated SoC was limited to its display range, the two-point starting offset persisted at every sample in the paired driving test. On the Oxford transfer test, direct regression gave smaller SoC and SoH errors on each test cell at every matched calibration budget.

## Run the experiments again

- [x86-64 and Colab](docs/x86.md) covers the numerical notebooks, dataset preparation, NASM build and runtime comparisons. The source commits, model revision and calibration selections are recorded in [the experiment locks](colab_sources/locks/).
- [Raspberry Pi 5](docs/raspberry-pi.md) covers the reference ARM64 deployment, fresh predictions, hardware measurements and the four follow-up experiments. New latency and energy measurements require the physical board.
- [Data sources and attribution](DATA_SOURCES.md) identifies the original datasets, the transformations applied to the included records and the terms for the upstream materials.

## Find the implementation

| Path | Contents |
| --- | --- |
| [colab_sources/assembly](colab_sources/assembly/) | Battery input projections, assembly entry point, capacity readout, model fitting and transfer controls. Begin with [battery.asm](colab_sources/assembly/battery.asm) and [build_native.py](colab_sources/assembly/build_native.py). |
| [third_party/llm.asm](third_party/llm.asm/) | Upstream transformer source used for the assembly build. |
| [colab_sources/runtimes](colab_sources/runtimes/) | llama.cpp interface, ExecuTorch export and x86 comparison code. |
| [x86_results](x86_results/) | Per-record predictions, cell summaries, timing and transfer comparisons from the x86 experiments. |
| [pi/work](pi/work/) | Prepared model inputs, regression weights and experiment drivers. |
| [pi/outputs](pi/outputs/) | Physical measurements, calibration records, per-cell results and dynamic error tables. |

## License and citation

The authors' experiment code is available under the [MIT License](LICENSE). The upstream assembly engine, Qwen model components and processed battery datasets retain the terms listed in [Data sources and attribution](DATA_SOURCES.md).

Use GitHub's **Cite this repository** menu or the [citation metadata](CITATION.cff). When reporting a reproduction, record the Git commit and the model revision alongside the platform and thread count. Please also cite the original datasets you use.
