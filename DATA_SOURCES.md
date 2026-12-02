# Data sources and third-party notices

The authors selected cells and discharge records from the five datasets below. This repository contains derived features, reference values, selected time series and predictions for the experiments. The original deposits provide the complete instrument data and the publishers' citation information.

## Dataset attribution

| Source | What was used here | Original deposit and terms |
|---|---|---|
| **XJTU**, Fujin Wang, version V1, 12 April 2024. The accompanying paper is by F. Wang, Z. Zhai, Z. Zhao, Y. Di and X. Chen. | The XJTU capacity and discharge panel, including features and evaluation references for six test cells. | [Zenodo dataset](https://doi.org/10.5281/zenodo.10963339) · [Paper](https://doi.org/10.1038/s41467-024-48779-z) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **KIT**, Matthias Luh and Thomas Blank, 2024. *Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell*. | Partial charge measurements and reference discharges for capacity and SoC evaluation. The test panel comprises 12 cells. | [RADAR4KIT dataset](https://doi.org/10.35097/1947) · [Data paper and usage notes](https://doi.org/10.1038/s41597-024-03831-x) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Wang 2024**, Shuquan Wang, Feng Gao, Hao Tian, Yusen Zhang and Wenjia Pan, version v1, 25 September 2024. *Data for: Accurate state-of-charge estimation for sodium-ion batteries based on a low-complexity model with hierarchical learning*. | Time axes, integrated charge and SoC reference trajectories for 18 drive records and five pulse records. | [Zenodo dataset](https://doi.org/10.5281/zenodo.13836819) · [Paper](https://doi.org/10.1016/j.est.2024.112571) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **TU Berlin**, Jiaqi Yao, 13 August 2024. *Lithium-Ion Battery Drive Cycle Dataset*. | Drive-cycle time series for NMC069. NMC063 and NMC068 were designated development cells. | [TU Berlin dataset](https://doi.org/10.14279/depositonce-21133) · [Dataset rights record](https://depositonce.tu-berlin.de/items/7f68932b-4d43-4f49-a5d8-914b00039f87/full) · [Paper](https://doi.org/10.1016/j.est.2024.114888) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Oxford**, David Howey and Christoph Birkl, version 1, deposited 13 June 2017. *Oxford Battery Degradation Dataset 1*. | Charge-window and discharge features, capacity references and discharge time series. Cells 1 to 4 supply calibration records and cells 5 to 8 supply test records. | [Oxford dataset](https://doi.org/10.5287/bodleian:KO2kdmYGg) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) |

The authors converted measurements into the study's units and feature schema, selected the documented cell splits, integrated current where appropriate, and derived the reference and prediction tables. The original providers retain their rights. For XJTU and KIT, the corresponding public paths include the model input panels in **pi/baseline_source/data**, the regression inputs in **pi/work/regression** and the record tables in **pi/outputs** and **x86_results**. For Wang and TU Berlin, the selected time series are in **pi/work/dynamic_inputs.zip**. The preprocessing and record provenance are in **pi/work/dynamic_prepare.py** and **pi/work/source_audits.json**.

### Oxford reuse

The database derived from the Oxford measurements is available under the Open Database License 1.0. Individual database contents are covered by the Database Contents License 1.0. This includes the Oxford measurements, the selected discharge arrays and records in **pi/work/oxford**, and the Oxford-derived record and reference columns in **pi/outputs/04_***. The preprocessing method and raw MAT file fingerprint are in **pi/work/oxford_prepare.py** and **pi/work/oxford/identity.json**. Oxford data copyright © 2017, The Chancellor, Masters and Scholars of the University of Oxford, and the Oxford Battery Degradation Dataset 1 researchers. [Original dataset notice](pi/work/Oxford_readme.txt)

Please cite the Oxford dataset and the thesis requested by the depositors. Christoph R. Birkl, *Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries*, DPhil thesis, Department of Engineering Science, University of Oxford, 2017. [Dataset DOI](https://doi.org/10.5287/bodleian:KO2kdmYGg) · [Thesis record](https://ora.ox.ac.uk/objects/uuid:7d8ccb9c-1469-4209-9995-5871fc908b54)

## Third-party software and model components

| Component | Use and attribution | Terms |
|---|---|---|
| **llm.asm**, Alexey Fateev, revision 677cd6c893ae884842c21d3776f44d4b0663148d | The battery application uses the x86-64 transformer implementation. The build adapts its numerical input and state extraction, and the study adds application-specific assembly and capacity readouts. The upstream copyright and permission notice travel with the source. | [Pinned source](https://github.com/alesha-pro/llm.asm/tree/677cd6c893ae884842c21d3776f44d4b0663148d) · [Vendored MIT license](third_party/llm.asm/LICENSE) |
| **Qwen3-0.6B**, Qwen team, revision c1899de289a04d12100db370d81485cdf75e47ca | The full model is obtained separately. The KIT and XJTU calibrated head files in **pi/work/inputs/et** include eight vocabulary embedding vectors taken from the pinned model. The study selected these rows, rounded them to half precision and stored them as single-precision numbers alongside its own projections and fitted readout. | [Pinned model](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Apache License 2.0](licenses/Qwen3-Apache-2.0.txt) |

The other inference engines are obtained from their upstream projects. The source revision used for llama.cpp is 074f1f3f730c1d17f34645d62c1859c74bedbdd8. ExecuTorch used release 1.6.0 with the XNNPACK backend. The corresponding notices are provided by their upstream distributions. [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/074f1f3f730c1d17f34645d62c1859c74bedbdd8) · [ExecuTorch](https://github.com/pytorch/executorch/tree/v1.6.0)

These notices identify the rights attached to the datasets and upstream components. The experimental application code, fitted coefficients and newly measured hardware results are separate contributions.

## Recorded hardware provenance

The reference run began on 1 December 2026 at 16:49:56 UTC. The public records use the same board and boot-session aliases across all five measured runs. Run timestamps, CPU and OS details, thread settings, model fingerprints, predictions, latency observations and individual rail readings are retained. The public copy replaces the original host name, boot identifier and machine-local runtime paths. It also omits dynamic loader addresses. These changes affect metadata in the reference summary and four follow-up run summaries.

| Entry | SHA-256 |
|---|---|
| Reference archive summary before the public metadata substitutions | 7cdc6027ed664bf34ba7e34ac1060dc488cf97aa8d95123204a6df1cef173ca4 |
| Public **summary.json** member of **pi/baseline_recorded.zip** | 7baf89a04638954a1f5b2f4d2fb1e2fb6651f6b67b43043c201bf021476f644e |

The ten other members of the reference archive have the same uncompressed bytes as the experimental copy. The replay verifies the public summary hash before recomputing the results.
