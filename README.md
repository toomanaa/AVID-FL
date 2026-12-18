# AVID-FL: Anytime-Valid Identification of Malicious Devices in Federated Learning

Code and results for the paper

> *AVID-FL: Anytime-Valid Identification of Malicious Devices in Federated Learning
> for Software-Defined IoT*, submitted to MDPI *Sensors*.

AVID-FL identifies malicious devices in federated learning (FL) with **testing by
betting** (e-values). Each device has a "wealth" that grows only when its updates are
unusual more often than chance allows. A device is accused when its wealth reaches
N/α, which bounds the probability of ever accusing any honest device by α under the
assumptions stated in the paper. Accusations drive a graduated response in a
software-defined network: rate-limit, restore or isolate the device.

The simulation is written in plain NumPy (no deep-learning framework). The SDN part
uses Mininet, Open vSwitch and an os-ken (OpenFlow 1.3) controller.

## Repository layout

| Path | Content |
|---|---|
| `data.py` | UCI HAR loading (downloads it if missing), one device per person, 80/20 split per person |
| `model.py` | Multilayer perceptron 561-64-6 (ReLU, softmax, cross-entropy), SGD |
| `attacks.py` | Label flipping, sign flipping, scaling, noise, ALIE; persistent, late and on/off timing |
| `detectors.py` | AVID-FL (`EValueDetector`), shared-yardstick version (`EValueDetectorV4`), AVID-FL without betting (`NoBettingDetector`), simple per-round rule, Rahman et al. (2026), FLDetector (Zhang et al., KDD 2022) |
| `run.py` | One FL run with one attack and one detector |
| `sweep.py` | All runs of the paper, in parallel and resumable |
| `make_figures.py` | Main result figures and tables from `results/v6_validation.jsonl` |
| `diagnostics.py` | Calibration and score-distribution analysis (Section "Diagnostics" of the paper) |
| `benchmark.py` | Detector time per round |
| `sdn/` | SD-IoT emulation: topology, controller, FL server and device agents (see `sdn/README_SDN.md`) |
| `results/v6_validation.jsonl` | The 1,235 validation runs reported in the paper (seeds 5-9) |
| `results/sdn/` | Summary and table of the 18 SDN runs on a Raspberry Pi 5 |
| `tests/` | Unit tests for the p-values, betting and reference history |
| `FINDINGS.md` | Notes on the diagnostics that led to the final design |

## Requirements

Python 3.10 or later.
```
pip install -r requirements.txt
```
The paper's simulation runs used Python 3.12.10, NumPy 2.5.4 and Matplotlib 3.11.2
(macOS). To use exactly these versions:
```
pip install numpy==2.5.4 matplotlib==3.11.2
```
The SDN experiment has extra requirements (Linux, root, Mininet, Open vSwitch, os-ken);
see `sdn/README_SDN.md`.

The dataset is the UCI Human Activity Recognition Using Smartphones dataset
(Reyes-Ortiz et al., 2013; CC BY 4.0). It is not included here. On first use,
`data.py` downloads it into `data/`, or you can place the folder `UCI HAR Dataset/`
there yourself.

## Reproducing the paper

**1. One run (about 15 seconds):**
```
python3 run.py --attack alie --timing onoff --detector evalue_fw --frac 0.3 --seed 5
```

**2. All validation runs (seeds 5-9):**
```
python3 sweep.py --seed-offset 5 --seeds 5 --out results/v6_validation.jsonl
```
This runs 5 attacks x 3 timings x 2 fractions x 5 seeds x 8 detectors (including no
defence), plus 35 runs without attack: 1,235 runs in total. Finished runs are saved immediately; if the sweep is stopped, the same
command continues where it left off. The design was developed on seeds 0-4
(`--seed-offset 0`).

**3. Figures and tables:**
```
python3 make_figures.py      # main results, from results/v6_validation.jsonl
python3 diagnostics.py       # calibration diagnostics (about 40 short runs)
python3 benchmark.py         # detector time per round
```
Output goes to `figures/` (PDF, PNG and LaTeX tables). `make_figures.py` can be run
directly on the included `results/v6_validation.jsonl`, without rerunning the sweep.

**4. SD-IoT emulation:** see `sdn/README_SDN.md`.

**5. Unit tests** (about 2 seconds) for the attacker-robust p-values, the betting wealth
(including a check of Ville's inequality on simulated honest devices) and the choice of
each device's reference history:
```
python3 -m unittest discover -s tests -v
```

Floating-point results can differ slightly between platforms, so the same seed may give
slightly different runs on another machine. The paper's runs were made on a MacBook Pro
(13-inch, 2019, Intel Core i5, 8 GB) and, for the SDN part, a Raspberry Pi 5 (8 GB, Raspberry Pi OS based on Debian 13, Python 3.13.5).

## Detector names used in the code

| Option | Meaning in the paper |
|---|---|
| `evalue_fw` | AVID-FL, family-wise threshold N/α (main setting) |
| `evalue` | AVID-FL, per-device threshold 1/α |
| `evalue_v4` | Shared-yardstick version (ablation; "v4" in figures and tables) |
| `nobet` | AVID-FL without betting: same features, own-history comparison and p-values, accuse when p <= α/N in a round (ablation) |
| `perround` | Simple per-round rule with whole-model features (ablation) |
| `rahman` | Rahman et al., IEEE EDGE 2026 |
| `fldetector` | FLDetector, Zhang et al., KDD 2022 |
| `none` | No defence |

## Main settings

α = 0.05, N = 30, f = ⌈0.3N⌉ = 9, history window W = 20, lag ℓ = 20, shrinkage weight
n0 = 10, 12 betting strategies (λ ∈ {0.25, 0.5, 0.75} × b ∈ {0.1, 0.2, 0.3, 0.5}).
20 honest pre-training rounds, then 100 monitored rounds; a device is scored after
5 monitored rounds of history. Attacks start at monitored round 5 (persistent, on/off)
or 40 (late). An attacker accused before its attack starts is counted as an early
accusation, not as identified, and is left out of the delay.

## Citation

If you use this code, please cite the paper (reference to be added after publication).

## License

MIT (see `LICENSE`). The UCI HAR dataset has its own license (CC BY 4.0).
