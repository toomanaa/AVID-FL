# AVID-FL: Anytime-Valid Identification of Malicious Devices in Federated Learning

This repository contains the code and results for the paper *AVID-FL: Anytime-Valid
Identification of Malicious Devices in Federated Learning for Software-Defined IoT*.

## What AVID-FL does

AVID-FL finds malicious devices in federated learning (FL). Each device has a "wealth"
that starts at 1. The wealth grows only when the device's updates are unusual more often
than chance allows. A device is accused when its wealth reaches N/α. Under the
assumptions stated in the paper, the chance of ever accusing any honest device is then
at most α. This method is called **testing by betting** (e-values).

Each accusation drives a network action in a software-defined network: the device is
rate-limited, restored or isolated.

The simulation uses only NumPy. The network part uses Mininet, Open vSwitch and an
os-ken (OpenFlow 1.3) controller.

## Files

| File or folder | What it contains |
|---|---|
| `data.py` | Loads the UCI HAR dataset (downloads it if missing); one device per person |
| `model.py` | Small neural network 561-64-6 (ReLU, softmax, cross-entropy), trained with SGD |
| `attacks.py` | The five attacks and their timing (persistent, late, on/off) |
| `detectors.py` | AVID-FL, the simpler versions used for comparison, Rahman et al. (2026) and FLDetector (2022) |
| `run.py` | One FL run with one attack and one detector |
| `sweep.py` | All runs of the paper, in parallel; it can be stopped and restarted |
| `make_figures.py` | Figures and tables from `results/v6_validation.jsonl` |
| `diagnostics.py` | Calibration analysis |
| `benchmark.py` | Detector time per round |
| `sdn/` | The software-defined network experiment (see `sdn/README_SDN.md`) |
| `results/v6_validation.jsonl` | The 1,235 runs reported in the paper |
| `results/sdn/` | Results of the 18 network runs on a Raspberry Pi 5 |
| `tests/` | Unit tests for the p-values, betting and reference history |
| `FINDINGS.md` | Notes from the development of the method |

## Installation

You need Python 3.10 or later.
```
pip install -r requirements.txt
```
The paper used Python 3.12.10, NumPy 2.5.4 and Matplotlib 3.11.2. To install these exact
versions:
```
pip install numpy==2.5.4 matplotlib==3.11.2
```
The network experiment needs Linux, root access, Mininet, Open vSwitch and os-ken. See
`sdn/README_SDN.md`.

The UCI HAR dataset (Reyes-Ortiz et al., 2013; CC BY 4.0) is not included. `data.py`
downloads it into `data/` the first time. You can also put the folder `UCI HAR Dataset/`
there yourself.

## How to reproduce the results

**1. One run** (about 15 seconds):
```
python3 run.py --attack alie --timing onoff --detector evalue_fw --frac 0.3 --seed 5
```

**2. All runs of the paper** (seeds 5-9, 1,235 runs):
```
python3 sweep.py --seed-offset 5 --seeds 5 --out results/v6_validation.jsonl
```
Each finished run is saved at once. If the sweep stops, run the same command again and it
continues where it stopped. The method was designed on seeds 0-4.

**3. Figures and tables:**
```
python3 make_figures.py      # main results
python3 diagnostics.py       # calibration (about 40 short runs)
python3 benchmark.py         # detector time per round
```
The output goes to `figures/`. You can run `make_figures.py` directly on the included
results file, without running the experiments again.

**4. Network experiment:** see `sdn/README_SDN.md`.

**5. Unit tests** (about 2 seconds):
```
python3 -m unittest discover -s tests -v
```

Results can differ slightly between computers because of floating-point arithmetic. The
paper's runs were made on a MacBook Pro (2019, Intel Core i5, 8 GB). The network runs
were made on a Raspberry Pi 5 (8 GB, Raspberry Pi OS based on Debian 13, Python 3.13.5).

## Detector names

| Name in the code | Name in the paper |
|---|---|
| `evalue_fw` | AVID-FL (main setting, threshold N/α) |
| `evalue` | AVID-FL with a per-device threshold 1/α |
| `evalue_v4` | Shared-yardstick version ("v4" in figures and tables) |
| `nobet` | AVID-FL without betting |
| `perround` | Simple per-round rule |
| `rahman` | Rahman et al. (2026) |
| `fldetector` | FLDetector (Zhang et al., 2022) |
| `none` | No defence |

## Main settings

- α = 0.05, N = 30 devices, at most f = 9 attackers assumed
- History window W = 20 rounds, lag ℓ = 20 rounds, shrinkage weight n0 = 10
- 12 betting strategies: λ ∈ {0.25, 0.5, 0.75} and b ∈ {0.1, 0.2, 0.3, 0.5}
- 20 honest rounds first, then 100 monitored rounds
- A device is scored after 5 monitored rounds
- Attacks start at monitored round 5 (persistent and on/off) or 40 (late)
- An attacker accused before its attack starts is counted as an early accusation, not as found

## Citation

Please cite the paper if you use this code. The full reference will be added after
publication.

## License

MIT (see `LICENSE`). The UCI HAR dataset has its own license (CC BY 4.0).
