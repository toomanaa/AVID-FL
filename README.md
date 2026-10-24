# AVID-FL: Anytime-Valid IDentification of malicious devices in Federated Learning

Code for the paper *AVID-FL: Anytime-Valid Identification of Malicious Devices in
Federated Learning for Software-Defined IoT* (under preparation for MDPI *Sensors*).

Detects malicious devices in federated learning with **testing by betting (e-values)**,
building on Rahman et al. (IEEE EDGE 2026). Dataset: UCI HAR (30 people = 30 devices).
Pure NumPy, no PyTorch.

## Status
- Working: data loading, FL simulation, 5 attacks x 3 timings, proposed detector,
  baselines: Rahman et al. (2026), FLDetector (Zhang et al., KDD 2022),
  per-round ablation, no defense.
- Detector design (v6), see FINDINGS.md for the diagnostics behind it:
  per-layer update profile (size, direction vs the median update, distance to the
  nearest device), each feature measured against the device's OWN recent history
  (shrunk toward the typical spread while history is short), two-sided
  atypicality, attacker-robust ranking across devices, testing by betting.
- `evalue_v4` keeps the previous design as an ablation (shared yardstick).
- Known weak spot: sign-flip attacks that switch on and off.

## Setup on the Mac (once)
```
cd ~/evfl                      # this folder
python3 -m venv venv && source venv/bin/activate
pip install numpy matplotlib
```
Put the dataset so that this folder exists: `data/UCI HAR Dataset/` (with `train/` and `test/`).
If it is missing, the code downloads it automatically.

## Run
Every new Terminal window:
```
source ~/venvs/evfl/bin/activate
cd <your evfl folder>
```

One run (about 15 seconds):
```
python3 run.py --attack sign_flip --detector evalue_fw --frac 0.3
```

Full experiment for the paper (all attacks, timings, 20% and 30% attackers,
6 detectors, 5 seeds; uses all CPU cores). `caffeinate -i` keeps the Mac awake:
```
caffeinate -i python3 sweep.py
```
- Each finished run is saved to `results/results.jsonl` immediately, with an ETA.
- You can stop it (Ctrl+C) and run the same command again: saved runs are skipped.
- At the end a summary table is printed. Print it again any time with
  `python3 sweep.py --table`.

Smaller pieces (examples):
```
python3 sweep.py --quick                                   # a few minutes
python3 sweep.py --detectors evalue_fw,rahman,fldetector   # only these detectors
python3 sweep.py --attacks sign_flip,alie --fracs 0.3 --seeds 3
```

## Options
- `--attack`: label_flip, sign_flip, scaling, noise, alie, none
- `--timing`: persistent (from round 5), late (from round 40), onoff (5 on / 5 off)
- `--detector`: evalue (per-device guarantee), evalue_fw (guarantee over all devices),
  evalue_v4 (ablation: previous design), rahman (Rahman et al. 2026),
  fldetector (Zhang et al. 2022), perround (ablation, no memory), none
- `--frac`: fraction of malicious devices (default 0.2 = 6 of 30)
- `--pretrain`: honest pre-training rounds before monitoring (default 20)
- `--max-frac`: largest share of malicious devices the detector must tolerate (default 0.3)

## Table columns
TPR = share of attackers caught; falseAcc = honest devices wrongly accused;
delay = rounds from attack start to accusation; malAgg = malicious updates that got
into the model; acc = final test accuracy.

## Files
- `data.py`: dataset loading and one-device-per-person split
- `model.py`: small neural network (561 -> 64 -> 6) in NumPy
- `attacks.py`: the attacks and their timing
- `detectors.py`: proposed e-value detector and the baselines
- `run.py`: one FL run;  `sweep.py`: the full grid (parallel, resumable)
- `cache/`, `results/`: created automatically (not uploaded to GitHub)

Dataset citation: Anguita et al., ESANN 2013; UCI HAR, DOI 10.24432/C54S4K (CC BY 4.0).
