# Diagnostics behind detector v6

Data: real FL runs on UCI HAR (30 devices, 100 monitored rounds after 20 pre-training
rounds), per-device scores logged every round. "Honest calibration" is measured on
honest devices only. Evidence is a valid e-process for an honest device only if
P(p <= b | past) <= b; we report it at b = 0.1.

## 1. Why false accusations happened (v4)

| Component (v4) | P(p<=0.1) | P(hit \| hit last round) | worst honest device |
|---|---|---|---|
| compared with other devices | 0.03-0.10 | 0.13-0.50 | 0.22-0.82 |
| compared with own past, no attack | 0.095-0.10 | 0.11-0.16 | 0.16-0.23 |
| compared with own past, under attack | up to 0.145 | up to 0.34 | up to 0.46 |

Two causes:
1. **Non-IID persistence.** Honest devices with unusual data are unusual every round,
   so comparisons with other devices alone are never calibrated per device.
2. **Shared yardstick contaminated by attackers.** v4 standardized each round with
   the median/MAD of ALL devices. When 30% attackers switch on or off, the yardstick
   moves, and honest devices' own-past p-values move with it. Example, scaling
   on/off: honest P(p<=0.1) = 0.036 in attack-on rounds vs 0.168 in attack-off rounds.
3. (v6 prototype) **Short history.** Measuring a device's own spread from only 5
   warm-up rounds is unreliable: every false accusation of the first v6 prototype
   happened in rounds 10-22. Fixed by shrinking the spread toward the typical spread
   across devices while history is short (empirical Bayes, prior weight 10 rounds).

## 2. Why noise and sign-flip were hard (score distributions)

Separation of attackers vs honest devices (AUC; 0.5 = none; 0 or 1 = perfect):

| Signal | noise | sign-flip |
|---|---|---|
| total update size | 0.50 | 0.54-0.75 |
| last-layer size | **0.00-0.03** | 0.53-0.70 |
| direction, whole model | 0.63-0.82 | 0.71-0.91 |
| direction, last layer | **0.74-0.90** | 0.69-0.91 |
| "too similar to another device" | **0.24** | **0.13-0.40** |

- A random-direction (noise) update spreads its energy evenly over all weights; 98%
  of the weights are in the first layer, so the last layer gets almost nothing, while
  honest updates put a lot of energy there. Noise attackers are therefore perfectly
  identifiable, but by "last layer too SMALL", which a one-sided "too large" size
  score cannot see.
- Noise and sign-flip attackers are "too isolated", the opposite of the one-sided
  "too similar" score designed for ALIE.
- Conclusion: use per-layer features and two-sided deviations.

## 3. Offline comparison on identical runs (19 runs, strict threshold N/alpha = 600)

| | v4 | v6 |
|---|---|---|
| false accusations per run | 0.47 | **0.00** |
| runs with any false accusation | 32% | **0%** |
| honest P(hit \| hit last round), target 0.10 | 0.27 | **0.108** |
| ALIE on/off caught | 0% | **50%** |
| label-flip on/off caught | 6% | **44%** |
| scaling on/off caught | 6% | **39%** |
| noise caught | 0% | **72%** |
| scaling late caught | 17% | **33%** |
| ALIE persistent caught | 78% | **100%** |
| sign-flip persistent caught | 39% | 39% |
| sign-flip on/off caught | 0% | 6% |

v6 settings (window 20, lag 20, shrinkage 10, max over features) were chosen on these
runs, so they must be validated on fresh seeds (`--seed-offset 5`).
