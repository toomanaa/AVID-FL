"""Poisoning attacks and their timing.

Update-level attacks transform the honest update u of a malicious client.
'label_flip' is a data-level attack (handled in run.py). 'alie' (A Little Is
Enough, Baruch et al. 2019) needs the colluders' mean/std, computed jointly.
"""
import numpy as np

ATTACKS = ["label_flip", "sign_flip", "scaling", "noise", "alie"]
TIMINGS = ["persistent", "late", "onoff"]


def active(t, timing, start=5, late_start=40, period=5):
    if timing == "persistent":
        return t >= start
    if timing == "late":
        return t >= late_start
    if timing == "onoff":
        return t >= start and ((t - start) // period) % 2 == 0
    raise ValueError(timing)


def apply(attack, U_mal, rng, scale=10.0, alie_z=1.0):
    """U_mal: (m, d) honest updates of the active malicious clients."""
    if attack == "sign_flip":
        return -U_mal
    if attack == "scaling":
        return scale * U_mal
    if attack == "noise":                     # random direction, same norm (norm-stealthy)
        R = rng.normal(size=U_mal.shape).astype(np.float32)
        return R / np.linalg.norm(R, axis=1, keepdims=True) * np.linalg.norm(U_mal, axis=1, keepdims=True)
    if attack == "alie":                      # colluding, stealthy shift of every coordinate
        mu, sd = U_mal.mean(0), U_mal.std(0)
        return np.repeat((mu - alie_z * sd)[None, :], len(U_mal), 0)
    return U_mal                              # label_flip: already poisoned via data
