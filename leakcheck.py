"""Look-ahead leak checker for time-series RL environments (for example trading envs).

A feature leaks the future if, at step t, its value depends on data after t. We detect it
empirically: recompute every feature on a copy of the data where everything after t is
replaced with garbage. If the value at t changes, the feature looked ahead."""
import random


def truncate_after(series, t, rng):
    return series[: t + 1] + [rng.uniform(-1e6, 1e6) for _ in series[t + 1:]]


def check_features(features, series, probes=20, seed=0):
    """features: name -> fn(series) -> list of values (same length). Returns leaks."""
    rng = random.Random(seed)
    full = {n: f(series) for n, f in features.items()}
    leaks = {}
    for _ in range(probes):
        t = rng.randrange(1, len(series) - 2)
        cut = truncate_after(series, t, rng)
        for n, f in features.items():
            if n in leaks:
                continue
            v = f(cut)[t]
            if v is not None and full[n][t] is not None and abs(v - full[n][t]) > 1e-9:
                leaks[n] = {"step": t, "value_full": full[n][t], "value_truncated": v}
    return leaks


def walk_forward(n, train, test, gap=0):
    """Train/test windows that never overlap and always test on later data."""
    out, start = [], 0
    while start + train + gap + test <= n:
        out.append(((start, start + train), (start + train + gap, start + train + gap + test)))
        start += test
    return out


# --- example features, two of them buggy ---
def sma(series, w=5):
    return [None if i < w - 1 else sum(series[i - w + 1:i + 1]) / w for i in range(len(series))]

def centered_sma(series, w=5):  # BUG: uses future values
    h = w // 2
    return [None if i < h or i + h >= len(series) else sum(series[i - h:i + h + 1]) / w for i in range(len(series))]

def zscore_full(series):  # BUG: normalises with the mean/std of the whole series
    m = sum(series) / len(series)
    s = (sum((x - m) ** 2 for x in series) / len(series)) ** 0.5
    return [(x - m) / s for x in series]

def next_return(series):  # BUG: the label leaked in as a feature
    return [series[i + 1] / series[i] - 1 if i + 1 < len(series) else None for i in range(len(series))]

def momentum(series, k=3):
    return [None if i < k else series[i] / series[i - k] - 1 for i in range(len(series))]
