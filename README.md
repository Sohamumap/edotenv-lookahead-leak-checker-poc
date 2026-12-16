# Look-ahead leak checker for time-series RL environments

**An independent proof of concept for edotenv, built by Soham Umap ([Narrator Systems](https://narrator.systems)).**

> I am not affiliated with edotenv. I read your public site and launch post, worked out a problem I think you are likely to face as you grow, and built a small working answer to it. Everything here runs on made-up sample data. Nothing comes from your systems.

## What I understand you do

edotenv builds reinforcement-learning environments for training AI agents on real-world, time-based tasks such as markets and other sequential decision problems.

## The problem I think you face

In time-series environments the most common and most expensive bug is look-ahead: a feature at step t quietly uses data from after t. A centred moving average, a z-score over the whole series, or a label that slipped into the observations all make an agent look brilliant in training and useless in the real world. These leaks are hard to spot by reading code, especially once features pass through several helper functions.

## What this proof of concept does

- Tests every feature empirically: it recomputes the feature on a copy of the data where everything after step t is replaced with garbage, and flags the feature if its value at t changes.
- Needs no knowledge of how a feature is written, so it works on any feature function.
- Catches the three classic leaks in the demo: a centred window, whole-series normalisation and a leaked label, while passing causal features.
- Generates walk-forward train/test splits with a gap, so evaluation always tests on later data.

## How it works

```mermaid
flowchart TD
    A[Time series + feature functions] --> B[Compute features on full data]
    A --> C[Pick random step t]
    C --> D[Replace all data after t with garbage]
    D --> E[Recompute features on the cut data]
    B & E --> F{Value at t changed?}
    F -->|yes| G[LEAK: feature uses the future]
    F -->|no| H[Try more steps]
    H --> C
    H --> I[Causal: safe to use]
    I --> J[Walk-forward splits with gap for evaluation]
```

## Architecture

```mermaid
flowchart LR
    DATA[(Price / event series)] --> LC[leakcheck.check_features]
    FE[Feature registry] --> LC
    LC --> REP[Leak report]
    REP --> CI[Environment release gate]
    DATA --> WF[leakcheck.walk_forward] --> EVAL[Agent evaluation]
```

## Run it

Needs Python 3.10 or newer. No other packages are needed except `pytest` for the tests.

```bash
python3 demo.py          # runs the end-to-end demo on the sample data
python3 -m pytest -q     # runs the tests (3 passed)
```

## Demo output

```text
ok    sma_5
ok    momentum_3
LEAK  centered_sma_5   (value at step 198 changes when the future is hidden)
LEAK  zscore_full   (value at step 198 changes when the future is hidden)
LEAK  next_return   (value at step 198 changes when the future is hidden)

Walk-forward splits (train, test) with a 5-step gap:
  train (0, 150)  test (155, 195)
  train (40, 190)  test (195, 235)
  train (80, 230)  test (235, 275)
```

## What's in the repo

| File | What it does |
|---|---|
| `leakcheck.py` | Leak probe, walk-forward splits and five example features, three of them buggy |
| `demo.py` | Runs the probe on a made-up price series |
| `tests/` | Tests that causal features pass, leaky ones are caught and splits never overlap |

## What I inferred, and the limits

I inferred this from edotenv building RL environments for time-based tasks. I don't know your feature pipeline; this probe treats features as black boxes, so it should drop in wherever features are computed. The price series is synthetic.

This is a starting point, sized to show the approach in an afternoon's read, not a finished product. In a real engagement I would build it against your actual stack, data and edge cases.

## Work with me

I'm Soham Umap, founder of [Narrator Systems](https://narrator.systems). I build practical AI agents and automation, and I'd be glad to take this further with your team, whether that means hardening this idea, building something adjacent, or a written review of where your product could improve.

- Website: [narrator.systems](https://narrator.systems)
- GitHub: [@Sohamumap](https://github.com/Sohamumap)
