import math
from leakcheck import check_features, walk_forward, sma, centered_sma, zscore_full, next_return, momentum
prices = [100 + 5 * math.sin(i / 7) + i * 0.1 for i in range(300)]
feats = {"sma_5": sma, "momentum_3": momentum, "centered_sma_5": centered_sma, "zscore_full": zscore_full, "next_return": next_return}
leaks = check_features(feats, prices)
for n in feats:
    print(f"{'LEAK' if n in leaks else 'ok  '}  {n}" + (f"   (value at step {leaks[n]['step']} changes when the future is hidden)" if n in leaks else ""))
print("\nWalk-forward splits (train, test) with a 5-step gap:")
for tr, te in walk_forward(300, train=150, test=40, gap=5):
    print(f"  train {tr}  test {te}")
