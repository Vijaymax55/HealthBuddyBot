"""Measure accuracy on unique records the model has not seen (5-fold cross-validation)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from healthbot import load_records, new_model


def keep_some(X, count, rng):
    """Keep only a few of each person's symptoms, as in a real chat."""
    out = np.zeros_like(X)
    for i, row in enumerate(X):
        present = np.flatnonzero(row)
        out[i, rng.choice(present, min(count, len(present)), replace=False)] = 1
    return out


def main():
    X, y = load_records()
    X, y = X.to_numpy(), y.to_numpy()
    results = {name: [] for name in ("All symptoms", "4 symptoms", "3 symptoms", "2 symptoms")}
    for fold, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
        model = new_model().fit(X[train], y[train])
        rng = np.random.default_rng(fold)
        for name in results:
            seen = X[test] if name[0] == "A" else keep_some(X[test], int(name[0]), rng)
            order = np.argsort(-model.predict_proba(seen), axis=1)
            hit = model.classes_[order[:, :3]] == y[test][:, None]
            results[name].append((hit[:, 0].mean(), hit.any(axis=1).mean()))
    print(f"{len(y)} unique records, {len(set(y))} conditions")
    for name, values in results.items():
        first, top3 = np.mean(values, axis=0)
        print(f"{name:13} first match {first:.0%}   in top 3 {top3:.0%}")


if __name__ == "__main__":
    main()
