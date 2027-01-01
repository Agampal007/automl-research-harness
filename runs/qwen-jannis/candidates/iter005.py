"""HistGB with max_leaf_nodes (leaf-wise growth) to replicate LightGBM's advantage."""

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_samples = len(y_train)

    # Split off 10% for model selection
    n_val = int(n_samples * 0.1)
    indices = np.random.RandomState(seed).permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    X_tr = X_train[train_idx]
    y_tr = y_train[train_idx]

    # Candidates: use max_leaf_nodes for leaf-wise growth
    # Compare against incumbent's best (max_depth=8) as baseline
    candidates = [
        # Baseline (incumbent best)
        dict(max_iter=500, learning_rate=0.1, max_depth=8, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 31 leaves
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 63 leaves
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 127 leaves
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 63 leaves, more iterations, lower LR
        dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 127 leaves, more iterations, lower LR
        dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        # Leaf-wise: 63 leaves, less regularization
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=10,
             l2_regularization=0.5, max_bins=255),
        # Leaf-wise: 127 leaves, less regularization
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=10,
             l2_regularization=0.5, max_bins=255),
    ]

    best_score = -1
    best_params = candidates[0]
    elapsed = time.time() - start

    for i, params in enumerate(candidates):
        if elapsed > time_budget_s * 0.55:
            break
        model = HistGradientBoostingClassifier(
            random_state=seed, **params
        )
        model.fit(X_tr, y_tr)
        acc = (model.predict(X_val) == y_val).mean()
        log(i, holdout_acc=acc)
        if acc > best_score:
            best_score = acc
            best_params = params
        elapsed = time.time() - start
        print(f"  Candidate {i}: acc={acc:.4f}, params={params}")

    print(f"Best candidate: acc={best_score:.4f}, params={best_params}")

    # Retrain on full data with best params
    final_model = HistGradientBoostingClassifier(
        random_state=seed, **best_params
    )
    final_model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"Final model trained, elapsed={elapsed:.1f}s")

    def predict(X_new):
        return final_model.predict(X_new)

    return predict
