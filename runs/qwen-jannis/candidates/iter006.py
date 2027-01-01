"""Ensemble of diverse HistGB models with averaged softmax probabilities."""

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_samples = len(y_train)
    n_classes = len(np.unique(y_train))

    # Split off 10% for model selection / ensemble weight tuning
    n_val = int(n_samples * 0.1)
    indices = np.random.RandomState(seed).permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    X_tr = X_train[train_idx]
    y_tr = y_train[train_idx]

    # Diverse set of configurations
    configs = [
        # Current best: moderate complexity, low LR
        dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        # Higher complexity, higher LR
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        # Lower complexity, more iterations
        dict(max_iter=1200, learning_rate=0.03, max_leaf_nodes=31,
             min_samples_leaf=50, l2_regularization=2.0, max_bins=255),
        # Higher complexity, less regularization
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127,
             min_samples_leaf=10, l2_regularization=0.5, max_bins=255),
        # Moderate, different LR/iter combo
        dict(max_iter=600, learning_rate=0.08, max_leaf_nodes=63,
             min_samples_leaf=30, l2_regularization=0.8, max_bins=200),
    ]

    # Train each model on the training split and collect val probabilities
    val_probas = []
    for i, cfg in enumerate(configs):
        if time.time() - start > time_budget_s * 0.6:
            break
        model = HistGradientBoostingClassifier(random_state=seed + i, **cfg)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        val_probas.append(proba)
        acc = (np.argmax(proba, axis=1) == y_val).mean()
        log(i, holdout_acc=acc)
        print(f"  Model {i}: val_acc={acc:.4f}, cfg={cfg}")

    # Find optimal ensemble weights via simple grid (uniform vs individual)
    # Try uniform average first
    uniform_proba = np.mean(val_probas, axis=0)
    uniform_acc = (np.argmax(uniform_proba, axis=1) == y_val).mean()
    print(f"  Uniform ensemble: val_acc={uniform_acc:.4f}")

    # Try to find better weights with a simple search
    best_weights = np.ones(len(val_probas)) / len(val_probas)
    best_ens_acc = uniform_acc

    # Simple coordinate ascent on weights
    n_models = len(val_probas)
    for _ in range(20):
        improved = False
        for j in range(n_models):
            for delta in [-0.1, 0.1]:
                w = best_weights.copy()
                w[j] = max(0.05, w[j] + delta)
                w = w / w.sum()
                ens_proba = sum(w[k] * val_probas[k] for k in range(n_models))
                acc = (np.argmax(ens_proba, axis=1) == y_val).mean()
                if acc > best_ens_acc:
                    best_ens_acc = acc
                    best_weights = w
                    improved = True
        if not improved:
            break

    print(f"  Optimized ensemble: val_acc={best_ens_acc:.4f}, weights={best_weights}")

    # Retrain all models on full data
    elapsed = time.time() - start
    print(f"  Elapsed before final training: {elapsed:.1f}s")

    final_models = []
    for i, cfg in enumerate(configs):
        if time.time() - start > time_budget_s * 0.85:
            break
        model = HistGradientBoostingClassifier(random_state=seed + i, **cfg)
        model.fit(X_train, y_train)
        final_models.append(model)

    n_final = len(final_models)
    weights = best_weights[:n_final]
    weights = weights / weights.sum()

    elapsed = time.time() - start
    print(f"  Final models trained: {n_final}, elapsed={elapsed:.1f}s")

    def predict(X_new):
        # Batch prediction to handle large inputs
        n = len(X_new)
        batch_size = 50000
        all_proba = np.zeros((n, n_classes), dtype=np.float64)
        for start_i in range(0, n, batch_size):
            end_i = min(start_i + batch_size, n)
            X_batch = X_new[start_i:end_i]
            batch_proba = np.zeros((end_i - start_i, n_classes), dtype=np.float64)
            for j, model in enumerate(final_models):
                batch_proba += weights[j] * model.predict_proba(X_batch)
            all_proba[start_i:end_i] = batch_proba
        return np.argmax(all_proba, axis=1)

    return predict
