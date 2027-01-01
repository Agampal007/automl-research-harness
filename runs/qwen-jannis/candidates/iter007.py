"""Ensemble of HistGB models with engineered channel-ratio/difference features."""

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _engineer_features(X):
    """Add channel ratios and differences to the raw feature matrix."""
    # Identify channel groups based on the data structure:
    # Group A (RGB-like means): indices 10, 11, 12 (range 0-255)
    # Group B (RGB-like stds): indices 13, 14, 15 (range 0-107)
    # Group C (RGB-like skews): indices 16, 17, 18 (range ~-100 to 50)
    # Group D (another channel): indices 19, 20, 21, 22, 23, 24
    # Group E (another channel): indices 27, 28, 29, 30, 31, 32
    # Group F (another channel): indices 35, 36, 37, 38, 39, 40
    # Group G (another channel): indices 41, 42, 43, 44, 45, 46
    # Group H (another channel): indices 47, 48, 49, 50, 51, 52
    
    # Safe ratio helper (avoid division by zero)
    def safe_ratio(a, b):
        return a / (b + 1e-6)
    
    new_features = []
    
    # RGB channel ratios (means)
    new_features.append(safe_ratio(X[:, 10], X[:, 11]))   # R/G
    new_features.append(safe_ratio(X[:, 10], X[:, 12]))   # R/B
    new_features.append(safe_ratio(X[:, 11], X[:, 12]))   # G/B
    
    # RGB channel differences (means)
    new_features.append(X[:, 10] - X[:, 11])   # R-G
    new_features.append(X[:, 10] - X[:, 12])   # R-B
    new_features.append(X[:, 11] - X[:, 12])   # G-B
    
    # RGB std ratios
    new_features.append(safe_ratio(X[:, 13], X[:, 14]))   # std_R/std_G
    new_features.append(safe_ratio(X[:, 13], X[:, 15]))   # std_R/std_B
    new_features.append(safe_ratio(X[:, 14], X[:, 15]))   # std_G/std_B
    
    # RGB std differences
    new_features.append(X[:, 13] - X[:, 14])
    new_features.append(X[:, 13] - X[:, 15])
    new_features.append(X[:, 14] - X[:, 15])
    
    # Channel D stats: mean=19, others 20-24
    # Compare channel D mean to RGB means
    new_features.append(safe_ratio(X[:, 19], X[:, 10]))   # D_mean / R_mean
    new_features.append(safe_ratio(X[:, 19], X[:, 11]))   # D_mean / G_mean
    new_features.append(safe_ratio(X[:, 19], X[:, 12]))   # D_mean / B_mean
    
    # Channel E stats: mean=27, others 28-32
    new_features.append(safe_ratio(X[:, 27], X[:, 10]))   # E_mean / R_mean
    new_features.append(safe_ratio(X[:, 27], X[:, 11]))   # E_mean / G_mean
    new_features.append(safe_ratio(X[:, 27], X[:, 12]))   # E_mean / B_mean
    
    # Channel F stats: mean=36, others 37-40 (or 35-40)
    new_features.append(safe_ratio(X[:, 36], X[:, 10]))   # F_mean / R_mean
    new_features.append(safe_ratio(X[:, 36], X[:, 11]))   # F_mean / G_mean
    new_features.append(safe_ratio(X[:, 36], X[:, 12]))   # F_mean / B_mean
    
    # Channel G stats: mean=43, others 41-45 (or 42-46)
    new_features.append(safe_ratio(X[:, 43], X[:, 10]))   # G_mean / R_mean
    new_features.append(safe_ratio(X[:, 43], X[:, 11]))   # G_mean / G_mean
    new_features.append(safe_ratio(X[:, 43], X[:, 12]))   # G_mean / B_mean
    
    # Channel H stats: mean=48, others 47-52
    new_features.append(safe_ratio(X[:, 48], X[:, 10]))   # H_mean / R_mean
    new_features.append(safe_ratio(X[:, 48], X[:, 11]))   # H_mean / G_mean
    new_features.append(safe_ratio(X[:, 48], X[:, 12]))   # H_mean / B_mean
    
    # Normalized features (0-1 range): V1-V9
    # Ratios among normalized features
    new_features.append(safe_ratio(X[:, 0], X[:, 1]))
    new_features.append(safe_ratio(X[:, 0], X[:, 2]))
    new_features.append(safe_ratio(X[:, 1], X[:, 2]))
    new_features.append(X[:, 0] - X[:, 1])
    new_features.append(X[:, 0] - X[:, 2])
    new_features.append(X[:, 1] - X[:, 2])
    
    # V4 and V5 (normalized, ~0.5 mean)
    new_features.append(safe_ratio(X[:, 4], X[:, 5]))
    new_features.append(X[:, 4] - X[:, 5])
    
    # V6 and V7 (normalized)
    new_features.append(safe_ratio(X[:, 6], X[:, 7]))
    new_features.append(X[:, 6] - X[:, 7])
    
    # V8 (small, 0-0.5)
    new_features.append(safe_ratio(X[:, 8], X[:, 0]))
    new_features.append(X[:, 8] - X[:, 0])
    
    # V9 (normalized)
    new_features.append(safe_ratio(X[:, 9], X[:, 1]))
    new_features.append(X[:, 9] - X[:, 1])
    
    # Skew channel ratios (16, 17, 18)
    new_features.append(X[:, 16] - X[:, 17])
    new_features.append(X[:, 16] - X[:, 18])
    new_features.append(X[:, 17] - X[:, 18])
    
    # Combine all
    new_feats = np.column_stack(new_features).astype(np.float32)
    return np.hstack([X, new_feats]).astype(np.float32)


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_samples = len(y_train)
    n_classes = len(np.unique(y_train))

    # Engineer features
    X_train_eng = _engineer_features(X_train)
    print(f"Engineered features: {X_train.shape[1]} -> {X_train_eng.shape[1]}")

    # Split off 10% for model selection / ensemble weight tuning
    n_val = int(n_samples * 0.1)
    indices = np.random.RandomState(seed).permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val = X_train_eng[val_idx]
    y_val = y_train[val_idx]
    X_tr = X_train_eng[train_idx]
    y_tr = y_train[train_idx]

    # Diverse set of configurations
    configs = [
        dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        dict(max_iter=1200, learning_rate=0.03, max_leaf_nodes=31,
             min_samples_leaf=50, l2_regularization=2.0, max_bins=255),
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127,
             min_samples_leaf=10, l2_regularization=0.5, max_bins=255),
        dict(max_iter=600, learning_rate=0.08, max_leaf_nodes=63,
             min_samples_leaf=30, l2_regularization=0.8, max_bins=200),
    ]

    # Train each model and collect val probabilities
    val_probas = []
    for i, cfg in enumerate(configs):
        if time.time() - start > time_budget_s * 0.5:
            break
        model = HistGradientBoostingClassifier(random_state=seed + i, **cfg)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        val_probas.append(proba)
        acc = (np.argmax(proba, axis=1) == y_val).mean()
        log(i, holdout_acc=acc)
        print(f"  Model {i}: val_acc={acc:.4f}")

    # Find optimal ensemble weights via coordinate ascent
    n_models = len(val_probas)
    best_weights = np.ones(n_models) / n_models
    best_ens_acc = (np.argmax(np.mean(val_probas, axis=0), axis=1) == y_val).mean()
    
    for _ in range(30):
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
        model.fit(X_train_eng, y_train)
        final_models.append(model)

    n_final = len(final_models)
    weights = best_weights[:n_final]
    weights = weights / weights.sum()

    elapsed = time.time() - start
    print(f"  Final models trained: {n_final}, elapsed={elapsed:.1f}s")

    def predict(X_new):
        X_new_eng = _engineer_features(X_new)
        n = len(X_new_eng)
        batch_size = 50000
        all_proba = np.zeros((n, n_classes), dtype=np.float64)
        for start_i in range(0, n, batch_size):
            end_i = min(start_i + batch_size, n)
            X_batch = X_new_eng[start_i:end_i]
            batch_proba = np.zeros((end_i - start_i, n_classes), dtype=np.float64)
            for j, model in enumerate(final_models):
                batch_proba += weights[j] * model.predict_proba(X_batch)
            all_proba[start_i:end_i] = batch_proba
        return np.argmax(all_proba, axis=1)

    return predict
