"""Ensemble of HistGB + LightGBM models with engineered features, equal weights."""

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb


def _engineer_features(X):
    """Add channel ratios and differences to the raw feature matrix."""
    def safe_ratio(a, b):
        return a / (b + 1e-6)
    
    new_features = []
    
    # RGB channel ratios (means)
    new_features.append(safe_ratio(X[:, 10], X[:, 11]))
    new_features.append(safe_ratio(X[:, 10], X[:, 12]))
    new_features.append(safe_ratio(X[:, 11], X[:, 12]))
    
    # RGB channel differences (means)
    new_features.append(X[:, 10] - X[:, 11])
    new_features.append(X[:, 10] - X[:, 12])
    new_features.append(X[:, 11] - X[:, 12])
    
    # RGB std ratios
    new_features.append(safe_ratio(X[:, 13], X[:, 14]))
    new_features.append(safe_ratio(X[:, 13], X[:, 15]))
    new_features.append(safe_ratio(X[:, 14], X[:, 15]))
    
    # RGB std differences
    new_features.append(X[:, 13] - X[:, 14])
    new_features.append(X[:, 13] - X[:, 15])
    new_features.append(X[:, 14] - X[:, 15])
    
    # Channel D stats
    new_features.append(safe_ratio(X[:, 19], X[:, 10]))
    new_features.append(safe_ratio(X[:, 19], X[:, 11]))
    new_features.append(safe_ratio(X[:, 19], X[:, 12]))
    
    # Channel E stats
    new_features.append(safe_ratio(X[:, 27], X[:, 10]))
    new_features.append(safe_ratio(X[:, 27], X[:, 11]))
    new_features.append(safe_ratio(X[:, 27], X[:, 12]))
    
    # Channel F stats
    new_features.append(safe_ratio(X[:, 36], X[:, 10]))
    new_features.append(safe_ratio(X[:, 36], X[:, 11]))
    new_features.append(safe_ratio(X[:, 36], X[:, 12]))
    
    # Channel G stats
    new_features.append(safe_ratio(X[:, 43], X[:, 10]))
    new_features.append(safe_ratio(X[:, 43], X[:, 11]))
    new_features.append(safe_ratio(X[:, 43], X[:, 12]))
    
    # Channel H stats
    new_features.append(safe_ratio(X[:, 48], X[:, 10]))
    new_features.append(safe_ratio(X[:, 48], X[:, 11]))
    new_features.append(safe_ratio(X[:, 48], X[:, 12]))
    
    # Normalized features ratios
    new_features.append(safe_ratio(X[:, 0], X[:, 1]))
    new_features.append(safe_ratio(X[:, 0], X[:, 2]))
    new_features.append(safe_ratio(X[:, 1], X[:, 2]))
    new_features.append(X[:, 0] - X[:, 1])
    new_features.append(X[:, 0] - X[:, 2])
    new_features.append(X[:, 1] - X[:, 2])
    
    new_features.append(safe_ratio(X[:, 4], X[:, 5]))
    new_features.append(X[:, 4] - X[:, 5])
    
    new_features.append(safe_ratio(X[:, 6], X[:, 7]))
    new_features.append(X[:, 6] - X[:, 7])
    
    new_features.append(safe_ratio(X[:, 8], X[:, 0]))
    new_features.append(X[:, 8] - X[:, 0])
    
    new_features.append(safe_ratio(X[:, 9], X[:, 1]))
    new_features.append(X[:, 9] - X[:, 1])
    
    # Skew channel differences
    new_features.append(X[:, 16] - X[:, 17])
    new_features.append(X[:, 16] - X[:, 18])
    new_features.append(X[:, 17] - X[:, 18])
    
    new_feats = np.column_stack(new_features).astype(np.float32)
    return np.hstack([X, new_feats]).astype(np.float32)


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_samples = len(y_train)
    n_classes = len(np.unique(y_train))

    X_train_eng = _engineer_features(X_train)
    print(f"Engineered features: {X_train.shape[1]} -> {X_train_eng.shape[1]}")

    # Split off 10% for monitoring
    n_val = int(n_samples * 0.1)
    indices = np.random.RandomState(seed).permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val = X_train_eng[val_idx]
    y_val = y_train[val_idx]
    X_tr = X_train_eng[train_idx]
    y_tr = y_train[train_idx]

    # HistGB configs
    histgb_configs = [
        dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=127,
             min_samples_leaf=20, l2_regularization=1.0, max_bins=255),
        dict(max_iter=1200, learning_rate=0.03, max_leaf_nodes=31,
             min_samples_leaf=50, l2_regularization=2.0, max_bins=255),
    ]

    # LightGBM configs
    lgb_configs = [
        dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
             min_child_samples=20, reg_lambda=1.0, max_bin=255,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
        dict(n_estimators=400, learning_rate=0.1, num_leaves=127,
             min_child_samples=30, reg_lambda=2.0, max_bin=255,
             subsample=0.9, subsample_freq=1, colsample_bytree=0.7),
    ]

    # Train each model and collect val probabilities
    val_probas = []
    
    # Train HistGB models
    for i, cfg in enumerate(histgb_configs):
        if time.time() - start > time_budget_s * 0.4:
            print(f"  Time budget hit, stopping at HistGB model {i}")
            break
        model = HistGradientBoostingClassifier(random_state=seed + i, **cfg)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        val_probas.append(proba)
        acc = (np.argmax(proba, axis=1) == y_val).mean()
        log(i, holdout_acc=acc)
        print(f"  HistGB model {i}: val_acc={acc:.4f}")

    # Train LightGBM models
    for i, cfg in enumerate(lgb_configs):
        if time.time() - start > time_budget_s * 0.55:
            print(f"  Time budget hit, stopping at LightGBM model {i}")
            break
        model = lgb.LGBMClassifier(
            random_state=seed + 100 + i,
            verbose=-1,
            n_jobs=4,
            **cfg
        )
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)
        val_probas.append(proba)
        acc = (np.argmax(proba, axis=1) == y_val).mean()
        log(len(histgb_configs) + i, holdout_acc=acc)
        print(f"  LightGBM model {i}: val_acc={acc:.4f}")

    # Equal weights ensemble
    n_models = len(val_probas)
    ens_proba = np.mean(val_probas, axis=0)
    ens_acc = (np.argmax(ens_proba, axis=1) == y_val).mean()
    print(f"  Equal-weight ensemble: val_acc={ens_acc:.4f} ({n_models} models)")

    # Retrain all models on full data
    elapsed = time.time() - start
    print(f"  Elapsed before final training: {elapsed:.1f}s")

    final_models = []
    final_types = []  # 'histgb' or 'lgb'
    
    for i, cfg in enumerate(histgb_configs):
        if time.time() - start > time_budget_s * 0.85:
            break
        model = HistGradientBoostingClassifier(random_state=seed + i, **cfg)
        model.fit(X_train_eng, y_train)
        final_models.append(model)
        final_types.append('histgb')

    for i, cfg in enumerate(lgb_configs):
        if time.time() - start > time_budget_s * 0.95:
            break
        model = lgb.LGBMClassifier(
            random_state=seed + 100 + i,
            verbose=-1,
            n_jobs=4,
            **cfg
        )
        model.fit(X_train_eng, y_train)
        final_models.append(model)
        final_types.append('lgb')

    n_final = len(final_models)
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
                batch_proba += model.predict_proba(X_batch)
            all_proba[start_i:end_i] = batch_proba / n_final
        return np.argmax(all_proba, axis=1)

    return predict
