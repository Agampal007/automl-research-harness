"""Ensemble: 4 LightGBM models + 1 HistGB model for cross-implementation diversity."""

import time
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier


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

    # Define LightGBM models
    lgb_configs = [
        (dict(n_estimators=1500, learning_rate=0.03, num_leaves=63,
              min_child_samples=20, reg_lambda=1.0, max_bin=255,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
              extra_trees=False), 'eng'),
        (dict(n_estimators=1200, learning_rate=0.04, num_leaves=127,
              min_child_samples=25, reg_lambda=2.0, max_bin=255,
              subsample=0.85, subsample_freq=1, colsample_bytree=0.6,
              extra_trees=False), 'raw'),
        (dict(n_estimators=2000, learning_rate=0.05, num_leaves=63,
              min_child_samples=20, reg_lambda=1.0, max_bin=255,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
              extra_trees=True), 'eng'),
        (dict(n_estimators=1500, learning_rate=0.05, num_leaves=127,
              min_child_samples=30, reg_lambda=1.5, max_bin=255,
              subsample=0.9, subsample_freq=1, colsample_bytree=0.5,
              extra_trees=True), 'raw'),
    ]

    final_models = []
    model_meta = []  # 'lgb-eng', 'lgb-raw', 'hgb-eng', etc.

    # Train LightGBM models
    for i, (cfg, feat_type) in enumerate(lgb_configs):
        elapsed = time.time() - start
        if elapsed > time_budget_s * 0.75:
            print(f"  Time budget hit before LGB model {i}")
            break
        
        X_fit = X_train_eng if feat_type == 'eng' else X_train
        t0 = time.time()
        model = lgb.LGBMClassifier(random_state=seed + i * 7, verbose=-1, n_jobs=4, **cfg)
        model.fit(X_fit, y_train)
        final_models.append(model)
        model_meta.append(f'lgb-{feat_type}')
        print(f"  LGB {i} ({'ET' if cfg.get('extra_trees') else 'std'}-{feat_type}): {time.time()-t0:.1f}s, total={time.time()-start:.1f}s")
        log(i, train_loss=0)

    # Train HistGB model (cross-implementation diversity)
    elapsed = time.time() - start
    if elapsed < time_budget_s * 0.85:
        t0 = time.time()
        hgb = HistGradientBoostingClassifier(
            max_iter=1500,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            max_bins=255,
            random_state=seed + 100,
        )
        hgb.fit(X_train_eng, y_train)
        final_models.append(hgb)
        model_meta.append('hgb-eng')
        print(f"  HGB-eng: {time.time()-t0:.1f}s, total={time.time()-start:.1f}s")
        log(len(final_models)-1, train_loss=0)
    else:
        print("  No time for HGB model")

    n_final = len(final_models)
    elapsed = time.time() - start
    print(f"  Final models: {n_final} ({model_meta}), elapsed={elapsed:.1f}s")

    def predict(X_new):
        X_new_eng = _engineer_features(X_new)
        n = len(X_new)
        batch_size = 50000
        all_proba = np.zeros((n, n_classes), dtype=np.float64)
        for start_i in range(0, n, batch_size):
            end_i = min(start_i + batch_size, n)
            X_batch_raw = X_new[start_i:end_i]
            X_batch_eng = X_new_eng[start_i:end_i]
            batch_proba = np.zeros((end_i - start_i, n_classes), dtype=np.float64)
            for j, model in enumerate(final_models):
                if 'eng' in model_meta[j]:
                    batch_proba += model.predict_proba(X_batch_eng)
                else:
                    batch_proba += model.predict_proba(X_batch_raw)
            all_proba[start_i:end_i] = batch_proba / n_final
        return np.argmax(all_proba, axis=1)

    return predict
