"""Focused 2-model ensemble: std-eng + et-raw, with early stopping to stay within time budget."""

import time
import numpy as np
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

    # Split for early stopping
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_samples)
    n_val = max(1000, int(0.1 * n_samples))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]
    
    X_tr_eng = _engineer_features(X_tr)
    X_val_eng = _engineer_features(X_val)
    print(f"Engineered features: {X_train.shape[1]} -> {X_tr_eng.shape[1]}")

    models = []
    
    # Model 1: Standard LGB on engineered features
    t0 = time.time()
    model1 = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=127,
        min_child_samples=20,
        reg_lambda=1.0,
        max_bin=255,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        extra_trees=False,
        random_state=seed,
        verbose=-1,
        n_jobs=4
    )
    model1.fit(
        X_tr_eng, y_tr,
        eval_set=[(X_val_eng, y_val)],
        eval_metric='multi_error',
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    models.append(('eng', model1))
    best_iter1 = model1.best_iteration_
    print(f"  Model 1 (std-eng): {time.time()-t0:.1f}s, best_iter={best_iter1}, total={time.time()-start:.1f}s")
    log(0, train_loss=0)

    # Check time before model 2
    elapsed = time.time() - start
    remaining = time_budget_s - elapsed - 5  # 5s buffer
    if remaining < 5:
        print(f"  WARNING: only {remaining:.1f}s remaining, skipping model 2")
    else:
        # Model 2: Extra-trees LGB on raw features
        t0 = time.time()
        model2 = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=127,
            min_child_samples=30,
            reg_lambda=1.5,
            max_bin=255,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.5,
            extra_trees=True,
            random_state=seed + 7,
            verbose=-1,
            n_jobs=4
        )
        model2.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric='multi_error',
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        models.append(('raw', model2))
        best_iter2 = model2.best_iteration_
        print(f"  Model 2 (et-raw): {time.time()-t0:.1f}s, best_iter={best_iter2}, total={time.time()-start:.1f}s")
        log(1, train_loss=0)

    elapsed = time.time() - start
    print(f"  Final: {len(models)} models, elapsed={elapsed:.1f}s")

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
            for feat_type, model in models:
                if feat_type == 'eng':
                    batch_proba += model.predict_proba(X_batch_eng)
                else:
                    batch_proba += model.predict_proba(X_batch_raw)
            all_proba[start_i:end_i] = batch_proba / len(models)
        return np.argmax(all_proba, axis=1)

    return predict
