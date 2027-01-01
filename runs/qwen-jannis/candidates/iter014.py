"""Single LightGBM with early stopping + retrain on full data."""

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

    X_train_eng = _engineer_features(X_train)
    print(f"Engineered features: {X_train.shape[1]} -> {X_train_eng.shape[1]}")

    # Split for early stopping
    n_val = n_samples // 10
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    
    X_tr = X_train_eng[train_idx]
    y_tr = y_train[train_idx]
    X_val = X_train_eng[val_idx]
    y_val = y_train[val_idx]
    
    # Train with early stopping to find optimal iterations
    t0 = time.time()
    model_es = lgb.LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.02,
        num_leaves=255,
        min_child_samples=20,
        reg_lambda=1.0,
        reg_alpha=0.1,
        max_bin=255,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    )
    model_es.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iter = model_es.best_iteration_
    val_acc_es = np.mean(model_es.predict(X_val) == y_val)
    print(f"  Early stopping: best_iter={best_iter}, val_acc={val_acc_es:.5f}, time={time.time()-t0:.1f}s")
    log(0, train_loss=0, holdout_acc=val_acc_es)
    
    # Use best_iter (with a small buffer) for final model
    final_n_estimators = int(best_iter * 1.05)
    print(f"  Final n_estimators: {final_n_estimators}")
    
    # Check time budget
    elapsed = time.time() - start
    remaining = time_budget_s - elapsed
    print(f"  Elapsed: {elapsed:.1f}s, remaining: {remaining:.1f}s")
    
    if remaining < 5:
        # Not enough time for retraining, use the early-stopped model as-is
        # (it was trained on 90% of data, close enough)
        final_model = model_es
        print("  Not enough time for retrain, using early-stopped model")
    else:
        # Retrain on full data with optimal iteration count
        t0 = time.time()
        final_model = lgb.LGBMClassifier(
            n_estimators=final_n_estimators,
            learning_rate=0.02,
            num_leaves=255,
            min_child_samples=20,
            reg_lambda=1.0,
            reg_alpha=0.1,
            max_bin=255,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        final_model.fit(X_train_eng, y_train)
        print(f"  Final model trained in {time.time()-t0:.1f}s")
        log(1, train_loss=0, holdout_acc=val_acc_es)
    
    total_elapsed = time.time() - start
    print(f"  Total elapsed: {total_elapsed:.1f}s")
    
    def predict(X_new):
        X_new_eng = _engineer_features(X_new)
        n = len(X_new_eng)
        batch_size = 50000
        all_proba = np.zeros((n, n_classes), dtype=np.float64)
        for start_i in range(0, n, batch_size):
            end_i = min(start_i + batch_size, n)
            X_batch = X_new_eng[start_i:end_i]
            all_proba[start_i:end_i] = final_model.predict_proba(X_batch)
        return np.argmax(all_proba, axis=1)
    
    return predict
