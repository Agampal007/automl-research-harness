"""3 LightGBM models with class weighting, evenly timed, on mixed feature spaces."""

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

    # 3 LightGBM models, evenly timed, with class weighting
    # Model 0: LGB on engineered features, moderate complexity
    # Model 1: LGB on raw features, different complexity
    # Model 2: LGB on engineered features, different complexity
    
    configs = [
        # (X_type, lgb_params)
        ('eng', dict(n_estimators=700, learning_rate=0.05, num_leaves=63,
                     min_child_samples=20, reg_lambda=1.0, max_bin=255,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8)),
        ('raw', dict(n_estimators=700, learning_rate=0.05, num_leaves=127,
                     min_child_samples=30, reg_lambda=2.0, max_bin=255,
                     subsample=0.85, subsample_freq=1, colsample_bytree=0.7)),
        ('eng', dict(n_estimators=700, learning_rate=0.04, num_leaves=95,
                     min_child_samples=25, reg_lambda=1.5, max_bin=255,
                     subsample=0.75, subsample_freq=1, colsample_bytree=0.85)),
    ]

    final_models = []
    model_meta = []

    for i, (x_type, cfg) in enumerate(configs):
        elapsed = time.time() - start
        # Leave ~5s for the last model's training
        remaining_budget = time_budget_s - elapsed - 5
        if remaining_budget < 5:
            print(f"  Time budget hit before model {i}")
            break
        
        t0 = time.time()
        X_fit = X_train_eng if x_type == 'eng' else X_train
        model = lgb.LGBMClassifier(
            random_state=seed + i * 10,
            verbose=-1,
            n_jobs=4,
            class_weight='balanced',
            **cfg
        )
        model.fit(X_fit, y_train)
        final_models.append(model)
        model_meta.append(x_type)
        print(f"  Model {i} ({x_type}): {time.time()-t0:.1f}s, total={time.time()-start:.1f}s")
        log(i, train_loss=0)

    n_final = len(final_models)
    elapsed = time.time() - start
    n_eng = sum(1 for m in model_meta if m == 'eng')
    n_raw = sum(1 for m in model_meta if m == 'raw')
    print(f"  Final: {n_final} models ({n_eng} eng, {n_raw} raw), elapsed={elapsed:.1f}s")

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
                if model_meta[j] == 'eng':
                    batch_proba += model.predict_proba(X_batch_eng)
                else:
                    batch_proba += model.predict_proba(X_batch_raw)
            all_proba[start_i:end_i] = batch_proba / n_final
        return np.argmax(all_proba, axis=1)

    return predict
