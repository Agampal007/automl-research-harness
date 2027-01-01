import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_classes = int(y_train.max()) + 1
    n_samples = len(y_train)

    # Split for model selection (10% holdout)
    n_val = int(n_samples * 0.1)
    indices = np.random.RandomState(seed).permutation(n_samples)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    X_tr = X_train[train_idx]
    y_tr = y_train[train_idx]

    # Expanded search: deeper trees, more iterations, lower LR
    candidates = [
        dict(max_iter=500, learning_rate=0.1, max_depth=8, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        dict(max_iter=800, learning_rate=0.05, max_depth=10, min_samples_leaf=20,
             l2_regularization=0.5, max_bins=255),
        dict(max_iter=500, learning_rate=0.1, max_depth=12, min_samples_leaf=30,
             l2_regularization=1.0, max_bins=255),
        dict(max_iter=1000, learning_rate=0.03, max_depth=8, min_samples_leaf=20,
             l2_regularization=1.0, max_bins=255),
        dict(max_iter=300, learning_rate=0.15, max_depth=6, min_samples_leaf=50,
             l2_regularization=2.0, max_bins=255),
    ]

    results = []
    for i, params in enumerate(candidates):
        if time.time() - start > time_budget_s * 0.45:
            break
        model = HistGradientBoostingClassifier(random_state=seed, **params)
        model.fit(X_tr, y_tr)
        proba_val = model.predict_proba(X_val)
        acc = (np.argmax(proba_val, axis=1) == y_val).mean()
        results.append((acc, params))
        log(i, holdout_acc=acc)
        print(f"  Candidate {i}: acc={acc:.4f}, params={params}")

    # Sort by validation accuracy
    results.sort(key=lambda x: -x[0])
    print(f"Best candidate: acc={results[0][0]:.4f}")

    # Ensemble top 2-3 configs, trained on full data
    top_n = min(3, len(results))
    ensemble_models = []
    for acc, params in results[:top_n]:
        if time.time() - start > time_budget_s * 0.92:
            break
        m = HistGradientBoostingClassifier(random_state=seed, **params)
        m.fit(X_train, y_train)
        ensemble_models.append(m)
        print(f"  Ensemble model trained: acc={acc:.4f}, elapsed={time.time()-start:.1f}s")

    if not ensemble_models:
        # Fallback: train one model
        m = HistGradientBoostingClassifier(random_state=seed, **results[0][1])
        m.fit(X_train, y_train)
        ensemble_models = [m]

    def predict(X_new):
        X_new = np.asarray(X_new, dtype=np.float32)
        # Batch for memory safety
        batch_size = 50000
        proba_sum = np.zeros((len(X_new), n_classes), dtype=np.float64)
        for m in ensemble_models:
            for s in range(0, len(X_new), batch_size):
                e = min(s + batch_size, len(X_new))
                proba_sum[s:e] += m.predict_proba(X_new[s:e])
        proba_avg = proba_sum / len(ensemble_models)
        return np.argmax(proba_avg, axis=1)

    return predict
