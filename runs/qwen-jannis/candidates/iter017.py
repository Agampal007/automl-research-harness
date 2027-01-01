"""Ensemble with feature-space diversity + neural net for inductive-bias diversity."""

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb


def _engineer_features(X):
    """Add channel ratios and differences to the raw feature matrix."""
    def safe_ratio(a, b):
        return a / (b + 1e-6)
    
    new_features = []
    new_features.append(safe_ratio(X[:, 10], X[:, 11]))
    new_features.append(safe_ratio(X[:, 10], X[:, 12]))
    new_features.append(safe_ratio(X[:, 11], X[:, 12]))
    new_features.append(X[:, 10] - X[:, 11])
    new_features.append(X[:, 10] - X[:, 12])
    new_features.append(X[:, 11] - X[:, 12])
    new_features.append(safe_ratio(X[:, 13], X[:, 14]))
    new_features.append(safe_ratio(X[:, 13], X[:, 15]))
    new_features.append(safe_ratio(X[:, 14], X[:, 15]))
    new_features.append(X[:, 13] - X[:, 14])
    new_features.append(X[:, 13] - X[:, 15])
    new_features.append(X[:, 14] - X[:, 15])
    new_features.append(safe_ratio(X[:, 19], X[:, 10]))
    new_features.append(safe_ratio(X[:, 19], X[:, 11]))
    new_features.append(safe_ratio(X[:, 19], X[:, 12]))
    new_features.append(safe_ratio(X[:, 27], X[:, 10]))
    new_features.append(safe_ratio(X[:, 27], X[:, 11]))
    new_features.append(safe_ratio(X[:, 27], X[:, 12]))
    new_features.append(safe_ratio(X[:, 36], X[:, 10]))
    new_features.append(safe_ratio(X[:, 36], X[:, 11]))
    new_features.append(safe_ratio(X[:, 36], X[:, 12]))
    new_features.append(safe_ratio(X[:, 43], X[:, 10]))
    new_features.append(safe_ratio(X[:, 43], X[:, 11]))
    new_features.append(safe_ratio(X[:, 43], X[:, 12]))
    new_features.append(safe_ratio(X[:, 48], X[:, 10]))
    new_features.append(safe_ratio(X[:, 48], X[:, 11]))
    new_features.append(safe_ratio(X[:, 48], X[:, 12]))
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
    new_features.append(X[:, 16] - X[:, 17])
    new_features.append(X[:, 16] - X[:, 18])
    new_features.append(X[:, 17] - X[:, 18])
    
    new_feats = np.column_stack(new_features).astype(np.float32)
    return np.hstack([X, new_feats]).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, n_features, n_classes, hidden_dims=(256, 128, 64)):
        super().__init__()
        layers = []
        prev = n_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)


def _train_mlp(X_train, y_train, seed, device, time_budget_s, start_time):
    """Train an MLP with cosine schedule. Returns the model or None if time runs out."""
    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    
    # Standardize features for the neural net
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_std = (X_train - mean) / std
    
    X_tensor = torch.FloatTensor(X_std).to(device)
    y_tensor = torch.LongTensor(y_train).to(device)
    
    model = MLP(n_features, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    criterion = nn.CrossEntropyLoss()
    
    batch_size = 512
    n = len(X_tensor)
    max_epochs = 80
    
    model.train()
    for epoch in range(max_epochs):
        if time.time() - start_time > time_budget_s * 0.85:
            break
        # Shuffle
        perm = torch.randperm(n, device=device)
        X_shuf = X_tensor[perm]
        y_shuf = y_tensor[perm]
        
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            X_batch = X_shuf[i:i+batch_size]
            y_batch = y_shuf[i:i+batch_size]
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
    
    model.eval()
    return model, mean, std


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_samples = len(y_train)
    n_classes = len(np.unique(y_train))

    X_train_eng = _engineer_features(X_train)
    print(f"Engineered features: {X_train.shape[1]} -> {X_train_eng.shape[1]}")

    final_models = []
    model_meta = []  # (model, X_type)

    # Train LightGBM on engineered features (reduced to 800 trees to save time)
    if time.time() - start < time_budget_s * 0.4:
        t0 = time.time()
        model = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=63,
            min_child_samples=20, reg_lambda=1.0, max_bin=255,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=seed, verbose=-1, n_jobs=4
        )
        model.fit(X_train_eng, y_train)
        final_models.append(model)
        model_meta.append('eng')
        print(f"  LGB-ENG: {time.time()-t0:.1f}s")
        log(0, train_loss=0)

    # Train LightGBM on raw features
    if time.time() - start < time_budget_s * 0.6:
        t0 = time.time()
        model = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.05, num_leaves=127,
            min_child_samples=30, reg_lambda=2.0, max_bin=255,
            subsample=0.9, subsample_freq=1, colsample_bytree=0.7,
            random_state=seed + 50, verbose=-1, n_jobs=4
        )
        model.fit(X_train, y_train)
        final_models.append(model)
        model_meta.append('raw')
        print(f"  LGB-RAW: {time.time()-t0:.1f}s")
        log(1, train_loss=0)

    # Train HistGB on engineered features
    if time.time() - start < time_budget_s * 0.75:
        t0 = time.time()
        model = HistGradientBoostingClassifier(
            max_iter=600, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0, max_bins=255,
            random_state=seed + 100
        )
        model.fit(X_train_eng, y_train)
        final_models.append(model)
        model_meta.append('eng')
        print(f"  HIST-ENG: {time.time()-t0:.1f}s")
        log(2, train_loss=0)

    # Train MLP on raw features (standardized internally)
    mlp_model = None
    mlp_mean = None
    mlp_std = None
    if time.time() - start < time_budget_s * 0.85:
        t0 = time.time()
        try:
            mlp_model, mlp_mean, mlp_std = _train_mlp(
                X_train, y_train, seed, device, time_budget_s, start
            )
            print(f"  MLP: {time.time()-t0:.1f}s")
            log(3, train_loss=0)
        except Exception as e:
            print(f"  MLP failed: {e}")

    n_final = len(final_models)
    elapsed = time.time() - start
    print(f"  Final tree models: {n_final}, MLP: {mlp_model is not None}, elapsed={elapsed:.1f}s")

    def predict(X_new):
        X_new_eng = _engineer_features(X_new)
        n = len(X_new)
        batch_size = 50000
        all_proba = np.zeros((n, n_classes), dtype=np.float64)
        
        # Count total models (tree + MLP)
        n_total = n_final + (1 if mlp_model is not None else 0)
        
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
            
            # MLP prediction
            if mlp_model is not None:
                X_mlp = ((X_batch_raw - mlp_mean) / mlp_std).astype(np.float32)
                X_tensor = torch.FloatTensor(X_mlp).to(device)
                with torch.no_grad():
                    logits = mlp_model(X_tensor)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                batch_proba += probs.astype(np.float64)
            
            all_proba[start_i:end_i] = batch_proba / n_total
        
        return np.argmax(all_proba, axis=1)

    return predict
