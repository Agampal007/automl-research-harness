"""Small MLP with batch norm, dropout, and cosine LR schedule for image-like tabular data."""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    start = time.time()
    n_classes = int(y_train.max()) + 1
    n_samples = X_train.shape[0]
    
    # Split for early stopping / model selection
    rs = np.random.RandomState(seed)
    indices = rs.permutation(n_samples)
    n_val = int(n_samples * 0.1)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    
    X_tr = X_train[train_idx]
    y_tr = y_train[train_idx]
    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    
    # Standardize features
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0) + 1e-8
    X_tr_s = (X_tr - mean) / std
    X_val_s = (X_val - mean) / std
    
    # Convert to tensors
    dev = torch.device(device)
    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32, device=dev)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=dev)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=dev)
    
    # Class weights for imbalanced classes
    class_counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    class_weights = n_samples / (n_classes * class_counts)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=dev)
    
    # Model
    model = nn.Sequential(
        nn.Linear(54, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, n_classes),
    ).to(dev)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    
    # DataLoader
    dataset = TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(dataset, batch_size=1024, shuffle=True)
    
    best_val_acc = 0
    best_state = None
    patience = 30
    no_improve = 0
    epoch = 0
    
    while True:
        if time.time() - start > time_budget_s * 0.85:
            break
        
        # Train one epoch
        model.train()
        total_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        epoch += 1
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_pred = val_out.argmax(dim=1)
            val_acc = (val_pred == y_val_t).float().mean().item()
        
        log(epoch, train_loss=total_loss / len(loader), holdout_acc=val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    
    # Retrain on full data with best hyperparams (use same architecture, train a bit more)
    # Actually, let's just use the best model found - retraining on full data with the 
    # same number of epochs that gave best val might help slightly
    # For simplicity, use the best model as-is
    
    model.eval()
    
    def predict(X_new):
        X_new_s = (X_new - mean) / std
        X_new_t = torch.tensor(X_new_s, dtype=torch.float32, device=dev)
        # Batch prediction
        preds = []
        batch_size = 10000
        with torch.no_grad():
            for i in range(0, len(X_new_t), batch_size):
                out = model(X_new_t[i:i+batch_size])
                preds.append(out.argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)
    
    return predict
