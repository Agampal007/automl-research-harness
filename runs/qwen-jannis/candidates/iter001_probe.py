import numpy as np
from scipy import stats

def probe(X_train, y_train):
    n, d = X_train.shape
    classes = np.unique(y_train)
    print(f"Shape: {n} x {d}, classes: {classes}")
    
    # 1. Identify near-duplicate features (correlation > 0.99)
    print("\n=== Near-duplicate features (|corr| > 0.99) ===")
    # Use a subsample for speed
    idx = np.random.RandomState(0).choice(n, min(n, 20000), replace=False)
    Xs = X_train[idx]
    # Standardize for correlation
    Xs_std = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-8)
    corr = np.corrcoef(Xs_std, rowvar=False)
    
    dup_groups = []
    visited = set()
    for i in range(d):
        if i in visited:
            continue
        group = [i]
        for j in range(i+1, d):
            if j not in visited and abs(corr[i, j]) > 0.99:
                group.append(j)
        if len(group) > 1:
            dup_groups.append(group)
            visited.update(group)
    
    for g in dup_groups:
        print(f"  Group: {g} (size {len(g)})")
    
    # Count unique features
    all_in_groups = set()
    for g in dup_groups:
        all_in_groups.update(g)
    print(f"  Total features in dup groups: {len(all_in_groups)}/{d}")
    print(f"  Unique features (not in any dup group): {d - len(all_in_groups)}")
    
    # 2. Per-class means (standardized) to find discriminative features
    print("\n=== Per-class standardized means (top 20 most discriminative) ===")
    mu = X_train.mean(0)
    sd = X_train.std(0) + 1e-8
    X_std = (X_train - mu) / sd
    
    class_means = {}
    for c in classes:
        mask = y_train == c
        class_means[c] = X_std[mask].mean(0)
    
    # Discriminativeness: max - min across classes (range of class means)
    cm = np.array([class_means[c] for c in classes])
    discriminative = cm.max(0) - cm.min(0)
    top_idx = np.argsort(discriminative)[::-1][:20]
    
    print(f"  {'Feat':>4} {'Disc':>6} | ", end="")
    for c in classes:
        print(f"{'c'+str(c):>6}", end=" ")
    print()
    for i in top_idx:
        print(f"  V{i+1:>3} {discriminative[i]:>6.3f} | ", end="")
        for c in classes:
            print(f"{class_means[c][i]:>6.2f}", end=" ")
        print()
    
    # 3. Check if features are truly identical or just similar
    print("\n=== Exact/near-exact duplicates (max |diff| < 0.01) ===")
    for g in dup_groups:
        if len(g) == 2:
            i, j = g[0], g[1]
            max_diff = np.abs(X_train[:, i] - X_train[:, j]).max()
            print(f"  V{i+1} vs V{j+1}: max_diff = {max_diff:.6f}, corr = {corr[i,j]:.6f}")
        elif len(g) > 2:
            # Check pairwise within group
            diffs = []
            for a in range(len(g)):
                for b in range(a+1, len(g)):
                    md = np.abs(X_train[:, g[a]] - X_train[:, g[b]]).max()
                    diffs.append(md)
            print(f"  Group {g}: max pairwise diff = {max(diffs):.6f}")
    
    # 4. Feature importance via simple univariate ANOVA F-statistic
    print("\n=== Top 15 features by ANOVA F-statistic ===")
    f_scores = np.zeros(d)
    for i in range(d):
        groups = [X_train[y_train == c, i] for c in classes]
        # One-way ANOVA F
        all_vals = np.concatenate(groups)
        grand_mean = all_vals.mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
        ss_within = sum(((g - g.mean())**2).sum() for g in groups)
        df_between = len(classes) - 1
        df_within = n - len(classes)
        f_scores[i] = (ss_between / df_between) / (ss_within / df_within)
    
    top_f = np.argsort(f_scores)[::-1][:15]
    for rank, i in enumerate(top_f):
        print(f"  {rank+1:>2}. V{i+1:>3}  F={f_scores[i]:.1f}")
    
    # 5. Check feature scales - how many are on [0,1], how many are large
    print("\n=== Feature scale summary ===")
    ranges = X_train.max(0) - X_train.min(0)
    print(f"  Features with range < 1: {(ranges < 1).sum()}/{d}")
    print(f"  Features with range 1-100: {((ranges >= 1) & (ranges < 100)).sum()}/{d}")
    print(f"  Features with range >= 100: {(ranges >= 100).sum()}/{d}")
    
    # 6. Check for zero-inflation or sparsity
    print("\n=== Sparsity check ===")
    zero_frac = (X_train == 0).mean(0)
    print(f"  Features with >50% zeros: {(zero_frac > 0.5).sum()}/{d}")
    print(f"  Features with >10% zeros: {(zero_frac > 0.1).sum()}/{d}")
