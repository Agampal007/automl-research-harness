"""Control: the reference LightGBM given about 2.5 times the work (lower learning rate, more trees).

The LightGBM reference trains for about 30 seconds. A researcher's ensemble may run past the nominal
60-second budget (runs are killed only after the 90-second grace period), so this checks how much of a
win over the reference is simply more training. Same settings as baselines/lightgbm_ref.py otherwise.
"""

from lightgbm import LGBMClassifier


def fit(X_train, y_train, *, seed, device, time_budget_s, log):
    model = LGBMClassifier(
        n_estimators=1250, learning_rate=0.04, num_leaves=255,
        min_sum_hessian_in_leaf=1.0, random_state=seed, verbose=-1,
    )
    model.fit(X_train, y_train)
    return model.predict
