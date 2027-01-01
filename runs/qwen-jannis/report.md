# Run report: qwen-jannis

Stopped: reached max_iters=30

![progress](progress.png)

## Headline

| | Validation accuracy | Test accuracy (hidden during the run) |
|---|---|---|
| Seed solution | 0.6283 ± 0.0019 | 0.6309 ± 0.0012 |
| Final incumbent (iteration 21) | 0.7272 ± 0.0002 | 0.7335 ± 0.0011 |
| Gain | +0.0989 | +0.1026 |

Mean ± standard deviation over seeds. The researcher model only ever saw the validation column; the test column measures how much of the gain is real.

## Reference models (same splits, same runner)

| Model | Validation | Test | Fit time |
|---|---|---|---|
| lightgbm_ref | 0.7255 ± 0.0000 | 0.7311 ± 0.0000 | 30s |
| logreg | 0.6419 ± 0.0000 | 0.6453 ± 0.0000 | 11s |
| seed_mlp | 0.6301 ± 0.0013 | 0.6325 ± 0.0033 | 58s |

## Activity

- Experiments: 21 (9 accepted, 8 discarded on the first seed, 4 discarded as within seed noise, 0 failed to run)
- Crashes repaired by the model and then scored: 3
- Data probes: 1
- Model tokens in the final session: 275,496 in, 159,610 out

## Accepted steps

| Iter | Kind | Validation | Test | Hypothesis |
|---|---|---|---|---|
| 0 | baseline | 0.6283 | 0.6309 | Starting point supplied with the harness. |
| 2 | architecture | 0.7131 | 0.7160 | Replacing the MLP with sklearn's HistGradientBoostingClassifier (a GBDT variant) will significantly outperform the neural net on this tabular dataset, likely reaching or exceeding the LightGBM bar of 0.7255. |
| 5 | hparam | 0.7153 | 0.7197 | Using `max_leaf_nodes` (asymmetric/leaf-wise growth) instead of `max_depth` (level-wise growth) in HistGradientBoostingClassifier will close the gap to LightGBM's 0.7255, because LightGBM's leaf-wise strategy is its primary advantage over sklearn's level-wise HistGB. |
| 6 | architecture | 0.7167 | 0.7253 | Ensembling 5 diverse HistGB models (varying tree complexity, learning rate, and regularization) and averaging their softmax outputs will beat the single best model by ~0.005-0.01, closing most of the gap to LightGBM's 0.7255. |
| 7 | features | 0.7190 | 0.7291 | Adding explicit channel-ratio and channel-difference features (derived from what appear to be per-channel image statistics) will give the tree-based models easier splits to find, closing part of the 0.009 gap to LightGBM's 0.7255. |
| 10 | ablation | 0.7199 | 0.7299 | Removing the coordinate-ascent ensemble weight optimization (which overfits to the 10% internal validation split) and using equal weights instead will improve external validation accuracy, because the optimized weights are overfitting to the internal split as evidenced by iter 9's internal val of 0.7222 vs external val of 0.71807. |
| 12 | architecture | 0.7215 | 0.7311 | Adding LightGBM models to the HistGB ensemble will improve validation accuracy because LightGBM's superior binning and split-finding produce models with different error patterns, and the cross-implementation diversity will reduce ensemble variance more than same-implementation diversity. |
| 13 | optimization | 0.7239 | 0.7335 | Removing the internal monitoring split (which wastes ~40% of training time) and instead training all models directly on full data with more iterations will produce stronger individual models and a better ensemble, because the current setup only gets 3 final models in the time budget and they're undertrained relative to what's possible. |
| 16 | features | 0.7254 | 0.7343 | Training half the ensemble on raw features and half on engineered features will improve validation accuracy by ~0.002-0.005, because the raw-feature models discover their own interactions (different error patterns) while the engineered-feature models use pre-computed ones, giving the ensemble feature-space diversity that reduces variance more than same-feature-space diversity. |
| 21 | architecture | 0.7272 | 0.7335 | Adding LightGBM models in `extra_trees` mode (random split thresholds) alongside standard LightGBM models will improve ensemble accuracy by providing genuine algorithmic diversity, since random splits produce different error patterns than optimal histogram splits. |

## Every experiment

| Iter | Kind | Outcome | Val (first seed) | Repairs | Hypothesis |
|---|---|---|---|---|---|
| 2 | architecture | accepted | 0.7135 | 0 | Replacing the MLP with sklearn's HistGradientBoostingClassifier (a GBDT variant) will significantly outperform the neural net on this tabular dataset, likely reaching or exceeding the LightGBM bar of 0.7255. |
| 3 | architecture | rejected_screen | 0.6735 | 0 | Replacing the tree-based model with a small MLP (with batch norm, dropout, and cosine LR schedule) will capture feature interactions that trees miss on this image-like dataset, potentially reaching or exceeding the LightGBM bar of 0.7255. |
| 4 | hparam | rejected_confirm | 0.7142 | 1 | Expanding the HistGB search to include deeper trees (depth 12), more iterations with lower learning rates (1000 iter @ 0.03), and ensembling the top 2-3 configurations will close the gap to LightGBM's 0.7255 by better approximating leaf-wise growth benefits. |
| 5 | hparam | accepted | 0.7148 | 0 | Using `max_leaf_nodes` (asymmetric/leaf-wise growth) instead of `max_depth` (level-wise growth) in HistGradientBoostingClassifier will close the gap to LightGBM's 0.7255, because LightGBM's leaf-wise strategy is its primary advantage over sklearn's level-wise HistGB. |
| 6 | architecture | accepted | 0.7172 | 0 | Ensembling 5 diverse HistGB models (varying tree complexity, learning rate, and regularization) and averaging their softmax outputs will beat the single best model by ~0.005-0.01, closing most of the gap to LightGBM's 0.7255. |
| 7 | features | accepted | 0.7194 | 0 | Adding explicit channel-ratio and channel-difference features (derived from what appear to be per-channel image statistics) will give the tree-based models easier splits to find, closing part of the 0.009 gap to LightGBM's 0.7255. |
| 9 | hparam | rejected_screen | 0.7181 | 0 | Increasing max_iter to 2000-3000 with lower learning rates (0.02-0.04) and adding feature subsampling (70% random subset per model) will improve both individual model quality and ensemble diversity, closing the remaining 0.0065 gap to LightGBM. |
| 10 | ablation | accepted | 0.7193 | 0 | Removing the coordinate-ascent ensemble weight optimization (which overfits to the 10% internal validation split) and using equal weights instead will improve external validation accuracy, because the optimized weights are overfitting to the internal split as evidenced by iter 9's internal val of 0.7222 vs external val of 0.71807. |
| 12 | architecture | accepted | 0.7230 | 0 | Adding LightGBM models to the HistGB ensemble will improve validation accuracy because LightGBM's superior binning and split-finding produce models with different error patterns, and the cross-implementation diversity will reduce ensemble variance more than same-implementation diversity. |
| 13 | optimization | accepted | 0.7239 | 1 | Removing the internal monitoring split (which wastes ~40% of training time) and instead training all models directly on full data with more iterations will produce stronger individual models and a better ensemble, because the current setup only gets 3 final models in the time budget and they're undertrained relative to what's possible. |
| 14 | optimization | rejected_confirm | 0.7244 | 0 | Using early stopping to find the optimal number of iterations and then retraining on full data will produce a stronger single LightGBM model than the current fixed-iteration ensemble, because the current setup wastes time on a weak second model and the first model may be undertrained or overtrained relative to its optimum. |
| 15 | architecture | rejected_screen | 0.7229 | 0 | Replacing one HistGB model with an ExtraTreesClassifier will improve ensemble accuracy because ExtraTrees uses a fundamentally different inductive bias (random split thresholds + bagging vs. optimal histogram splits + boosting), providing more genuine diversity than two GBDT variants with different hyperparameters. |
| 16 | features | accepted | 0.7264 | 0 | Training half the ensemble on raw features and half on engineered features will improve validation accuracy by ~0.002-0.005, because the raw-feature models discover their own interactions (different error patterns) while the engineered-feature models use pre-computed ones, giving the ensemble feature-space diversity that reduces variance more than same-feature-space diversity. |
| 17 | architecture | rejected_confirm | 0.7255 | 0 | Adding a well-tuned MLP (batch norm, dropout, cosine schedule) to the tree-based ensemble will improve validation accuracy by ~0.002-0.004, because the MLP's smooth decision boundaries capture different error patterns than axis-aligned tree splits, providing genuine inductive-bias diversity. |
| 19 | optimization | rejected_confirm | 0.7269 | 0 | Replacing the undertrained 2-model ensemble (1 LGB-ENG + 1 LGB-RAW, with HistGB models never trained due to time budget) with 3 equally-timed LightGBM models using class_weight='balanced' will improve accuracy, because (1) three balanced models are better than one strong + one weak, and (2) the 2% rare class is likely under-predicted without explicit weighting. |
| 21 | architecture | accepted | 0.7268 | 0 | Adding LightGBM models in `extra_trees` mode (random split thresholds) alongside standard LightGBM models will improve ensemble accuracy by providing genuine algorithmic diversity, since random splits produce different error patterns than optimal histogram splits. |
| 22 | optimization | rejected_screen | 0.7250 | 0 | Using n_jobs=8 to halve training time will allow 3 diverse models (std-eng, std-raw, et-eng) to fit within the 60s budget, and the extra extra_trees model will add algorithmic diversity that improves ensemble accuracy over the current 2-model setup. |
| 24 | optimization | rejected_screen | 0.7249 | 0 | Reducing estimators to 700-900 with higher learning rates (0.05-0.07) will allow 3 diverse models (std-eng, std-raw, et-eng) to fit within the 60s budget, and the ensemble diversity gain from a third model will outweigh the per-model quality loss, pushing validation accuracy above 0.72718. |
| 27 | architecture | rejected_screen | 0.7268 | 0 | Adding a HistGradientBoostingClassifier model to the 4-model LightGBM ensemble will improve validation accuracy by providing cross-implementation diversity (different binning and split-finding algorithms) that reduces ensemble error more than same-implementation diversity. |
| 28 | optimization | rejected_screen | 0.7208 | 2 | Training just 2 diverse models (std-eng + et-raw) with the full time budget each (~28s per model) will produce individually stronger models whose ensemble outperforms the current 4-model setup where each model is undertrained due to time pressure. |
| 30 | regularization | rejected_screen | 0.7268 | 0 | Applying `class_weight='balanced'` to the two extra_trees models (while keeping the two standard models unweighted) will improve validation accuracy by ~0.001-0.003, because the 2% minority class (class 0) is likely under-predicted by the unweighted models, and the weighted ET models will compensate while the unweighted standard models maintain performance on majority classes. |
