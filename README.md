# automl-research-harness

An LLM acts as the ML researcher; this harness is the lab it works in. Given a
dataset with a locked validation and test split, the model inspects the data,
writes a hypothesis and a complete training script, and the harness runs it on
the local GPU, scores it, and feeds the result back. Regressions are discarded,
crashes are sent back to be repaired, and the loop continues unattended until
it converges.

The interesting part of a system like this is not getting a model to emit
PyTorch. It is making the loop's conclusions trustworthy when nobody is
watching. That is what most of the code is for.

## A real run

Forest Covertype (581k rows, 54 features, 7 classes), 60 seconds of training per
run on a laptop RTX 5090, with a local 27B open-weights model
(`qwen/qwen3.8-27b` served by LM Studio) as the researcher. Full artefacts are in
[`runs/qwen-covertype`](runs/qwen-covertype): the journal, every file the model
wrote, and the generated [report](runs/qwen-covertype/report.md).

![progress](runs/qwen-covertype/progress.png)

| | Validation accuracy | Test accuracy (hidden during the run) |
|---|---|---|
| Seed solution (plain MLP) | 0.9145 ± 0.0048 | 0.9125 ± 0.0056 |
| Final incumbent after 26 iterations | 0.9662 ± 0.0001 | 0.9649 ± 0.0001 |
| Gain | +0.0517 | +0.0524 |
| Reference: logistic regression | 0.7269 | 0.7227 |
| Reference: hand-configured LightGBM | 0.9709 ± 0.0004 | 0.9702 ± 0.0002 |

What happened, read straight from the journal:

- **20 experiments ran: 8 accepted, 12 discarded.** Ten were dropped after one
  seed and two more passed the first seed but were rejected on confirmation
  because the gain was inside the seed noise (iterations 19 and 26). Without the
  confirmation step both would have become the incumbent.
- **The gain is real.** The test split the researcher never saw moved by
  +0.0524 against +0.0517 on validation, so 26 rounds of selecting on
  validation did not overfit it.
- **The first accepted experiment crashed twice before it ran.** The model's
  switch from the MLP to gradient boosting raised an exception, then tripped
  the static check; both errors were fed back and the third version was scored
  and accepted.
- **It did not beat the reference.** The researcher cut the error rate from 8.6%
  to 3.4% but stopped short of a hand-configured LightGBM at 2.9%. Its strategy
  was sound and narrow: it abandoned the MLP at once, then climbed tree capacity
  and regularisation one parameter at a time. It tried a neural model once more
  (iteration 22, 0.919) and never ran a data probe or proposed a new
  architecture. That is a property of this researcher model, and the reason the
  backend is pluggable.
- **One harness bug surfaced and is visible in the log.** Six of the first nine
  iterations are empty: the local model spent its whole output budget on hidden
  reasoning and returned no code. The loop skipped them and stopped itself after
  three in a row. The fix (cap reasoning effort, detect truncation) is in
  `harness/llm.py`, and the same run directory was then resumed from its
  journal, which is why the iteration numbers continue from 10.

The seed solution scores slightly differently each time it is run (0.9145 in
this run, 0.9081 in the reference table, 0.9292 in the run below). Training is
cut off by wall-clock time, so the same seed does not complete the same number
of steps twice.

## A second run, after changing what the researcher is told

The first run exposed two gaps in the loop rather than in the model: the
researcher was never told what a good score looks like, and nothing made it
look at the data. Two changes followed:

- **A bar.** The validation scores of the reference models go into the prompt,
  and every turn states how far the incumbent is from the strongest one. Test
  scores stay in the file.
- **Probe first.** The first turn of a new run must be a data probe. An
  experiment proposed before any probe is sent back, twice at most, so a model
  that will not comply cannot stall the run.

Same model, same budget, fresh run directory:
[`runs/qwen-covertype-v2`](runs/qwen-covertype-v2)
([report](runs/qwen-covertype-v2/report.md)).

![progress](runs/qwen-covertype-v2/progress.png)

| | Run 1 | Run 2 (bar + probe first) |
|---|---|---|
| Final validation accuracy | 0.9662 | 0.9687 ± 0.0005 |
| Final test accuracy (hidden) | 0.9649 | 0.9680 ± 0.0003 |
| Gap to LightGBM on test (0.9702) | 0.0053 | 0.0022 |
| Experiments (accepted) | 20 (8) | 21 (6) |
| Data probes | 0 | 1 |
| Kinds of accepted step | model swap, then hyperparameters | features, architecture, optimisation |
| Iterations lost to unusable replies | 6 | 2 |

- **The research looks different.** The probe printed per-class feature
  statistics, and the first experiment used them: elevation × wilderness and
  elevation × soil interaction features, justified by what the probe showed.
  From there the model kept the neural network and improved it (wider layers,
  residual blocks, a lower peak learning rate) where run 1 dropped it at once.
- **It read its own training curves.** Iteration 15 found a bug in the
  incumbent's learning-rate schedule, a cosine that ran past π and climbed
  again, from the dip it caused in the logged hold-out accuracy. Fixing it was
  worth +0.0027.
- **It tested the obvious alternative and the gate rejected it.** Iterations 7
  and 8 tried gradient boosting and a boosting + MLP ensemble, naming the
  0.9709 bar as the reason. Both scored below the incumbent and were discarded.
- **The confirmation step earned its place again.** Iteration 22 scored 0.9696
  on the first seed, the best single number of the run, then 0.9533 on the
  second. It was rejected.
- **It still did not beat the reference.** It ended 0.0022 short on test,
  against 0.0053 in run 1, then stopped after eight
  experiments without a gain.

This is one run per condition, with a starting point that itself moves between
runs, so the table shows a change in behaviour and not a measured effect size.
The difference in final accuracy is small enough to be run-to-run variation.
What is not noise is the content of the journal: the first run contains no
probe and no feature engineering, and the second contains both.

## A second dataset: Jannis

Covertype has named features with an obvious meaning, and a strong tree model is the expected
answer. To check that the loop is not tuned to one dataset, the third run uses Jannis from the
OpenML AutoML benchmark: 83,733 rows, 54 anonymised numeric features and 4 classes, one of them 2%
of the rows. Nothing says what the features are. Same model, budget and loop as run 2 (the bar and
the probe-first rule), with references scored on these splits:
[`runs/qwen-jannis`](runs/qwen-jannis) ([report](runs/qwen-jannis/report.md)).

![progress](runs/qwen-jannis/progress.png)

| | Validation accuracy | Test accuracy (hidden during the run) | Training time per run |
|---|---|---|---|
| Seed solution (plain MLP) | 0.6283 ± 0.0019 | 0.6309 ± 0.0012 | 58 s |
| Final incumbent (iteration 21 of 30) | **0.7272 ± 0.0002** | **0.7335 ± 0.0011** | 72.6-75.1 s |
| Reference: logistic regression | 0.6419 | 0.6453 | 11 s |
| Reference: hand-configured LightGBM | 0.7255 | 0.7311 | 30 s |
| Control: the same LightGBM with 2.5x the trees at a lower learning rate | 0.7246 | 0.7297 | 53 s |

- **For the first time, the researcher beat the reference, and on the test split too.** The final
  ensemble scores 0.7335 on test against LightGBM's 0.7311, having only ever seen validation scores.
  Both Covertype runs ended below LightGBM.
- **The probe read structure into anonymous features.** It saw the features fall into groups of
  three on a 0-255 scale, took them for image colour channels, and iteration 7 added ratios and
  differences between them (+0.0023 on validation). Whether Jannis really comes from images is not
  documented; the features helped either way.
- **Most of the gain came from mixing tree learners.** HistGB in place of the MLP, leaf-wise
  growth, an ensemble of five, then LightGBM added to it, half the ensemble on raw features and half
  on engineered ones, and finally LightGBM's random-threshold mode for diversity. A neural network
  was tried twice: alone it scored 0.6735 (iteration 3), and as an ensemble member its gain was
  within seed noise (iteration 17).
- **It caught its own overfitting.** Iteration 9 tuned the ensemble weights on an internal split
  and scored 0.7222 there but 0.7181 on validation; iteration 10 went back to equal weights as an
  ablation, and that was accepted.
- **The win used more training time.** The final ensemble trains for 72.6-75.1 seconds, past the
  nominal 60-second budget (the runner only kills a run after a further 90 seconds), and its own
  time check stops it after two models. LightGBM trains for 30. To
  see whether time alone explains the gap, a control gives the same LightGBM 2.5 times the trees at
  a lower learning rate: it trained for 53 seconds and scored lower, not higher (0.7246 and 0.7297).
  That is one setting and still short of 73 seconds, so it does not rule out a better-tuned
  LightGBM, but simply training this one for longer does not close the gap.
- **The last accepted step did not carry over to test.** Iteration 16 had the best test score of
  the run (0.7343); iteration 21 raised validation to 0.7272 but test fell to 0.7335, a difference
  within the seed noise. Thirty rounds of selection on one validation split is where this would
  start to show.
- **8 of 30 iterations were lost to truncated replies**, 6 of them in the last 13. The local
  server counts the model's reasoning against the 10,000-token reply limit, and as the file it
  rewrites each turn grew to 6.6 KB, more replies ran out before the code block closed. A larger
  limit or context window is the obvious change; it was not tested here.

```bash
python -m harness prepare --dataset jannis
python -m harness baselines --data-dir data/jannis --out runs/baselines-jannis.json
python -m harness run --run-dir runs/qwen-jannis --data-dir data/jannis \
    --baselines runs/baselines-jannis.json --backend lmstudio --model qwen/qwen3.8-27b
python -m harness baselines --data-dir data/jannis --out runs/jannis-controls.json \
    --solutions "baselines/controls/*.py"
```

## How the loop works

```
            ┌────────────────────────── journal.jsonl (append-only state) ◄────────┐
            ▼                                                                      │
   researcher model ──► hypothesis + full training file                            │
            ▲                    │                                                 │
            │             static check (import allowlist, no file/process/net)     │
   error + traceback             │                                                 │
   (up to 2 repairs)             ▼                                                 │
            └──── crash ◄── subprocess: fit(X_train, y_train) -> predict           │
                                 │   scrubbed env, hard timeout, process-tree kill │
                                 ▼                                                 │
                    parent scores predictions on validation                        │
                                 │                                                 │
                 seed 0 beats incumbent mean? ── no ──► discard ──────────────────►┤
                                 │ yes                                             │
                         run remaining seeds                                       │
                                 │                                                 │
              mean gain > max(min_delta, seed noise)? ── no ──► discard ──────────►┤
                                 │ yes                                             │
                          new incumbent ──────────────────────────────────────────►┘
```

Each turn the model sees the incumbent's code, the reference scores it is
trying to beat, a one-line-per-experiment log of everything tried so far, the
loss curve and output of its last experiment, and the data probes it ran. A new
run opens with a mandatory probe. It replies with a hypothesis, a category
(architecture, loss, features, optimization, regularization, ablation, hparam)
and one Python file. The run ends after `--patience` experiments without an
accepted gain, at `--max-iters`, at `--max-hours`, or when the model itself
says it is done.

## What keeps the results honest

- **The candidate never sees held-out data.** Generated code receives only the
  training arrays and returns a `predict` function. A trusted runner applies it
  to the validation and test features, and the parent process does the scoring.
  Labels for both splits live in a directory that is never passed to the child.
- **The researcher never sees test scores.** Every run is also scored on a test
  split, stored under a `hidden` key in the journal, and read only by the report
  generator. The report then shows validation and test side by side, so
  overfitting to the validation split through many rounds of selection is
  visible instead of assumed away. A test in the suite checks that no test
  score ever appears in a prompt.
- **One lucky seed is not an improvement.** A candidate is screened on one
  seed. If it beats the incumbent's mean it is re-run on two more, and it is
  accepted only when the mean gain exceeds both a floor and the standard error
  of the difference between the two sets of seeds. Three seeds make this a
  coarse filter, not a significance test; it exists to stop the incumbent
  ratcheting upward on noise.
- **Reference models go through the same runner.** Logistic regression and
  LightGBM are scored on the same splits with the same code path, so the final
  number has something to be compared against. The reference is configured to
  be a fair one: LightGBM's default `min_sum_hessian_in_leaf` makes the
  multiclass loss diverge on this dataset (0.58 accuracy), so it is raised.

## What keeps it running for hours

- **The journal is the only state.** Every outcome is appended and fsynced to
  `journal.jsonl`. Kill the process at any point and `run` with the same
  `--run-dir` resumes from the last completed iteration.
- **Crashes are repaired, not fatal.** A static-check failure, exception,
  timeout or malformed prediction array is returned to the model with the
  traceback, up to two times per experiment. What still fails is logged as a
  failed experiment and the loop moves on.
- **Runs cannot hang.** Each training run gets a wall-clock budget and is
  killed with its whole process tree if it overshoots the budget plus a grace
  period.
- **Model outages are survivable.** Transient backend errors are retried with
  exponential backoff; a fatal one (bad key, server gone) stops the run cleanly
  with state intact. Unusable replies and unexpected harness errors skip the
  iteration rather than end the run.

## Running it

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e ".[dev]"

python -m harness prepare                # download Covertype, write the fixed splits
python -m harness baselines              # score the reference models
```

With a local model served by LM Studio (or any OpenAI-compatible server):

```bash
python -m harness run --run-dir runs/qwen --backend lmstudio --model qwen/qwen3.8-27b
```

With Claude (reads `ANTHROPIC_API_KEY` from the environment):

```bash
python -m harness run --run-dir runs/claude --backend anthropic
```

Useful flags: `--max-iters 30`, `--patience 8`, `--budget 60` (training seconds
per run), `--max-hours 8`, `--baselines FILE` (reference scores to show the
researcher; ignored if they were measured on a different dataset) and
`--no-probe` (drop the probe-first rule). `python -m harness report --run-dir runs/qwen`
rebuilds the report at any time, including while a run is in progress.

A run directory contains `journal.jsonl`, every file the model wrote under
`candidates/`, and `report.md` with `progress.png`.

### Bringing your own dataset

Call `harness.data.write_dataset(out_dir, X, y, name=..., feature_names=...,
description=...)` with a feature matrix and integer class labels. It writes the
stratified splits in the layout the harness expects; pass the directory as
`--data-dir`. The task is multiclass classification scored by accuracy.

## Layout

| Path | Role |
|---|---|
| `harness/agent.py` | The research loop and the accept/discard flow |
| `harness/sandbox.py` | Static check, subprocess execution, timeout, output validation |
| `harness/runner.py` | Trusted entry point inside the child process |
| `harness/scoring.py` | Held-out scoring and the acceptance rule |
| `harness/journal.py` | Append-only state and replay |
| `harness/prompts.py` | Researcher prompt and reply parsing |
| `harness/llm.py` | Backends: OpenAI-compatible local server, Claude API |
| `harness/report.py` | Report and chart; the only reader of test scores |
| `baselines/` | Seed solution and reference models |
| `tests/` | Unit tests and a full loop driven by a scripted model |

## Limits

- The sandbox is a guardrail against sloppy generated code, not a security
  boundary. The static check blocks the obvious routes to the file system,
  processes and network, but the child runs as the same user. Against code you
  do not trust, run the child in a container.
- The test split is hidden from the researcher but it is still one split.
  Report numbers are point estimates over three seeds.
- Experiments are compared at a fixed wall-clock budget on one machine, so
  results depend on the hardware and on whatever else the GPU is doing.
- One task type so far: multiclass classification on tabular features.

## Tests

```bash
pytest
```

The end-to-end test drives the real loop with a scripted model on a small
synthetic dataset: a probe, a transient backend error, a crashing experiment
that gets repaired and accepted, a regression that gets discarded, an unusable
reply, then stop and resume. A separate test covers the probe-first rule,
including the case where the model refuses it.
