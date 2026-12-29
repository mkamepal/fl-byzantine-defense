# Four-component client defense and automatic Excel results

The existing message-based Flower `LoggedFedAvg` strategy combines clustering,
direction, magnitude, and trusted validation before aggregating original full
client models. Local training, architecture, partitioning, attack overlays, and
sample-weighted global evaluation are unchanged. This adds a separate inference
stage for client selection; its metrics are not global/final-test metrics.

## Normal invocation and configuration

Install the dependencies in `pyproject.toml`, including `openpyxl`:

```bash
python -m pip install -e .
python run.py
# Optional per-invocation overrides, without rewriting run_config.json:
python run.py --clients 5 --trusted-head-count 3 --rounds 2
python run.py --config experiments/iid/direction_zero_malicious.json --clients 2 --rounds 2 --pca-components 1
```

`training.clustering-enabled=true` enables the defense. With `trust-enabled=true`
(default), all four checks execute and combined trust determines selection.
`trust-enabled=false` retains the previous clustering-only selection and artifacts,
without a four-component workbook. `clustering-enabled=false` retains baseline
FedAvg and produces no invented component scores or defense workbook. The current
`run_config.json` enables clustering; the standalone app defaults disable it.

Options use the existing flat keys in the JSON `training` object or Flower run
configuration. The launcher preserves TOML override files and validates settings
before launch. Counts derive from `simulation.num-supernodes`; no population or
PCA dimension is silently changed. The shared head is `clustering-head-client`
(default `client_0`) and must successfully participate. No replacement is chosen.

| Configuration key | Default | Meaning |
|---|---|---|
| `trust-enabled` | `true` | Combined selection when clustering is enabled |
| `direction-threshold-degrees` | `90.0` | Strict upper angle threshold, in `[0,180]` |
| `direction-epsilon` | `1e-12` | Legacy denominator epsilon and minimum exclusive update norm for multi-head measurements |
| `direction-measurement-mode` | `single_head` | Set `multi_head_median` to add comparisons with every trusted update |
| `direction-reference` | `round_start_global_model` | Use round-start global updates. Set `unweighted_all_client_mean` for legacy residuals |
| `magnitude-threshold` | `0.25` | Relative interval tolerance in `[0,1]` |
| `magnitude-boundary-rtol` | `1e-5` | Nonnegative `isclose` relative tolerance |
| `magnitude-boundary-atol` | `1e-8` | Nonnegative `isclose` absolute tolerance |
| `magnitude-reference` | `round_start_global_model` | Required reference; other values rejected |
| `validation-accuracy-tolerance` | `0.06` | Absolute accuracy difference in `[0,1]` |
| `trust-threshold` | `0.50` | Inclusive selection threshold in `[0,1]` |
| `trust-weight-clustering` | `0.25` | Weight of binary clustering score |
| `trust-weight-direction` | `0.25` | Weight of binary direction score |
| `trust-weight-magnitude` | `0.25` | Weight of binary magnitude score |
| `trust-weight-validation` | `0.25` | Weight of binary validation score |

All numerical settings must be finite. Weights are nonnegative and sum to one
(sum checked within `1e-12`). Clustering settings and population constraints remain
as documented in [the clustering guide](clustering-defense.md).

## Two different references and aligned vectors

Before local training, `configure_train` copies the global weights into an immutable
`W_t`. Every successful client reply contains the complete trained model `W_i`,
not a delta. The reply must declare this convention and the correct round and
ordered Keras schema. Parameter names, shapes, dtypes, trainability, counts, and
ArrayRecord ordering are checked. IDs remain `client_N`, including partial samples.

Let `F` flatten and concatenate trainable parameters in that schema order,
including kernels, biases, and normalization gamma/beta. Optimizer state and
non-trainable buffers are excluded from these vectors. Complete buffers remain
present for validation and FedAvg.

For the `N` successful participating clients, **before any filtering**:

```text
W_mean = (1/N) sum_i W_i
r_i = F(W_i - W_mean)           # legacy direction
delta_i = F(W_i - W_t)          # default direction, magnitude, clustering
```

Only the mean-reference mode computes the trainable mean after flattening,
which is equivalent by linearity. It is unweighted by example count and includes
clients ultimately rejected. Failed replies cannot contribute a model and are
excluded under the existing successful-population policy. The mean never replaces
actual aggregation. If additive deltas were used instead, the equivalent residual
would be `delta_i - mean_j(delta_j)`; the current wire interface requires full models.

Direction and magnitude use float64 differences and accumulation without PCA,
standardization, or layer/row normalization. Clustering retains its existing
float32 standard updates, row L2 normalization, fresh unwhitened PCA, and contrib
HDBSCAN. Its binary head-relative score is unchanged; membership strength is
`probabilities_`, not benign probability and not the component score.

## Legacy direction score in both modes

Use `v_i = delta_i` with the default reference and `v_i = r_i` in legacy mode.
Compare each vector to the trusted head with the same reference.

```text
cosine_i = clip(dot(v_i, v_head) / (norm(v_i)*norm(v_head) + epsilon), -1, 1)
angle_i = degrees(arccos(cosine_i))
angle_head = 0.0
D_i = int(angle_i < direction_threshold_degrees)
```

The default threshold excludes exactly 90 degrees. Only the primary head
contributes to this score. A comparison involving an exact zero vector gives 90 degrees
under the epsilon formula; the head angle is explicitly zero even for a zero head.
Zero vectors are flagged. A zero vector has undefined geometric direction, and the
90-degree result is a computational convention. At the default threshold, a zero
head gives every non-head client direction score 0. Very small nonzero norms can
make the norm product comparable to epsilon, pulling the cosine toward zero and
the angle toward 90 degrees.

## Multi-head direction measurements

Set `training.direction-measurement-mode` to `multi_head_median` for a
combined-defense run with at least two trusted heads, `fraction-train=1.0`
and `direction-reference=round_start_global_model`. Each round requires every
configured head. The current IID example uses 15 clients, five heads, zero
malicious clients and three rounds. Run it with
`python run.py --config run_config.json --clients 15 --trusted-head-count 5 --rounds 3`.
Use `single_head` for a single trusted client, legacy mean centering, or runs
without combined reporting.

The server reuses each float64 trainable update before selection. For client
`i` and trusted partition `j` with `i != j`, the measurement is

```text
delta_i = F(W_i) - F(W_t)
cos_ij  = clip(dot(delta_i, delta_j) / (norm(delta_i) * norm(delta_j)), -1, 1)
a_ij    = degrees(arccos(cos_ij))
M_i     = median of all defined a_ij for client i
```

The median of an even number of values averages the middle two. For example,
angles of 30°, 32°, 35° and 38° give 33.5°. Self-comparisons are null in JSON
and gray blanks in Excel. A real 0° between distinct updates counts. A norm
at or below epsilon invalidates the direction. A trusted failure aborts the
round. An affected regular client retains its row, reason and zero comparisons,
with undefined angles and statistics left blank. Nonfinite inputs and schema
errors abort analysis. The multi-head median has no cutoff or vote. Selection
and direction confusion matrices still use the legacy score.

### Workbook column guide for multi-head mode

| Sheet and fields | Interpretation |
|---|---|
| All five client sheets · Round, Client ID, Client Role | Completed round, stable partition identity and server-assigned role (`trusted_head` or `client`). |
| All five client sheets · Ground Truth, Attack Type | Blue Trusted, green Benign regular or red Fake regular. Attack Type records the assigned attack or None. These labels come from the simulation after selection. |
| Scores · Multi-Head Median Angle | The same `M_i` as Direction. The existing Direction Score, Trust Score and Selected fields retain their original meaning. |
| Direction · Direction Vector Reference, Client Update L2 Norm | Starting model used for subtraction and Euclidean length of the resulting update. |
| Direction · Model-to-Global Angle | Direct angle between submitted trainable weights and round-start trainable weights, including for heads. |
| Direction · Angle to client_N, Cosine Similarity to client_N | One column of each kind per trusted reference. They contain `a_ij` and `cos_ij`. |
| Direction · Valid Comparison Count, Minimum, Maximum, Mean, Median, Standard Deviation, Angular Range | Count, extremes, arithmetic average, middle value, population spread (ddof 0) and maximum minus minimum over defined comparisons only. |
| Direction · Zero or Near-Zero Update, Direction Valid, Invalid Reason | Whether the norm is at most epsilon, whether the measurement is defined and why it is absent. |
| Direction · Legacy Head Client ID, Legacy Cosine Similarity to Head, Legacy Scoring Angle, Legacy Direction Threshold, Legacy Direction Score | Primary reference, stabilized cosine, angle, strict threshold and binary score used for combined trust. The primary head's legacy scoring angle remains zero. |
| Direction · Head Direction Vector L2 Norm, Client Zero Direction Vector, Head Zero Direction Vector | Legacy reference length and exact-zero flags for the client and primary head. |
| Direction · Multi-Head Decision Status | Always `Not evaluated` in Phase 2, including for invalid measurements. |
| Trusted Pairs · Round, Trusted Client A and B, Client A and B Update Norms | Each unordered pair once per round, lower numeric ID first, with both update lengths. |
| Trusted Pairs · Dot Product, Cosine Similarity, Angle, Valid Comparison, Invalid Reason | Raw trainable update dot product, normalized similarity, angle and comparison status. All pairs must be valid in a completed round. |
| Direction Summary · Round, Total Participating Clients, Trusted, Benign Regular and Fake counts, Valid and Invalid Direction counts | Counts of actual participants by category and measurement status, including clients rejected by trust. |
| Direction Summary · Minimum, Maximum, Mean, Median and Std of Median Angles per group | Each valid client contributes one `M_i`. The server computes the group extremes, average, median and population standard deviation after selection. |
| Direction Summary · Mean and Median Fake Minus Mean and Median Benign | Fake group statistic minus the corresponding benign regular statistic in degrees. Missing groups have blank statistics and differences. |

Configuration covers the full population. Trusted, benign regular and fake
counts sum to the population. Their percentages use that denominator except
for Fake Percentage Among Regular Clients. Total Benign Including Trusted sums
the first two groups. All regular clients are attack eligible. ID lists and
per-client mappings identify group and attack type. For H heads and R regular
clients, full participation with valid updates gives H−1 comparisons per head,
H per regular client, H(H−1)/2 trusted pairs and H(H−1)/2 + RH unique comparisons.

Completed-round JSON contains `clients[client_id].multi_head_direction`,
`trusted_pairs` and `direction_summary`. TensorBoard uses
`detection/multi_head_direction/<client_id>/` for the median, mean, minimum,
maximum, population standard deviation and valid count. Group medians use
`groups/{trusted,benign,fake}/median_angle` under the same prefix. Undefined
statistics are skipped. The `heatmap` image and `defense/round_NNN_direction.png`
use a fixed 0–180° scale, masking undefined comparisons.

### Zero-malicious IID comparison

Run `python run.py --config experiments/iid/direction_zero_malicious.json`
for 15 clients and 30 rounds with zero malicious clients. For the legacy
comparison, copy the configuration and set `training.direction-reference` to
`unweighted_all_client_mean`. Keep the remaining settings identical and use each
run's own output directory. Compare per-client direction decisions separately
from combined trust, because different selections can change subsequent global
models.

## Magnitude

```text
m_i = sqrt(sum_j delta_i[j]**2)
lower = m_head * (1 - magnitude_threshold)
upper = m_head * (1 + magnitude_threshold)
within = lower <= m_i <= upper
boundary = isclose(m_i, lower, rtol=1e-5, atol=1e-8)
           or isclose(m_i, upper, rtol=1e-5, atol=1e-8)
M_i = int(within or boundary)
```

The nominal default interval is 75%–125% of the head norm. A head norm of 4 gives
inclusive bounds `[3,5]`, with the explicit numerical boundary tolerances above.
There is no division by the head norm: a zero head gives `[0,0]`, and the absolute
tolerance permits sufficiently tiny nonzero updates. Measurements never use full
weights alone, centered residuals, normalized updates, or PCA coordinates.

## Clean trusted validation

Every client model is evaluated on **the same `client_0` clean local holdout** from
the cached CIFAR-10 partition plan. This compatibility source stays `client_0`
even if `clustering-head-client` is changed. Its actual source is recorded. It is
never a training attack overlay and never the official final test batch.

A dedicated CPU Keras clone loads the full client state, including BN moving
statistics, before each evaluation. Inference uses `training=False`, disabling
dropout and training augmentation and leaving BN buffers unchanged. Server models
and reply arrays are not modified. Metrics reset between clients; fresh explicit
sums aggregate sparse categorical cross-entropy (including the model's existing
regularization losses) and correct classifications by example count, including
the final short batch. Accuracy is stored as a fraction in `[0,1]`. Empty trusted
data, nonfinite metrics, or a missing head abort rather than fabricating accuracy.

```text
minimum_accuracy = accuracy_head - validation_accuracy_tolerance
V_i = int(accuracy_i >= minimum_accuracy)
```

The tolerance is explicitly passed as `0.06` by default: six percentage points,
not a relative 6% reduction. A head accuracy of `0.90` accepts `0.84` inclusively.
Decimal subtraction prevents a one-ULP binary rounding artifact from excluding
that exact boundary. Validation loss remains diagnostic and does not decide `V_i`.

## Trust and aggregation

```text
trust_i = w_c*C_i + w_d*D_i + w_m*M_i + w_v*V_i
selected_i = trust_i >= trust_threshold
```

The library default threshold is `0.50`. The selected `run_config.json` experiment
uses `trust-threshold=0.51`, rejecting `0.50`; with four weights of `0.25`,
three successful checks are then required. The cutoff is inclusive.
Every component must
provide valid aligned results for every analyzed client. Missing/invalid scores
are errors; there are no default zeros or passes. An empty selected set aborts.
Actual selected **original full-model replies** go to Flower's existing
`num-examples` weighted FedAvg. Residuals, normalized vectors, and PCA coordinates
are analysis artifacts only. Clustering diagnostic pass counts describe the
clustering component; `detection/trust/` logs actual combined selection.
After successful aggregation, one Flower terminal log record prints the round,
effective trust threshold, and accepted/rejected client lists with their scores.
Only successful replies appear in those lists, in numeric client order; the
training-error logs handle failed replies. Keras verbosity does not control this
summary. The lists report aggregation decisions, not attack ground truth.

## Automatic workbook and persistence

Normal runs create:

```text
<current_run_results_dir>/defense_scores.xlsx
# Normally results/tensorboard/run_<id>_<timestamp>_<uuid>/defense_scores.xlsx
```

No export command, manual result dictionary, or configuration copy is needed.
The ServerApp constructs the evaluator and `LoggedFedAvg` owns measurement,
selection, and export. Flower's final evaluation callback is wrapped to save
**after aggregation, local validation aggregation, and any existing centralized
evaluation complete**. Initial round 0 is not exported. A failure in a later
round leaves earlier completed rounds in the workbook. Existing policies for
failed non-head replies and optional evaluation remain unchanged.

After **all requested rounds complete**, the same strategy automatically writes
`confusion_matrix/` inside the current `results/tensorboard/run_<id>_<timestamp>_<uuid>/`
directory. It contains separate `clustering.png`, `direction.png`, `magnitude.png`,
and `validation.png` detection confusion matrices pooled across all rounds, plus
matching JSON files with overall/per-round counts, precision, recall, F1, accuracy,
and each observed client decision. No extra command, model inference, or weight
archive is needed. Existing experiments are not modified.

The positive class is **malicious**. Each component's binary score 0 predicts
malicious and score 1 predicts benign; raw cluster/noise labels and combined trust
are not substituted. Matrix rows are actual classes and columns are predicted
classes, in `[benign, malicious]` order: `[[TN, FP], [FN, TP]]`. Ground truth comes
only from this run's saved `attacks/assignment_and_poisoning.json`. It means fixed
configured malicious-client membership, including inactive model-replacement
rounds and assignments with zero poisoned samples. With attacks disabled, all
clients are benign; undefined precision/recall/F1 values are JSON `null`.

Each successful client reply counts once per completed round, including rejected
clients and the trusted head. Failed, missing, or unsampled replies are excluded;
counts are not sample-weighted. The same client appears repeatedly across rounds.
These reports measure component decisions within the combined-defense run, not
four separate training experiments or CIFAR-10 image-classification predictions.
The confusion reports and workbook use assignment ground truth for reporting only.
Aborted or early-stopped runs do not produce a final confusion-matrix folder;
their existing completed-round JSON/workbook records remain available. Runs with
combined trust disabled do not fabricate the unavailable component scores and
therefore do not produce these four reports.

The workbook contains `Scores`, `Direction`, `Magnitude`, `Validation`,
`Clustering`, and `Configuration`. Each measurement sheet has one row per actual
client per completed round, numeric round/client ordering, frozen headers,
filters, typed numeric/Boolean cells, and percentage display for fractional
accuracies. The clustering sheet stores **all** PCA coordinates in a labeled JSON
field. Each per-client sheet includes `Client Role`, derived by the server from
the partition and trusted head count. Configuration lists the trusted IDs,
regular and attack-eligible counts, primary reference, effective settings, validation source, run,
model, dataset, available seeds, attack configuration, and available code revision.
**Fake client count** counts the fixed assignments saved in
`attacks/assignment_and_poisoning.json` after population limits and head protection.
**Assigned attack for client_N** shows `label_flip`, `backdoor`, `model_replacement`,
or `None` (`None (clean)` in single-head Configuration) for every configured client, including those absent from a round.
Assignments include scheduled attacks even on inactive rounds. With attacks disabled,
the count is zero and every client is clean.
The Flower run ID is stored as text to preserve every digit of its 64-bit value
and allow exact configuration checks when saving later rounds.
Unavailable metadata is labeled as such. The workbook is a **snapshot**: editing
configuration cells does not recalculate any defense.

Compact structured results keyed by stable client ID are also written to
`defense/round_NNN.json` after round completion. `defense_config.json` records
effective settings. Round JSON and the Direction sheet record the effective
direction reference, clipped cosine similarity, angle, threshold, vector norms,
zero-vector flags, and score. In single-head mode the workbook labels the model reference as
**Direction Vector Baseline**. Columns E (cosine) and G (scoring angle) compare the
client and head direction vectors, which both use that baseline. The head's
self-angle in G is zero.

Single-head column F (multi-head **Model-to-Global Angle**, JSON `model_to_global_angle`) compares each submitted model, including the head,
directly to the immutable global model at the start of the same round. For flattened
trainable weights normalized to unit vectors `u = F(W_i) / ||F(W_i)||` and
`v = F(W_t) / ||F(W_t)||`, the angle in degrees is
`degrees(2 * atan2(||u - v||, ||u + v||))`. This diagnostic uses the same global
reference in both scoring modes and has no effect on selection. If either model
has zero trainable norm, Excel shows a blank (`unavailable` in single-head mode), JSON stores `null`, and
TensorBoard skips that scalar. TensorBoard records available measurements under
`detection/direction/`. Historical residual norms refer to the legacy mean-centered
vectors. Existing workbooks retain their original headers and values.
Existing clustering artifacts, rejected-client archives, and
global snapshots remain available under their usual paths.

Each save validates alignment and merges existing workbook history by round and
client ID, by round and ordered pair for Trusted Pairs, and by round for
Direction Summary. Identical repeated saves cannot duplicate rows. Conflicting historical
rows or mismatched configuration fail clearly. A file lock prevents concurrent
writers. A temporary file in the **same run directory** is fully written before
atomic replacement of the destination. Failure reports the path and original
error, cleans the temporary file where possible, and aborts the experiment under
the existing failure policy while preserving the prior workbook.

The application has **no run-resume mechanism**: each launch creates a unique run
directory. No resume feature or cross-run merging is introduced. If an internal
writer is reconstructed for the same run/configuration, existing completed workbook
rows are preserved rather than replaced by just the newly supplied rounds.

## Verification and limitations

`test_defense.py` checks references, vector alignment, thresholds, zero vectors,
trust, and Keras inference isolation. `test_defense_excel.py` checks export fidelity,
formatting, ordering, idempotency, history, and failure preservation.
`test_defense_integration.py` runs two synthetic rounds through `run.main`, the
normal ServerApp, and Flower strategy lifecycle with synthetic client transport
and a small Keras classifier. It verifies the automatic workbook against actual
computed results and original-model weighted aggregation, plus partial identities
and evaluation failure timing. This is not a real Ray training experiment and
does not establish attack-detection effectiveness.

The defense depends on a trusted and representative head. In legacy mode, all successful submissions influence the mean. Since the residuals
sum to zero, a nonzero head residual forces at least one non-head dot product
with the head to be negative. The global-relative angle for a fixed client and
head is independent of other submissions in the same round. Magnitudes are sensitive to local
data, optimizer behavior, and training duration. Clean validation accuracy alone
can miss backdoors and can penalize benign non-IID clients; a small/unrepresentative
holdout limits its usefulness. Reusing a local holdout for selection does not make
it independent final testing. Per-client trusted inference adds CPU work each round.
The existing PCA information loss, HDBSCAN instability at small populations, and
unauthenticated client metadata limitations still apply.
