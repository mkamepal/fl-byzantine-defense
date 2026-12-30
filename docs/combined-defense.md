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
python run.py --clients 6 --trusted-head-count 3 --rounds 2
python run.py --config experiments/iid/direction_zero_malicious.json --clients 2 --rounds 2 --pca-components 1
```

`training.clustering-enabled=true` enables the defense. With `trust-enabled=true`
(default), all four checks execute and combined trust determines selection.
`trust-enabled=false` retains the previous clustering-only selection and artifacts,
without a four-component workbook. `clustering-enabled=false` retains baseline
FedAvg and produces no invented component scores or defense workbook. For either of these paths use `legacy` detection and `single_head` measurement.
The current `run_config.json` enables clustering and shadow detection.
The standalone app defaults disable clustering.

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
| `direction-detection-mode` | `legacy` | Use `shadow` for paired reporting or `enforce` for dynamic selection |
| `direction-cutoff-method` | `trusted_mad` | Primary dynamic scorer. The selected experiment uses `trusted_combined_mad` |
| `direction-pairwise-mad-multiplier` | `4.2` | Multiplier for unique trusted pair variability |
| `direction-within-mad-multiplier` | `4.2` | Multiplier for median within-head variability |
| `direction-combined-mad-multiplier` | `4.2` | Independent experimental multiplier for the combined spread |
| `direction-mad-multiplier` | `3.0` | Finite positive baseline multiplier |
| `direction-min-spread-degrees` | `0.5` | Baseline floor in [0, 180] degrees, zero for raw MAD alone |
| `direction-save-cutoff-analysis` | `true` | Save the sensitivity grid, pooled comparisons and heatmaps. Core decisions and evaluations are always recorded in dynamic modes |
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

## Legacy direction score

Use `v_i = delta_i` with the default reference and `v_i = r_i` with mean centering.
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
configured head. The current IID configuration uses 15 clients, five heads, three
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
and blank in Excel. A real 0° between distinct updates counts. A norm
at or below epsilon invalidates the direction. A trusted failure aborts the
round. An affected regular client retains its row, reason and zero comparisons,
with undefined angles and statistics left blank. Nonfinite inputs and schema
errors abort analysis. In legacy mode the multi-head median remains diagnostic.

## Dynamic direction detection

Omitting `direction-detection-mode` preserves legacy behavior. Both dynamic
modes require combined defense, full training participation, at least three
trusted heads and the multi-head round-start measurements above. They use the
same scalar measurements for IID and Dirichlet experiments.

| Mode | Active direction and trust | Comparison |
|---|---|---|
| legacy | Single-head score | Multi-head measurements optional |
| shadow | Single-head score | Also calculate dynamic direction, trust and selection |
| enforce | Dynamic score | Also calculate legacy direction, trust and selection |

For each round let H be the configured heads and M_i the median angle above.
All angular values are in degrees.

```text
m       = median(M_h for h in H)
a_h     = abs(M_h - m)
between = median(a_h for h in H)
v_hj    = abs(a_hj - M_h) for j != h, both trusted
u_h     = median(v_hj for j in H excluding h)
within  = median(u_h for h in H)
P       = [a_hj for each unordered pair of heads h < j]
pairwise = median(abs(angle - median(P)) for angle in P)
combined = hypot(between, within)
margin   = method_multiplier * S
raw      = m + margin
cutoff   = min(180, raw)
score_i  = int(M_i <= cutoff)
```

Here a_hj is the measured pair angle. The common center m always uses the
individual leave-one-out medians, including for the pairwise method.

| Method | Spread S | Selected experiment multiplier |
|---|---|---:|
| `trusted_mad` | max(between, baseline minimum spread) | 3.0 |
| `trusted_pairwise_mad` | pairwise | 4.2 |
| `trusted_within_mad` | within | 4.2 |
| `trusted_combined_mad` | sqrt(between² + within²) | 4.2 |

The combined spread is an experimental measure of variability. All MADs are
raw. Only the baseline uses the configured 0.5° floor. The other three independent
multipliers start at 4.2 to compare spreads under the same candidate calibration.
All multipliers must be finite and positive. A zero combined spread gives
a warning, cutoff m and undefined normalized deviation. If one component
vanishes, the combined spread equals the remaining component.

For example, with m = 84.350778552, between = 0.146032008 and within = 0.201320537,
the combined spread is approximately 0.24870727°. At multiplier 4.2, the
angular margin is 1.044571° and the cutoff is 85.395349°. The baseline uses
the floor and has a margin of 1.5° on these same measurements.
Equality passes and lower angles always pass. A 180° cutoff triggers a warning
because all valid angles pass. Each head is scored against the same cutoff.
Its own failure never removes it from the reference set.

The server calls the same weighted trust function for each eligible set using
the same clustering, magnitude and validation scores. An invalid regular
direction has no dynamic score or trust, and its dynamic selection is false.
Shadow preserves legacy eligibility. Enforce excludes the invalid reply.
An empty alternative in shadow produces a warning. Flower aggregates the actual
selection once. A shadow comparison describes only the current replies.
Different global weights can change future training under enforcement.

### Dynamic workbook and JSON fields

* **Configuration** records the effective mode, cutoff method, raw scaling,
  multiplier, floor, baseline, one-sided operator, legacy threshold, analysis
  switch and which scorer feeds aggregation. The active dynamic method supplies
  the alternative in shadow and controls aggregation only in enforce.
* **Within MAD** gives one row per head per round. Read across the angle and
  absolute deviation columns with blank self cells to verify each u_h.
  The final column repeats the group median of u_h.
* **Dynamic Cutoff** records trusted and valid counts, M_h and a_h by ID,
  each u_h, m, pairwise median, all four MADs, squared components and their sum,
  multipliers, margins, cutoffs and trusted direction failures by method.
  The previous method has dedicated floor and activation columns.
  Zero Spread Indicator describes the combined spread. Minimum
  Spread Activated means the floor strictly exceeds MAD. Spread Source
  identifies the larger term, with MAD winning ties. Cutoff Clipped means
  raw exceeds 180. Previous Round Cutoff and the current minus previous
  change are blank on the first round. For maximum benign median B and
  minimum fake median F, the gap is F − B, benign safety margin is cutoff − B
  and fake detection margin is F − cutoff. Missing groups leave dependent
  cells blank. Separate counts report legacy and dynamic trusted failures
  and invalid dynamic exclusions.
* **Direction** repeats the round parameters and adds each head's absolute
  deviation. Signed and absolute deviations are M_i − m and its magnitude.
  Normalized Deviation divides the signed value by S and is blank for S = 0.
  Cutoff Excess is M_i − cutoff and Distance to Cutoff is its negative.
  Legacy and dynamic decisions translate scores 1 and 0 to Pass and Suspicious.
  Dynamic Eligible requires a valid direction. Dynamic Direction Correct flags
  TP or TN and stays blank for Invalid and Trusted - Diagnostic Only.
  The combined-specific columns always use the combined spread and cutoff.
  Individual within MAD and between-client absolute deviation are head-only.
  Each named method has a separate direction score and classification.
* **Scores** compares legacy and all four MAD methods by direction score, trust and
  selection. Active scores and Actual Selected identify the operating path.
  Direction Decision Changed and Final Selection Changed compare the two paths.
  The former is undefined for an invalid direction. The latter includes
  changes due to ineligibility. Combined classifications use rejection as
  the positive prediction and keep invalid exclusions separate.
* **Direction Evaluation** reports legacy and all four MAD methods for
  direction alone and combined trust, plus actual combined trust. This gives
  11 rows per round. The named classifications on Scores refer to combined trust.
  **Pooled Evaluation** adds counts across completed rounds before computing
  rates. Each regular client-round contributes once per method. The attack
  assignment is joined after selection. TP and FN are flagged and passed fake
  clients, FP and TN are flagged and passed benign regular clients. Invalid
  outcomes count against coverage. Trusted heads are diagnostic only.
* **Cutoff Sensitivity** retains the baseline's 72 points (multipliers 1 to 5
  in steps of 0.5 and floors 0, 0.1, 0.25, 0.5, 0.75, 1, 1.5 and 2 degrees).
  Each other method uses 71 multipliers generated from integers 10 to 80
  divided by 10. All 285 rows per round include direction and combined results.
  **Pooled Sensitivity** groups by method, multiplier and applicable floor,
  calculates rates from pooled counts and shows minimum and maximum cutoff,
  mean margin and frequency of zero effective spread. The analysis never sets
  production parameters. Disabling it skips the grids and sensitivity plots.
  Both dynamic modes still compute the four fixed alternatives.

```text
valid = TP + TN + FP + FN                  invalid = regular - valid
coverage = valid / regular                 accuracy = (TP + TN) / valid
precision = TP / (TP + FP)                 recall = TP / (TP + FN)
F1 = 2 TP / (2 TP + FP + FN)              FPR = FP / (FP + TN)
specificity = TN / (TN + FP)               FNR = FN / (FN + TP)
balanced accuracy = (recall + specificity) / 2
```

Zero denominators give JSON nulls and blank cells. Balanced accuracy requires
both terms. Round JSON carries `dynamic_direction` at round and client level,
`cutoff_analysis`, `direction_evaluation` and optional `cutoff_sensitivity`.
The round's `dynamic_direction.methods` holds points keyed by cutoff method.
Each client's `direction_methods` holds its four scored outcomes. The configured
method retains the Phase 3 `dynamic_direction` and `dynamic_combined` evaluation
keys. Excel projects saved decisions. When the strategy returns, pooled results go to
`defense/direction_analysis.json`. TensorBoard's `detection/dynamic_direction/`
includes valid rates, cutoff statistics and plots. The corresponding
`defense/direction_dynamic_*.png` files show cutoff trends, group medians,
regular extremes, spread, individual clients, paired direction and combined
confusion matrices and available sensitivity heatmaps.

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
| Direction · Nearest and Farthest Trusted Client ID | Smallest and largest valid angle, with ties resolved by lowest numeric ID. |
| Direction · Trusted Group Median, Signed and Absolute Deviation | The reference is the median of the heads' individual medians. Subtract it from the client's median for the signed difference and take the magnitude for the absolute difference. |
| Direction · Zero or Near-Zero Update, Direction Valid, Invalid Reason | Whether the norm is at most epsilon, whether the measurement is defined and why it is absent. |
| Direction · Legacy Head Client ID, Legacy Cosine Similarity to Head, Legacy Scoring Angle, Legacy Direction Threshold, Legacy Direction Score | Primary reference, stabilized cosine, angle, strict threshold and binary score for the legacy calculation. The primary head's legacy scoring angle remains zero. |
| Direction · Head Direction Vector L2 Norm, Client Zero Direction Vector, Head Zero Direction Vector | Legacy reference length and exact-zero flags for the client and primary head. |
| Direction · Multi-Head Decision Status | `Not evaluated` in legacy mode. Otherwise Pass, Suspicious or Invalid. |
| Trusted Pairs · Round, Trusted Client A and B, Client A and B Update Norms | Each unordered pair once per round, lower numeric ID first, with both update lengths. |
| Trusted Pairs · Dot Product, Cosine Similarity, Angle, Valid Comparison, Invalid Reason | Raw trainable update dot product, normalized similarity, angle and comparison status. All pairs must be valid in a completed round. |
| Direction Summary · Round, Total Participating Clients, Trusted, Benign Regular and Fake counts, Valid and Invalid Direction counts | Counts of actual participants by category and measurement status, including clients rejected by trust. |
| Direction Summary · Valid count, Minimum, Maximum, Mean, Median, Std and Angular Range per group | Each valid client contributes one `M_i`. The server computes the group extremes, average, median, population standard deviation and range after selection. |
| Direction Summary · Differences and ratios | Signed median differences, absolute distances to the trusted median, fake minus benign mean, group spread ratios, extremes relative to the trusted median and separation gap. |
| Client Direction Summary | One row per configured client across completed rounds. A successful reply counts as participation. Only valid medians contribute to angle statistics and deviations. Ties count as neither above nor below. |

The server joins the simulation manifest after selection and evaluation. Write
`T`, `B` and `F` for the valid client medians in the trusted, benign regular and
fake groups. The two spread ratios divide the population standard deviations
of `B` and `F` by that of `T`. A zero denominator leaves the ratio blank and
sets its validity flag to false. Missing groups have zero counts, blank
statistics and blank dependent comparisons, including ratio flags.

The separation gap is `min(F) - max(B)`. A positive value indicates complete
observed separation under a higher-angle-is-suspicious rule. A negative value
can reflect overlapping ranges or reversed ordering and cannot establish
overlap by itself. No group comparison changes a score.

The client summary is rebuilt from the merged completed-round records on
every save. Component failures count actual binary zeros, including the legacy
direction score. The selection percentage is selected rounds divided by
participating rounds and is blank without participation. Invalid directions
still count toward participation and the actual selection totals.

Configuration covers the full population. Trusted, benign regular and fake
counts sum to the population. Their percentages use that denominator except
for Fake Percentage Among Regular Clients. Total Benign Including Trusted sums
the first two groups. All regular clients are attack eligible. ID lists and
per-client mappings identify group and attack type. Configuration retains its
two-column Setting/Value layout with duplicate legacy keys hidden. For H heads and R regular
clients, full participation with valid updates gives H−1 comparisons per head,
H per regular client, H(H−1)/2 trusted pairs and H(H−1)/2 + RH unique comparisons.

Completed-round JSON contains `clients[client_id].multi_head_direction`,
`trusted_pairs` and `direction_summary`. TensorBoard uses
`detection/multi_head_direction/<client_id>/` for the median, mean, minimum,
maximum, population standard deviation, range, deviations and valid count. Group
medians and spreads use `groups/{trusted,benign,fake}/{median_angle,std_angle}`. Undefined
statistics are skipped. The `heatmap` image and `defense/round_NNN_direction.png`
use a fixed 0–180° scale, masking undefined comparisons.

When Flower returns, the server writes six figures under `defense/direction_*.png`
and logs each under the same TensorBoard prefix at the last completed step.
`group_medians` and `group_std` use one observation per valid client per round.
`client_medians` and `signed_deviations` show individual trajectories.
`boxplots` pools valid client-round medians by group and `extremes` compares
the benign maximum with the fake minimum. Blue identifies trusted clients,
green benign regular clients and red fake clients. Undefined values leave gaps.
Groups without observations are omitted.

### Offline workbook replay

Use Python with NumPy, openpyxl and filelock. The script reads the Direction,
Trusted Pairs, Scores and Configuration sheets, checks coverage and consistency,
and refuses existing output paths. No Flower runtime, model, training data or
GPU is required.

```bash
python analyze_direction_methods.py --input clean.xlsx attacked.xlsx --combined-multiplier 4.2 --output comparison.xlsx
```

Pooled Evaluation compares experiments by index. Experiments maps each index
to source path, original mode, population, partition, trust policy and replay
settings. Each input keeps its own totals. Replay uses recorded multipliers
and baseline floor when available, otherwise the documented defaults for new
analysis parameters. The optional combined multiplier overrides that parameter
for all inputs. Dynamic cutoff columns use combined MAD as the replay primary.
Actual selection always comes from the recorded Scores sheet. Missing pair
data, trusted heads or required component scores prevent a valid replay.
A replay cannot reconstruct future updates after a different selection.

### Zero-malicious IID comparison

For the current multi-head settings use
`python run_malicious_sweep.py --malicious 0 --rounds 30`.
The older single-head command is `python run.py --config experiments/iid/direction_zero_malicious.json`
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
Every eligible row requires four aligned binary scores. Ineligible dynamic rows
are excluded before combining scores. An empty actual selection aborts.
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

The four original component reports include rejected clients and trusted
heads once per completed round. The direction report uses the active component
and skips undefined scores. For regular-client metrics use Direction Evaluation. Failed, missing, or unsampled replies are excluded;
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
Direction Summary and Dynamic Cutoff. Evaluation adds method to the key and
sensitivity adds multiplier and floor. Pooled sheets rebuild from counts.
Identical repeated saves cannot duplicate rows. Conflicting historical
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

Run the dynamic tests on CPU from the project root.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests -p 'test_dynamic_direction.py' -v
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests -p 'test_combined_mad.py' -v
python run_malicious_sweep.py --rounds 30 --direction-detection-mode shadow --dry-run
python run_malicious_sweep.py --rounds 30 --direction-detection-mode enforce --dry-run
```

The tests exercise scalar boundaries, attack-label isolation, workbook history,
TensorBoard and weighted aggregation through Flower. The clean-run regression
opens the original workbook read-only and skips if that run is absent.
Sensitivity on a completed trajectory cannot establish performance for a
different training trajectory. A clean run measures false positives and leaves
recall undefined.

`test_defense.py` checks references, vector alignment, thresholds, zero vectors,
trust, and Keras inference isolation. `test_defense_excel.py` checks export fidelity,
formatting, ordering, idempotency, history, and failure preservation.
`test_defense_integration.py` runs two synthetic rounds through `run.main`, the
normal ServerApp, and Flower strategy lifecycle with synthetic client transport
and a small Keras classifier. It verifies the automatic workbook against actual
computed results and original-model weighted aggregation, plus partial identities
and evaluation failure timing. This is not a real Ray training experiment and
does not establish attack-detection effectiveness.

The defense depends on a trusted and representative head. With mean centering, all successful submissions influence the mean. Since the residuals
sum to zero, a nonzero head residual forces at least one non-head dot product
with the head to be negative. The global-relative angle for a fixed client and
head is independent of other submissions in the same round. Magnitudes are sensitive to local
data, optimizer behavior, and training duration. Clean validation accuracy alone
can miss backdoors and can penalize benign non-IID clients; a small/unrepresentative
holdout limits its usefulness. Reusing a local holdout for selection does not make
it independent final testing. Per-client trusted inference adds CPU work each round.
The existing PCA information loss, HDBSCAN instability at small populations, and
unauthenticated client metadata limitations still apply.
