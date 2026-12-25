# Design log

Build notes that do not change the plan. Changes to plan v1 are recorded in `amendments.md`.

- Notebook 00 (23 December 2026): repository layout, commit tool, configuration, plan v1 and amendment 0. CPU, no model
  calls.

- Notebook 01 (23 December 2026): dataset acquisition (MOBDrone videos and person annotations from Zenodo, WiSARD from
  the authors' Drive file, AFO from Hugging Face, SeaDronesSee as a drop-in), MOBDrone frame extraction, the unified
  image index with altitude, luminance, time-of-day, group and pair fields, YOLO fine-tuning of the scout RGB and
  verifier thermal detectors with resume, and the score cache. GPU; model calls counted in the notebook header. Every
  cell was executed in fixture mode before upload. Fixture mode and the parser tests live in `src/fixtures.py` and
  `tests/test_data_index.py`.

- Notebook 02 (23 December 2026): amendment 2 written before any pool is built; split groups by video or flight;
  bins (modality, altitude band, light band); positive, negative and paired score pools per split and bin from the
  index and the score caches; prior-free miss curves per bin; scout and verifier bands chosen from the pools present;
  pair-count table; `reports/02_pools_summary.json` and `figures/02_miss_curves.png`. CPU, no model calls. Every cell
  executed in fixture mode before upload. The first session of notebook 01 (23 December 2026) found two
  infrastructure faults, both fixed here: Zenodo dropped the MOBDrone connection after 323 KB (the downloader now uses
  aria2c or wget with resume and retries), and Drive left a stale tail in `.git/config` after git rewrote it, which made
  every git command fail with 'bad config line 14' (the commit tool now writes the canonical config itself and never
  calls `git config` or `git push -u`). WiSARD's public link hit the Drive download quota for both the full file and the sample, so the full
  archive was copied server-side into the project's Drive with the author's account, and amendment 4 moved extracted
  images to the local disk with archives on Drive (Drive writes small files far too slowly). The MOBDrone annotation file names frames '.PNG' while the extractor writes JPEG; the first
  extraction wrote PNG-named JPEGs that the cache and parser (keyed on '.jpg') could not see, so frames are now named
  by stem with '.jpg' and looked up by stem.

- Notebook 03 (estimates and certificate): CPU, no model calls. Builds the miss model from the development split
  (prior-free miss curves, candidate thresholds at a 2 in 100 false-alarm rate, paired pools), derives the mission
  scenarios from the pools that exist (one per usable scout altitude band, with the verifier that has pairs), runs the
  development missions scout-only, checks gate G1 (scout-only CRC holds on held-out development missions; a paired pool
  with correlated misses exists), fits the scout-only certificate per bin on the calibration missions (CRC and LTT at
  every alpha) and writes the second-look gain table by scout score band. Test missions are not generated here (the
  freeze is notebook 05). All randomness is seeded by (scenario, split, profile, prior, seed). Executed offline in
  fixture mode before upload.

- Notebook 04 (agents and allocation): CPU, no model calls. Writes `src/agents.py` (verifier fleet, sequential
  single-item auction with marginal route costs, team-orienteering exact reference allocator through SciPy's HiGHS,
  second-look execution against the paired pool, agent-loss injection) and `src/baselines.py` (B0 to B7 rules, the
  certification of any policy from calibration missions, batch helpers, result storage). On the development missions
  of notebook 03, one half calibrates every certified policy and the other half evaluates all policies at every alpha;
  gate G2 compares the auction with the exact allocator on small instances and SweepBound's certified area with B3's
  at equal flight time. Results are stored per (scenario, policy, half) under `data/results/` so a rerun skips
  finished policies. Executed offline in fixture mode before upload.

- Notebook 05 (freeze and test): CPU, no model calls. Writes and commits `docs/preregistration.md` (claims, margins,
  seeds, scenarios, policies) before any test mission exists, then calibrates every certified policy on the
  calibration missions of notebook 03 (one lambda per bin per alpha, CRC and LTT), generates the test missions from
  the test-split pools, runs every policy on them in parallel worker processes (deterministic per-mission seeds),
  evaluates claims C1 to C5 against the frozen margins, and writes the certificate maps of one example mission.
  Results are stored under `data/results/05_*` so a rerun skips finished policies. Executed offline in fixture mode
  before upload.

- Notebook 02 (second run, 24 December 2026, amendment 9): the paired pool is rebuilt per person by left-to-right order matching when both frames hold the same number of people; amendment 9 is appended to docs/amendments.md here, before notebook 03 builds the evidence-ratio statistic.

- Notebook 03 (second run, 24 December 2026, amendment 9): the statistic is the evidence ratio; the development level lambda_0 of each scenario is written to reports/03_levels.json; the evidence tables and the silent-look table go to reports/03_scenarios.json; figures/03_evidence.png shows where the people and the empty cells sit on the score range.

- Notebook 04 (second run, 24 December 2026, amendment 9): the gain table is tabulated per scout score part with the scenario's development level lambda_0; a found person counts as resolving the cells one person accounts for; two verifiers fly in every paired scenario; the development evaluation is rerun from scratch with the evidence-ratio statistic.

- Notebook 05 (second run, 24 December 2026, amendment 9): preregistration v2 after amendment 9; the first freeze's test run was stopped before any result was read and its result files were deleted; the same test split, seeds and protocol.

- Notebook 01 (second run, 24 December 2026, amendment 10): the split of flights and videos is drawn here, before training, and written to reports/01_splits.json (50/25/25 by group); both detectors are retrained on the development groups alone with their own validation subset inside those groups; the earlier runs trained on 80 in 100 of all groups, so most calibration and test images had been seen in training, which shifted the verifier scores between splits. Score caches are rebuilt. Metrics recorded in reports/01_detector_val.json carry the recipe name.

- Notebook 02 (third run, 24 December 2026, amendment 10): the split is the one notebook 01 drew before training (50/25/25 by group, checked here against reports/01_splits.json); pools, per-person pairs and bands rebuilt from the retrained detectors' scores; the silent scout score is its own band.

- Notebook 03 (third run, 24 December 2026, amendment 10): evidence tables, silence table, development levels, gate G1 and the scout certificate recomputed on the redrawn split; the development split is in-sample for the detectors, so the tables may be optimistic and the calibration missions, drawn from unseen flights, set the levels against that.

- Notebook 04 (third run, 24 December 2026, amendment 10): gain tables, gate G2 and the development evaluation recomputed on the redrawn split with the exact-zero scout band.

- Notebook 01 (third run, 24 December 2026, amendment 11): the split is stratified by group kind (cameras held, synchronised pairs or not) so that every split holds a paired flight; small strata are dealt by size, largest to development. Both detectors retrained on the new development groups; score caches rebuilt.

- Notebook 02 (fourth run, 24 December 2026, amendment 11): recomputed on the stratified split; the calibration split now holds the paired flight Baker and the test split the paired flight Carnation.

- Notebook 03 (fourth run, 24 December 2026, amendment 11): recomputed on the stratified split; the calibration split now holds the paired flight Baker and the test split the paired flight Carnation.

- Notebook 04 (fourth run, 24 December 2026, amendment 11): recomputed on the stratified split; the calibration split now holds the paired flight Baker and the test split the paired flight Carnation.

- Notebook 06 (shift and ablations): CPU, worker processes. Writes `src/shift.py`. On the frozen test missions and
  new shifted batches: (a) a bin-mix shift (the mission light bands occur in reversed proportions), where the per-bin
  certificate holds by construction, the single global lambda of plan v1 is the ablation, and weighted calibration
  with the observable bin frequencies repairs the global version; (b) within-bin drift injected by feeding a bin from
  its neighbouring band's pool while telemetry still names the bin, caught by the empty-cell drift check (amendment
  2.6); (c) the ablations of plan v1 5.7 that notebooks 04 and 05 do not already cover: global against per-bin
  calibration, the empirical against the logistic miss estimate (ordering quality), CRC against LTT (area cost), cell
  size at half and double the footprint (recalibrated), and the wrong prior. Everything is reported as found. Executed
  offline in fixture mode before upload.

- Notebook 06 (second run, 24 December 2026, amendments 9 to 11): a new ablation compares the evidence-ratio ordering with the miss-curve ordering of amendment 2.3 (same CRC calibration, same test missions); the ordering-quality ablation reports the evidence ratio, the miss curve and the logistic fit.

- Notebook 07 (language front end, Tier 2): GPU for a local open model (Qwen2.5-7B-Instruct, bf16; the 3B model
  when memory is short), no paid calls, every model output cached by prompt under `data/llm_cache/`. Model calls:
  two option scorings per instruction for 120 calibration and 300 test instructions (840) plus 100 B8 generations.
  Writes `src/llm_front.py`: templated operator instructions with known ground truth (about a third ambiguous), two
  multiple-choice questions (accepted miss rate, priority region) answered by next-token probabilities over the option
  letters, a split-conformal prediction set per question (the KnowNo recipe) and the rule to ask the operator when a
  set is not one stated option; claim D1 checks that the certificate from a committed parse equals the certificate
  from the true parameters and that ambiguous instructions trigger a question; B8 asks the model to clear cells
  directly from the scout scores of small missions and is evaluated like every other policy. In fixture mode a
  keyword stub stands in for the model so the notebook executes offline before upload.

- Notebook 07 (second run, 24 December 2026, amendments 9 to 11): rerun on the evidence-ratio statistic and the scenario's development level; the front end and B8 are otherwise unchanged.

- Notebook 08 (paper figures and tables): CPU, no model calls. Writes `src/paper_figures.py` (the banded pipeline,
  the joint-miss mechanism from the real paired pool and gain table, the auction diagram) and draws every paper
  figure at 600 dpi with the paper's names; builds the tables (data summary, bins and pool sizes, validity, area and
  flight time, allocation, shift, ablations, front end) as Markdown under `paper/tables.md`, and `paper/numbers.json`
  with every number the manuscript quotes, each read from `reports/`. Missing reports are listed, never invented.

- Notebook 08 (second run, 24 December 2026, amendments 9 to 11): the ablation table gains the ordering ablation (evidence ratio against miss curve) and the gain panel of the mechanism figure averages the per-part gains within each scout band.

- Notebook 09 (amendment 13, 25 December 2026): CPU, no model calls, no new missions. Inputs: the index and score
  caches of notebook 01, the pools and pairs of notebook 02, the frozen calibration and test missions and stored
  results of notebook 05, the drifted missions of notebook 06. Three additions on the frozen missions: (a) second
  looks by the same camera (pairs of labelled frames of one sequence at a gap of five labelled positions, with empty
  pairs for the empty side; derived scenarios `<base>_same_camera` reuse the base missions) run through SweepBound
  and the independence ablation, with the independence statistic read at SweepBound's levels and the two
  uncalibrated independent-update rules (B1 with two looks, B4 product) on the SweepBound look pattern, on the
  thermal scenario and the same-camera scenarios; (b) the drift check with a flight-level threshold (95th
  percentile of the distance between random halves of the development flights, tabulated by empty-cell count)
  against the fixed-level check, on unshifted and drifted test missions; (c) the monotone evidence ratio
  (pool-adjacent-violators over the detection parts) as an ablation: scout-only on both scenarios at every alpha,
  SweepBound with the monotone scout ratio on land at alpha 0.05, each recalibrated on the frozen calibration
  missions. Writes `reports/09_same_camera.json`, `reports/09_drift_check.json`, `reports/09_monotone.json` and
  `figures/09_*.png`; result files under `data/results/09_*`. Every code cell executed offline in fixture mode
  before upload. Results are reported as found.

- Notebook 10 (amendment 13, point 5; 25 December 2026): CPU, no model calls, no new missions. The same-camera second
  look of notebook 09 at longer separations: pairs of labelled frames 20 and 100 positions apart (WiSARD labels every
  video frame, so 5 positions is about a fifth of a second and 100 about four seconds), with empty pairs, run through
  SweepBound and the independence ablation on the frozen missions of both base scenarios, with the independence
  statistic at SweepBound's levels and the two uncalibrated independent-update rules, exactly as notebook 09 did at
  a gap of 5. Writes `reports/10_same_camera_gaps.json` and `figures/10_same_camera_gaps.png`; result files under
  `data/results/10_*`. Its cells were executed from the live runtime of notebook 09 (the Drive mount kept); every
  code cell was executed offline in fixture mode before upload. Results are reported as found.

- Notebook 11 (amendment 14; 25 December 2026): CPU, no model calls, no new missions. The drift check re-evaluated
  with the cells a live mission can see (the scout's unflagged cells, labels not consulted) in place of the true
  empty cells, with the fixed-level test and the flight-level threshold of notebook 09, on the frozen unshifted test
  missions and the drifted missions of notebook 06 for both scenarios. Writes `reports/11_drift_check.json` and
  `figures/11_drift_check.png`. Its cells were executed from the live runtime of notebook 09 (the Drive mount kept);
  every code cell was executed offline in fixture mode before upload. Results are reported as found.

- Notebook 12 (25 December 2026): CPU, no model calls, no new results. The paper figure script `src/paper_figures.py`
  as used for the revised IEEE paper: Fig. 1 and Fig. 3 texts follow the auction as run (each verifier bids for the
  cell that pays it most per second of its own cost; the best bid of the round wins) and the certificate box text fits;
  Fig. 2 redrawn as a mechanism figure on the development paired pool of the land scenario (100 people and two looks,
  whom the thermal look misses among the people the scout reported and among those it missed, the gain of a look per
  scout score band from `reports/03_gain_table.json`); Fig. 4 is the example mission of `reports/05_example_mission.json`
  with the certificate card the operator receives. Regenerates `paper/ieee/figures/fig1` to `fig4` at 600 dpi in the
  Inter typeface when it can be fetched (DejaVu Sans otherwise). Every code cell was executed offline in fixture mode
  before upload.
