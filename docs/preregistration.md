# Preregistration v4 (frozen before any test result exists)

Written and committed by notebook 05 on 2026-12-24. Repository state at the freeze: commit cbc911b. Nothing below is
changed after this commit; a failed claim is reported as found and followed by a numbered amendment (plan v1, 5.8).

This freeze supersedes three earlier ones. After the first (commit 7868015, 23 December 2026) notebook 05 generated
the test missions and ran ten of the policies on them, and the run was stopped there: no test result was read,
reported or committed, and the result files were deleted; the reason, found on the development split, is amendment 9
(the clearance statistic is the evidence ratio, the paired pool is per person, the development level is set per
scenario, two verifiers of either kind fly, claim C3 is restated). After the second (commit 244c84e, 24 December
2026) notebook 05 was stopped during calibration, before any test mission was run; the reason is amendment 10 (the
detectors had been trained on flights of the calibration and test splits; they are now trained on the development
split alone). After the third (commit 6d5fc92, 24 December 2026) notebook 05 was stopped while the test missions
were being generated, before any test result existed; the reason is amendment 11 (the calibration split held no
flight with synchronised pairs; the split is now stratified so that every split holds one). The seeds and the
mission protocol are the same as in the first freeze; the test split is the stratified one of amendment 11.

## Test protocol

- Test split: the held-out test groups of the image index (split by video or flight day; notebook 02), never used for
  the miss model, the thresholds, the gain tables, the development missions or the calibration missions.
- Test missions: 5000 per scenario, grid [40, 40], people profiles [1, 3, 6] and priors ['uniform', 'clustered'] cycled in order,
  seeds 303 + i, scores drawn from the test-split pools. Calibration missions: 1000 per alpha per scenario
  from the calibration-split pools (notebook 03). Alphas: [0.02, 0.05, 0.1]. Clearance levels on the grid of 240 values.
- Scenarios and scout bins (from the pools that exist at the freeze): scout_alt_1 (verifier: none, pairs: none): rgb|1|1, rgb|1|2; scout_alt_None (verifier: verifier_thermal, pairs: rgb_thermal): rgb|None|1, rgb|None|2
- Policies: b0_visited, b1_assumed_pod, b1_pod_table, b3_fixed, b4_platt, greedy_lowest, independent, low_lawnmower, scout_only, second_pass, single_uav, sweepbound, sweepbound_drop. Certified policies take one lambda per bin from the calibration missions (CRC main, LTT
  beside it); fixed-rule baselines are evaluated at the nominal alpha. The clearance statistic is the evidence ratio
  of amendment 9 on the geometric grid of levels; the development levels lambda_0 are scout_alt_1: 1.82434; scout_alt_None: 0.20493.
- Bins with fewer than 200 calibration missions with people are refused and reported as such.

## Claims and margins (plan v1, 5.6; amendment 2.7)

- C1 (validity). For every alpha in [0.02, 0.05, 0.1], SweepBound's mean missed fraction over the test missions is at most
  alpha + 0.01 overall, and in every bin at most alpha plus twice the bootstrap standard error of that bin.
- C2 (second looks add certified area). At alpha = 0.05 and equal total flight time, SweepBound's certified-clear
  area exceeds the second-pass comparator (same fleet, lowest scores first, no paired model) by at least 10 points.
- C3 (joint evidence; restated by amendment 9). In the paired scenario at alpha = 0.05, SweepBound's certified-clear
  area exceeds the independence ablation's by at least 2 points at equal flight time, and the independence statistic
  evaluated at SweepBound's calibrated levels (without its own re-calibration) misses more than alpha + 0.02.
- C4 (allocation). The auction reaches at least 95 in 100 of the exact allocator's value on 10 x 10 instances with at
  most one tenth of the messages of a broadcast scheme; with one verifier lost half-way, the certificate still holds
  and the certified area falls by no more than that verifier's share of the budget plus 5 points.
- C5 (baselines). B0, B1 and B3 exceed alpha in at least one bin; B5 meets alpha only with at least 20 in 100 more
  flight time or at least 10 points less certified area.
- C6 (shift, notebook 06). Under a bin-mix shift the plain certificate exceeds alpha; weighted calibration brings it
  within alpha + 0.01, or the refusal rule removes the unsupported bins; under within-bin drift the drift check
  refuses the bin. Which of the two happens is reported as found.
- D1 (front end, notebook 07). The certificate is identical with and without the language model on the operator
  instructions; ambiguous instructions trigger a question in at least 90 in 100 of cases.
