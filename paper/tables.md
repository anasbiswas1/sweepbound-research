## Table 1. Data used

| Dataset | Status | Detail |
|---|---|---|
| seadronessee | missing | no annotations fetched or found; the share may be down, retry next session |
| mobdrone | ready | 66 videos |
| afo | deferred | no Hugging Face token (Colab secret HF_TOKEN); anonymous downloads of about 14,000 files are rate limited |
| wisard | ready | WiSARDv1: 44664 label files, 0 metadata files |

## Table 2. Bins and pool sizes (calibration split)

| Detector | Bin (modality, altitude band, light) | Images | Positives | Negatives | Status |
|---|---|---|---|---|---|
| scout_rgb | rgb|0|1 | 459 | 506 | 459 | used |
| scout_rgb | rgb|0|2 | 187 | 105 | 187 | refused |
| scout_rgb | rgb|1|1 | 1114 | 1116 | 1114 | used |
| scout_rgb | rgb|1|2 | 854 | 805 | 854 | used |
| scout_rgb | rgb|None|1 | 1434 | 3170 | 1434 | used |
| scout_rgb | rgb|None|2 | 2219 | 6066 | 2219 | used |
| verifier_thermal | thermal|None|None | 5500 | 9109 | 5500 | used |

## Table 3. Validity on the test missions: missed fraction of present people (95% bootstrap interval), per policy and alpha


### Scenario scout_alt_1

| Policy | alpha = 0.02 | alpha = 0.05 | alpha = 0.10 |
|---|---|---|---|
| Scout-only certificate | 0.05 [0.02, 0.09] | 4.73 [4.34, 5.16] | 8.68 [8.15, 9.24] |
| B0 visited means cleared | 9.23 [8.69, 9.82] | 9.23 [8.69, 9.82] | 9.23 [8.69, 9.82] |
| B1 assumed POD 0.8 | 1.62 [1.38, 1.88] | 3.86 [3.48, 4.31] | 7.32 [6.81, 7.85] |
| B1 POD table by altitude | 1.62 [1.38, 1.88] | 3.86 [3.48, 4.31] | 7.32 [6.81, 7.85] |
| B4 Platt-type estimate, no guarantee | 7.99 [7.48, 8.51] | 9.36 [8.81, 9.97] | 10.32 [9.77, 10.95] |

### Scenario scout_alt_None

| Policy | alpha = 0.02 | alpha = 0.05 | alpha = 0.10 |
|---|---|---|---|
| Scout-only certificate | 1.13 [0.93, 1.34] | 2.35 [2.07, 2.64] | 2.75 [2.42, 3.07] |
| SweepBound | 1.13 [0.93, 1.34] | 2.08 [1.81, 2.39] | 2.08 [1.81, 2.39] |
| Independence ablation | 1.13 [0.93, 1.34] | 2.08 [1.81, 2.39] | 2.08 [1.81, 2.39] |
| Second pass by score, no paired model (C2 comparator) | 0.85 [0.67, 1.03] | 2.08 [1.83, 2.35] | 2.08 [1.83, 2.35] |
| B6 greedy lowest score | 0.85 [0.67, 1.04] | 2.08 [1.83, 2.35] | 2.08 [1.83, 2.35] |
| B5 single-UAV certified planner | 1.09 [0.89, 1.31] | 2.65 [2.34, 2.98] | 2.65 [2.34, 2.98] |
| B2 low-altitude lawnmower | 52.59 [51.68, 53.55] | 53.00 [52.05, 53.95] | 53.00 [52.05, 53.95] |
| B3 high survey, low verification, fixed thresholds | 2.02 [1.74, 2.31] | 2.02 [1.74, 2.31] | 2.02 [1.74, 2.31] |
| B0 visited means cleared | 2.02 [1.74, 2.31] | 2.02 [1.74, 2.31] | 2.02 [1.74, 2.31] |
| B1 assumed POD 0.8 | 0.56 [0.42, 0.70] | 1.27 [1.05, 1.50] | 2.37 [2.08, 2.66] |
| B1 POD table by altitude | 0.56 [0.42, 0.70] | 1.27 [1.05, 1.50] | 2.37 [2.08, 2.66] |
| B4 Platt-type estimate, no guarantee | 1.48 [1.22, 1.74] | 1.84 [1.58, 2.12] | 2.18 [1.89, 2.50] |
| SweepBound, one verifier lost | 1.13 [0.93, 1.34] | 2.23 [1.94, 2.53] | 2.23 [1.94, 2.53] |

## Table 4. Certified or cleared area and flight time at alpha = 0.05 (test missions)

| Scenario | Policy | Cells cleared (%) | Flight time (s) | Verifier time (s) | Looks per mission | Empty-look share | Messages (auction / broadcast) |
|---|---|---|---|---|---|---|---|
| scout_alt_1 | Scout-only certificate | 87.7 | 6483 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_1 | B0 visited means cleared | 96.5 | 6483 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_1 | B1 assumed POD 0.8 | 58.3 | 6483 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_1 | B1 POD table by altitude | 58.3 | 6483 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_1 | B4 Platt-type estimate, no guarantee | 96.6 | 6483 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | Scout-only certificate | 84.7 | 4800 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | SweepBound | 92.9 | 14088 | 9288 | 194.9 | 0.98 | 556 / 20353 |
| scout_alt_None | Independence ablation | 92.9 | 14088 | 9288 | 194.9 | 0.98 | 556 / 20353 |
| scout_alt_None | Second pass by score, no paired model (C2 comparator) | 90.4 | 14377 | 9577 | 231.0 | 0.99 | 670 / 61298 |
| scout_alt_None | B6 greedy lowest score | 90.4 | 14377 | 9577 | 231.0 | 0.99 | 670 / 61298 |
| scout_alt_None | B5 single-UAV certified planner | 91.2 | 9589 | 4789 | 110.7 | 0.97 | 221 / 8363 |
| scout_alt_None | B2 low-altitude lawnmower | 89.0 | 12800 | 12800 | 1600.0 | 1.00 | 0 / 0 |
| scout_alt_None | B3 high survey, low verification, fixed thresholds | 89.7 | 14380 | 9580 | 134.0 | 0.98 | 398 / 25288 |
| scout_alt_None | B0 visited means cleared | 87.8 | 4800 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | B1 assumed POD 0.8 | 56.3 | 4800 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | B1 POD table by altitude | 56.3 | 4800 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | B4 Platt-type estimate, no guarantee | 86.1 | 4800 | 0 | 0.0 | 0.00 | 0 / 0 |
| scout_alt_None | SweepBound, one verifier lost | 92.7 | 14195 | 9395 | 172.1 | 0.98 | 559 / 20377 |

## Table 5. Allocation: auction against the exact allocator on 10 x 10 instances; one verifier lost

| Scenario | Instances | Auction / exact value (mean) | Minimum | Messages (auction) | Messages (broadcast) | Missed with one verifier lost (%) | Area fall (points) | Allowed (points) |
|---|---|---|---|---|---|---|---|---|
| scout_alt_None | 196 | 1.000 | 1.000 | 13.5 | 30.5 | 2.23 | 0.2 | 55.0 |

## Table 6. Shift at alpha = 0.05: missed fraction (%) and cleared area (%)

| Scenario | Per-bin certificate | Global lambda | Global lambda, weighted | Drift injected, plain | Drift injected, with drift check | Missions with a refused bin |
|---|---|---|---|---|---|---|
| scout_alt_1 | 3.00 / 91.7 | 4.62 / 96.8 | 7.45 / 98.3 | 5.82 / 96.2 | 0.00 / 0.5 | 100.0 |
| scout_alt_None | 2.76 / 92.5 | 2.76 / 92.5 | 2.76 / 92.5 | 2.37 / 91.9 | 0.00 / 0.1 | 100.0 |

## Table 7. Ablations at alpha = 0.05: missed fraction (%) / cleared area (%)

| Scenario | Per-bin CRC | Global CRC | LTT | Half cell | Double cell | Wrong prior | Scout only, evidence ordering | Scout only, miss-curve ordering | Ordering AUC (evidence / miss curve / logistic) |
|---|---|---|---|---|---|---|---|---|---|
| scout_alt_1 | 4.73 / 87.7 | 7.41 / 95.5 | 0.05 / 39.7 | n/a | n/a | n/a | 4.73 / 87.7 | 4.50 / 87.5 | 0.840 / 0.859 / 0.858 |
| scout_alt_None | 2.08 / 92.9 | 2.08 / 92.9 | 2.08 / 92.7 | 2.15 / 92.7 | 2.03 / 93.0 | 2.09 / 92.9 | 2.35 / 84.7 | 2.91 / 91.9 | 0.858 / 0.646 / 0.760 |

## Table 8. Language front end and the LLM-only planner

| Quantity | Value |
|---|---|
| Model | Qwen/Qwen2.5-7B-Instruct |
| Test instructions (ambiguous) | 300 (166) |
| Questions asked on ambiguous instructions (%) | 100.0 |
| Questions asked on clear instructions (%) | 29.9 |
| Parse accuracy on committed clear instructions, miss rate / region (%) | 100.0 / 100.0 |
| Coverage of the true option, miss rate / region (%) | 87.0 / 91.3 |
| Certificate identical from parse and from truth (committed) | 94 of 94 |
| B8 missed fraction / cleared area (%) | 6.00 / 55.4 |
| Scout-only certificate on the same small missions, missed / cleared (%) | 0.00 / 0.0 |
