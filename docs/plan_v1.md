**SweepBound: Certified Second Looks for Multi-Agent UAV Search and Rescue**

Research and implementation plan, version 1

Md Anas Biswas, School of Computing, University of Portsmouth. 23 December 2026.

*Repository sweepbound-research (public). Drive root SWEEPBOUND_Research. Author list of the paper to be stated by the author before the manuscript is built.*

# **1. Summary**

Search and rescue (SAR) teams fly drones over an area and mark it as searched. Today a cell on the map counts as searched because a drone flew over it, not because the detector on the drone had a known chance of seeing a person there. A person the detector missed stays missed, and nobody can say how likely that is. SweepBound changes what "searched" means. Scout drones fly high and run an ordinary edge detector. Instead of a tick, every cell gets a score. A calibration step, run on held-out flight data, turns scores into a per-cell "chance a person was missed" that depends on altitude, light and pixel size. Verifier drones (low altitude or thermal) then bid for second looks at the doubtful cells under battery and time limits. The mission ends with a three-colour map (certified clear, cleared after a second look, could not clear) and a certificate: among the people present in the certified-clear area, the expected fraction missed is at most alpha, for an alpha the operator sets, such as 5 in 100.

The literature review (Section 2) found no paper that certifies a per-cell missed-person map for UAV SAR and allocates multi-UAV second looks against it. Every building block exists separately and will be cited. The nearest neighbour, RiskPath-PV (single UAV, solar panels, no second looks), means the paper must claim the combination and three specific mechanisms, not "first conformal planner". The three mechanisms are: (1) a cleared-area certificate for SAR built with conformal risk control at mission level; (2) a joint-miss model that says when a second look helps and when it cannot, calibrated on paired scout and verifier looks at the same person; (3) a risk-budgeted auction among verifier agents whose guarantee survives the agents' own choice of where to look.

Everything runs on public aerial SAR datasets and a mission simulator that resamples real detector outputs by altitude and light bin, the same pattern used by the closest published work. No new flights and no paid model calls are needed. The optional language-model front end runs a local open model and never touches the guarantee.

# **2. Literature and novelty**

## **2.1 What is established**

**UAV SAR detection on the edge and altitude effects.** Martinez-Alpiste, Golcarenarenji, Wang and Alcaraz-Calero built a portable YOLOv3 human detector for SAR drones with a speed, accuracy and portability trade-off (ESWA 2021) \[1\], real-time human detection from UAV optical imagery (IJRS 2021) \[2\], an illumination-aware RGB and thermal fusion for day and night human detection (ESWA 2022) \[3\] and low-pixel infrared detection at several altitudes (DIVANet 2020) \[4\]. Woodford and Golcarenarenji report a maritime SAR CNN at 33 FPS on a Jetson Orin \[5\], and Golcarenarenji and Mohasseb an explainable maritime SAR detector on the edge \[6\]. Dumenčić et al. feed YOLOv8 recall per ground-sampling-distance band into an ergodic search planner and validated it in a wilderness trial \[7\]. AegisBench shows that in low light recall of three aerial person detectors collapses to zero with no visible warning \[8\]. A Dec 2026 study shows thermal recall follows pixels on the sensor and maps a pixel requirement to altitudes of about 45 to 180 m \[9\]. These papers report accuracy, speed and explainability. None turns detector output into a search decision with a guarantee.

**Probabilistic search and revisits.** Koopman and Stone define probability of containment (POC), probability of detection (POD) and probability of success (POS = POC × POD), and the Bayesian update after an unsuccessful look \[10\]. Waharte and Trigoni use altitude-dependent miss and false-alarm probabilities on a grid \[11\]. Ha and Cho pair a high-altitude and a low-altitude drone on a probability grid \[12\]. Loewenich et al. compare a low survey with a high survey plus low verification, using measured recall and false-positive rate per altitude; their decision table and code are public \[13\]. Gonzalez and Jaillet re-optimise fleet routes after visits with Bayesian updates \[14\]. Reid et al. show that revisits help only to the extent detection errors are random rather than systematic \[15\]. The Nov 2026 systematic review of 46 UAV SAR planning studies finds that in eight studies a visited cell cannot hold a missed person, only two calibrate detection against data, only three bound revisits, and no multi-vehicle formulation has had its predicted detection probability compared with field measurements \[16\]. Bortoff et al. evaluate coverage by cumulative POD and announce a minimum-POD planner that has not appeared \[17\]. A Dec 2026 man-overboard paper Platt-scales detector confidences into likelihood ratios and starts a validation phase when a cell's posterior is high; calibrated, not certified, single UAV \[18\].

**Agentic, LLM and multi-agent SAR.** SPARTAN adds per-agent LLM reasoning to hierarchical task planning for multi-UAV SAR under link loss \[19\]; a joint LLM and optimiser scheduler sets cell priorities from clues and assigns energy-limited drones \[20\]; UAV-CodeAgents plans missions with multi-agent ReAct and vision-language reasoning \[21\]; LEMUR flies a Tello with Gemini on an indoor course \[22\]; Giacomossi et al. reallocate SAR tasks by a distributed reverse auction after UAV losses \[23\]. None certifies a missed-victim rate.

**Conformal and certified perception in robotics.** Conformal risk control (CRC) bounds the expected value of any bounded monotone loss, such as a false-negative rate, at level alpha, and has a weighted variant for covariate shift \[24\]; Learn-then-Test (LTT) and RCPS give high-probability versions at the cost of conservatism \[25\]. Copley et al. apply CRC to YOLO on the AFO drone dataset to bound the fraction of undetected objects \[26\]. KnowNo builds conformal sets over LLM plan options and asks for help when the set is not a singleton \[27\]. MA-ICP calibrates margins across a robot team under the shift the team itself causes \[28\]; online conformal state probing controls a missed-query error while minimising how often an agent probes \[29\]. RiskPath-PV turns an operator miss rate into a coverage constraint with weighted non-exchangeable CRC for one UAV with three altitude layers inspecting solar panels \[30\].

**SAR operations theory.** Koester and colleagues made POD measurable for ground searchers (sweep width, POD = 1 − exp(−coverage)) and give a night correction factor of 0.34 \[31, 32\]. Drone sweeps still borrow these human-searcher tables or pick POD by hand. Nobody has made a drone-sweep POD both data-driven and statistically certified. Koester is listed as a visiting researcher at the University of Portsmouth \[32\].

## **2.2 Nearest neighbours**

| **Paper**                                                        | **What it does**                                                                                                                                                         | **What it lacks against SweepBound**                                                                                                   | **Threat**                 |
|------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|----------------------------|
| RiskPath-PV, Frontiers Mech. Eng. 2026 \[30\]                    | One UAV, three altitude layers, Bayes updates; weighted CRC turns an operator miss rate into a coverage constraint; critical miss 0.049 at nominal 0.05 on solar plants. | Not people or SAR; one aircraft; no second looks or agents; no light conditioning; no cleared-area certificate with an uncleared list. | High (mechanism)           |
| Loewenich et al., Remote Sensing 2026 \[13\]                     | High survey plus low verification against an all-low survey; decision table from measured recall and false-positive rate; open code and data.                            | One UAV; choice made before flight; no distribution-free bound; no belief update; no agents.                                           | High (two-tier idea)       |
| Copley et al., COPA 2024 \[26\]                                  | CRC on YOLO for aerial and satellite images bounds the undetected fraction.                                                                                              | No cells, planning, revisits or agents.                                                                                                | Medium (calibration block) |
| Ha and Cho, Sensors 2018 \[12\]                                  | High and low drones share a probability grid.                                                                                                                            | Assumed detection probabilities; no guarantee.                                                                                         | Medium                     |
| Dumenčić et al., Drones 2025 \[7\]                               | YOLOv8 recall per GSD band drives ergodic search; field trial.                                                                                                           | Point estimates; one UAV; no verification looks.                                                                                       | Medium                     |
| Man-overboard search, arXiv 2612.28444 \[18\]                    | Platt-scaled likelihoods, Bayesian belief, validation phase on high-posterior cells.                                                                                     | Calibrated not certified; one UAV; no risk budget.                                                                                     | Medium                     |
| Online conformal state probing \[29\]                            | Controls missed-query error while minimising probing.                                                                                                                    | Not spatial, not UAV, not multi-agent.                                                                                                 | Medium (theory prior)      |
| Gonzalez and Jaillet, EJOR \[14\]                                | Fleet routing with Bayes updates and re-optimisation.                                                                                                                    | Analytic POD; no certificate.                                                                                                          | Low to medium              |
| MA-ICP \[28\]                                                    | Distributed conformal margins under self-caused shift.                                                                                                                   | Control margins, not search.                                                                                                           | Low to medium              |
| SPARTAN \[19\], LLM plus optimiser \[20\], UAV-CodeAgents \[21\] | LLM-driven multi-UAV SAR planning.                                                                                                                                       | No missed-victim guarantee.                                                                                                            | Low                        |
| Giacomossi et al. \[23\]                                         | Auction-based task reallocation after UAV loss.                                                                                                                          | No detection model or certificate.                                                                                                     | Low (prior for bidding)    |

Honest bottom line: no single paper does certified per-cell miss maps with multi-UAV second looks for SAR. RiskPath-PV, Loewenich et al. and Copley et al. together cover most of the parts. The paper must show mechanisms those three cannot provide, and Section 4 is built around that.

## **2.3 Claims the paper must not make**

- "First to apply conformal risk control to UAV path planning" (RiskPath-PV did it).

- "First high-then-low UAV search" (Ha and Cho 2018; Loewenich et al. 2026).

- "First to update the map after an unsuccessful look" (classic search theory; Gonzalez and Jaillet; Larsen et al.).

- "First data-driven POD for drones" (Dumenčić et al.; Bortoff et al.).

- "First conformal multi-agent framework" (MA-ICP) or "first agentic SAR" (UAV-CodeAgents, SPARTAN).

- "Guaranteed to find everyone" or any per-mission certainty. CRC bounds an expected miss rate over the calibration distribution.

## **2.4 Contributions**

1.  A formulation of multi-UAV SAR clearance as distribution-free risk control: scout detector scores become per-cell residual miss estimates conditioned on altitude, illumination and ground sampling distance, and a cell is cleared only when its certified residual risk is low enough, never because it was overflown.

2.  A calibrated joint-miss model for scout and verifier looks, estimated on paired observations of the same person, that makes second looks provably useful only where errors are not shared, and tells the planner where a second look cannot help.

3.  A risk-budgeted multi-agent allocation in which verifier agents bid for second looks under battery and time limits, with a mission-level calibration so the certificate stays valid although the agents choose where to look, and a weighted correction when mission conditions drift from calibration conditions.

4.  A reproducible semi-synthetic evaluation that resamples real detector outputs by altitude and illumination bin from public SAR datasets, showing empirical miss rates at or below alpha where assumed-POD baselines break it, together with the flight-time cost of certification.

# **3. Problem setting and failure model**

## **3.1 Setting**

A search area is a grid of N cells. An unknown number of people are present; the prior chance of presence in cell c is π_c (uniform or scenario-based). Two kinds of agents fly: scouts S, at a high altitude band with an RGB camera and an edge detector, and verifiers V, at a low altitude band or with a thermal camera. Each agent has a flight-time budget. A coordinator agent holds the shared map. The mission must return, for every cell, one of three labels: certified clear, cleared after a second look, or not cleared, plus a certificate that states alpha and the budgets used. Cells that are not cleared are handed to ground teams.

## **3.2 Failure model**

The method must stay correct, or say that it cannot certify, under the following. (a) Silent detector failure: in low light the scout recall can fall to near zero with no visible sign \[8\]. (b) Correlated misses: a person hidden by a tree or camouflage is missed by the scout and by the verifier for the same reason, so a second look adds less than independence predicts \[15\]. (c) Condition shift: mission altitude, light or scene differ from the calibration flights. (d) Agent failure: a verifier is lost or its link drops mid-mission. (e) Wrong prior: π_c is misplaced. (f) Mis-parsed intent: the language front end reads the operator's risk target wrongly. The certificate is defined so that (a) to (c) lower the certified-clear area rather than the validity of the bound, (d) degrades area not validity, (e) changes only which cells are re-looked first, and (f) is caught by a confirmation question.

# **4. Method**

## **4.1 Overview**

Figure 1 of the paper is a banded pipeline: scout pass (cells get scores), calibrated miss map, verifier bids, second looks, final three-colour map with the certificate printed on it. The five bands are the five stages below.

## **4.2 Cells, footprints and bins**

A camera at altitude h with sensor width w_s pixels and horizontal field of view θ covers a footprint of width 2h·tan(θ/2) with a ground sampling distance (metres per pixel)

> *GSD(h) = 2h·tan(θ/2) / w_s.* (1)

Cell size is the scout footprint at the scout altitude, so one scout frame covers one cell. Conditions are binned by observable quantities available in flight: altitude band a(h) from telemetry and an illumination band l from the frame's mean luminance. A bin is b = (a, l). Each dataset image is assigned a bin the same way, so calibration bins and mission bins match by construction.

## **4.3 Looks and scores**

A look at cell c by an agent of type k in bin b returns the maximum detector score for the person class in the frame, s_c^k ∈ \[0, 1\], with 0 when nothing is detected. A scout look gives s_c^S; a verifier look gives s_c^V. A cell is a candidate when s_c^S ≥ τ_S, a detection threshold set on development data; candidates are reported to the operator and are not part of the clearance problem.

## **4.4 Residual miss estimate and clearance rule**

For a non-candidate cell, the residual miss estimate is the calibrated chance that a person is present and was missed given what was seen. With scout only,

> *r_c^S = m_b(s_c^S) = P(person present \| s^S = s_c^S, bin b),* (2)

fitted by isotonic regression of the presence indicator on the score within each bin, on development data. After a verifier look,

> *r_c^SV = m_b,b'(s_c^S, s_c^V),* (3)

fitted on paired looks (Section 4.6). The clearance rule clears cell c when its current estimate is at or below a level λ:

> *clear(c; λ) = 1\[ r_c ≤ λ \], r_c = r_c^SV if re-looked, else r_c^S.* (4)

Lower λ clears fewer cells. The estimates in (2) and (3) are only used for ordering and for the bids; the guarantee comes from λ, chosen in 4.5, not from the fit being exact.

## **4.5 The certificate by conformal risk control**

A mission m produces a set of cleared cells C_m(λ). Let K_m be the number of people present in mission m and K_m(λ) the number of them inside C_m(λ). The mission loss is the missed fraction

> *L_m(λ) = K_m(λ) / max(K_m, 1),* (5)

which is non-decreasing in λ and bounded by 1. CRC \[24\] chooses λ from n calibration missions by

> *λ̂ = sup{ λ : (1/(n+1)) Σ_m L_m(λ) + 1/(n+1) ≤ α },* (6)

and then, for a fresh mission drawn from the same distribution as the calibration missions,

> *E\[ L\_{n+1}(λ̂) \] ≤ α.* (7)

In words: among people present in the area the mission certifies as clear, at most a fraction alpha are missed, on average over missions. The unit of calibration is the whole mission, including the agents' decisions inside it, so the agents' choices do not break exchangeability (Section 4.8). The allocation (4.7) does not use λ; it uses a fixed development level λ_0, and λ̂ is applied only in the final clearance decision, which keeps (4) monotone in λ. A high-probability version uses LTT with a fixed-sequence test over the same λ grid \[25\]; both are reported, CRC as the main result.

## **4.6 Joint-miss model for second looks**

A second look helps only if the verifier can see what the scout could not. The joint model is estimated on paired looks at the same person: the same track seen at a high and a low altitude in SeaDronesSee video, and synchronised RGB and thermal frames in WiSARD. For presence, the paired score distribution P(s^S, s^V \| present, b, b') is kept as an empirical pool, not factorised. The expected gain of a second look at a non-candidate cell is the chance that it becomes clearable:

> *g_c = π̃\_c · P( m_b,b'(s_c^S, S^V) ≤ λ_0 \| s^S = s_c^S ) − 1\[ r_c^S ≤ λ_0 \],* (8)

with π̃\_c the current presence weight and S^V drawn from the paired pool conditioned on the scout score bin. Where misses are correlated (occlusion, low light), g_c is small and the planner spends no budget there; those cells stay "not cleared". An independence ablation replaces the paired pool by the product of marginals and is expected to break the certificate in the correlated bins (claim C3).

## **4.7 Risk-budgeted multi-agent allocation**

Each verifier i has a remaining budget B_i (seconds of flight), a position, a speed and a dwell time per look. The cost of inserting cell c into its route is the added travel plus dwell, t_i(c). The allocation maximises the expected number of cells that become clearable subject to budgets:

> *max_x Σ_c Σ_i g_c · x_ic s.t. Σ_c t_i(c) · x_ic ≤ B_i for each i, Σ_i x_ic ≤ 1, x_ic ∈ {0, 1}.* (9)

The multi-agent mechanism is a sequential single-item auction \[33\]: the coordinator announces the open cells; every verifier bids its marginal cost t_i(c) for each; the coordinator awards the cell with the best gain per cost, the winner updates its route and budget, and the round repeats until no bid fits. Because bids are marginal costs on the agent's own route, the mechanism needs only local route knowledge and a small number of messages, and it continues when an agent drops out (its awarded cells return to the pool). An exact solver (CP-SAT on (9)) is run on small instances as the reference allocator.

Algorithm 1 (mission). 1: scouts sweep the grid; every cell gets s_c^S and a bin. 2: candidates (s_c^S ≥ τ_S) are reported. 3: for the rest, compute r_c^S and g_c. 4: run the auction; verifiers fly their routes; re-looked cells get s_c^V and r_c^SV. 5: apply clear(c; λ̂). 6: output the three-colour map, the uncleared list and the certificate (α, budgets used, bins seen).

## **4.8 A guarantee that survives the agents' own choices and condition drift**

Because the calibration unit is the mission, the policy that chooses re-looks is inside the unit, and the test missions are exchangeable with the calibration missions whenever they are produced by the same conditions. When conditions drift, the mission bin composition changes. The weighted form of CRC \[24\] with weights w_m equal to the likelihood ratio of the test to calibration bin composition is then used:

> *λ̂\_w = sup{ λ : Σ_m w_m L_m(λ) / (Σ_m w_m + w\_{n+1}) + w\_{n+1} / (Σ_m w_m + w\_{n+1}) ≤ α },* (10)

with the weights estimated from the bin frequencies, which are observable in flight. When a mission contains bins with fewer than n_min calibration missions, SweepBound refuses to certify those cells: they are labelled "not cleared (no calibration)". This is the planned answer to silent low-light failure.

## **4.9 Optional language front end**

An operator writes the mission intent in plain words ("clear the bay east of the pier before dark, accept 5 in 100"). A local open model (Qwen2.5-7B, no paid calls) parses it into α, time limit and priority cells. A KnowNo-style check \[27\] asks the operator a question when the parsed α or area is ambiguous. The certificate is computed from the parsed parameters only, so removing the model changes nothing in it (claim D1). This component is Tier 2 and can be dropped without touching the main results.

## **4.10 Outputs**

Three-colour certificate map; the list of uncleared cells with the reason (risk above λ̂, no calibration bin, budget exhausted); the certificate line; Grad-CAM maps on scout frames of uncleared cells for the operator, linking the paper to the supervisor's explainability work.

# **5. Evaluation design**

## **5.1 Data**

| **Dataset**                                                | **Per-image altitude**                      | **Light**                                         | **Role in SweepBound**                                                                                                       | **Access**               |
|------------------------------------------------------------|---------------------------------------------|---------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|--------------------------|
| SeaDronesSee ODv2 and MOT (Varga et al., WACV 2022) \[34\] | Yes, per frame, 5 to 260 m, with timestamps | Luminance bins from frames                        | Main calibration and test pool; MOT tracks give the same person at high and low altitude for paired scout and verifier looks | Open                     |
| WiSARD (Broyles, Hayner, Leung, IROS 2022) \[35\]          | To confirm in annotations                   | Dawn, dusk, night present; per-image tags derived | 15,453 synchronised RGB and thermal pairs: paired RGB scout and thermal verifier looks                                       | Open                     |
| MOBDrone (Cafarelli et al., 2022) \[36\]                   | Six bands, 10 to 60 m                       | No labels                                         | Altitude-band shift test (sample of frames)                                                                                  | Open, CC BY 4.0          |
| AFO (Gąsienica-Józkowy et al., 2021) \[37\]                | No                                          | No labels                                         | Maritime shift test; links to the supervisor's maritime SAR work                                                             | Open (Kaggle)            |
| HERIDAL (Božić-Štulić et al., IJCV 2019) \[38\]            | No                                          | No                                                | Land shift test; GSD estimated from box sizes                                                                                | Open                     |
| NOMAD (Russell Bernal et al., WACV 2024) \[39\]            | Five distance bands, 10 to 90 m             | To confirm                                        | Occlusion levels for the correlated-miss test                                                                                | Request process to check |

Illumination labels are derived, not given: luminance bins from the frames, and sun elevation from SeaDronesSee timestamps as a check. This is stated in the paper. Calibration and test pools are split by video and by location, never by frame, so no scene appears on both sides.

## **5.2 Detectors**

Scout detector: a YOLO nano or small model fine-tuned on the SeaDronesSee training split for the person class (swimmer), and a second one fine-tuned on WiSARD RGB for land scenes. Verifier detectors: the same model applied to low-altitude frames, and a thermal model fine-tuned on WiSARD thermal. Inference is run once over every image and the scores are cached, so every later notebook is CPU-only. A public pretrained aerial person detector is used as the fallback if fine-tuning does not reach the published recall range on the validation split.

## **5.3 Mission simulator**

Each mission draws a grid (default 40 × 40 cells), places K people by the prior, assigns each cell a bin from a mission condition profile (one altitude band per agent type, a light band shared by the mission with within-mission variation), and samples scores: for a cell with a person, a positive-pool score for that bin; for an empty cell, a negative-pool score (false alarms included). A second look samples from the paired pool conditioned on the scout score. Flight time is the route length over speed plus dwell. This resampling pattern is the one used by Loewenich et al., Dumenčić et al., Bortoff et al. and RiskPath-PV; the new step is sampling paired scores. Development, calibration and test missions use disjoint video and location splits and disjoint seeds.

## **5.4 Baselines**

| **Code** | **Baseline**                                                                                            | **What it stands for**                                          |
|----------|---------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------|
| B0       | Visited means cleared: lawnmower at scout altitude, cell clear if no detection above a fixed confidence | The assumption the 2026 review criticises \[16\]                |
| B1       | Bayesian search with assumed POD (constant 0.8 and an altitude table)                                   | Koopman and Stone practice; Ha and Cho \[12\]                   |
| B2       | Low-altitude lawnmower only                                                                             | Strategy 1 of Loewenich et al. \[13\]                           |
| B3       | High survey plus low verification at a fixed threshold                                                  | Loewenich et al. \[13\], the strongest non-certified competitor |
| B4       | Platt-calibrated POD without a guarantee                                                                | Dumenčić et al. \[7\]; man-overboard search \[18\]              |
| B5       | Single-UAV CRC altitude planner                                                                         | RiskPath-PV style \[30\]                                        |
| B6       | Greedy revisit by lowest scout score                                                                    | Greedy belief heuristics \[11\]                                 |
| B7       | Centralised exact allocator (CP-SAT on (9))                                                             | Upper reference for the auction                                 |
| B8       | Local-LLM-only planner (Tier 2)                                                                         | LLM-direct variant of \[20\]                                    |

## **5.5 Metrics**

Per mission and per bin: empirical missed fraction L_m(λ̂) against α; certified-clear area fraction A = \|C_m\| / N; uncleared fraction and its reasons; total flight time and verifier load (re-looks spent on empty cells); number of messages in the auction; area kept after one verifier is lost. Validity is reported as the mean missed fraction with a 95% bootstrap interval over test missions, overall and per bin.

## **5.6 Preregistered claims**

The claims below are written to docs/preregistration.md and committed before any test mission is generated. Margins are fixed now and not moved later.

- **C1 (validity).** For α in {0.02, 0.05, 0.10}, the mean missed fraction over test missions is at most α + 0.01 overall and in every bin with at least 200 test missions.

- **C2 (second looks add certified area).** At α = 0.05 and equal total flight time, SweepBound's certified-clear area exceeds scout-only CRC by at least 10 points of area.

- **C3 (joint miss).** The independence ablation exceeds α by at least 0.02 in at least one correlated bin (low light or high occlusion); the paired model holds C1 there.

- **C4 (allocation).** The auction reaches at least 95% of the exact allocator's certified area on 10 × 10 instances, with at most one tenth of the messages of a broadcast scheme; with one verifier lost at mid-mission the certificate still holds and area falls by no more than that verifier's share of budget plus 5 points.

- **C5 (baselines).** B0, B1 and B3 exceed α in at least one bin; B5 meets α only with at least 20% more flight time or at least 10 points less certified area.

- **C6 (shift).** Under cross-dataset shift (calibrate on SeaDronesSee, test on MOBDrone and AFO; calibrate on WiSARD, test on HERIDAL) the plain certificate exceeds α; weighted CRC brings it within α + 0.01, or the refusal rule removes the unsupported bins. Which of the two happens is reported as found.

- **D1 (front end, Tier 2).** The certificate is identical with and without the language model on 300 operator instructions; ambiguous instructions trigger a question in at least 90% of cases.

## **5.7 Ablations**

- No binning (one global calibration) against altitude-only, light-only and both.

- Isotonic estimate against a logistic estimate for (2) and (3) (ordering quality only; the certificate does not depend on it).

- CRC against LTT at the same α (area cost of the high-probability bound).

- Auction against exact and against greedy by lowest score.

- Cell size at half and double the footprint.

- Wrong prior: π_c shifted to the wrong half of the grid.

## **5.8 What is reported if a claim fails**

A failed claim is not written up as a finding. The rule is to dig deeper on development data first (finer bins, a better paired pool, a different detector, a different allocation rule), record the change as a numbered amendment in docs/amendments.md, and only then reopen the frozen test. Results are still reported as found; the paper is built on the mechanism that holds.

# **6. Figures and tables planned**

| **Figure** | **Content**                                                                                                                                                                      | **Style**                                                         |
|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| 1          | Banded framework pipeline: scout pass, calibrated miss map, bids, second looks, three-colour certificate map with the certificate text                                           | Coloured bands, agents drawn as icons, arrows for bids and awards |
| 2          | Mechanism of the joint-miss model: paired scout and verifier scores for the same person, independence against paired pool, where the gain g_c is large and where it is near zero | Two-panel mechanism figure                                        |
| 3          | The auction: open cells, bids as marginal costs, awards, route updates, agent loss and recovery                                                                                  | Per-component diagram                                             |
| 4          | Validity: missed fraction against α per bin for SweepBound and B0 to B6                                                                                                          | Line plot with the α line                                         |
| 5          | Certified-clear area against flight time, SweepBound against B3 and B5                                                                                                           | Line plot                                                         |
| 6          | Shift: plain against weighted certificate, with the refusal share                                                                                                                | Bar plot                                                          |
| 7          | Example mission maps: three-colour certificate maps for one mission under SweepBound and B3                                                                                      | Map panels                                                        |
| 8          | Grad-CAM on uncleared cells                                                                                                                                                      | Image panel                                                       |

All figures are written by the notebooks at 600 dpi with the paper's names in legends and axes; no pink. Tables: data summary, calibration bins and sizes, main validity table, area and flight-time table, allocation table, shift table, ablation table.

# **7. Implementation plan**

## **7.1 Repository and Drive**

Standard layout: Drive root SWEEPBOUND_Research/, public repository sweepbound-research with src/, notebooks/, tests/, tools/commit_cell.py, docs/ (plan_v1.md, design_log.md, preregistration.md, amendments.md), data/ (caches of scores, not images), reports/, figures/, paper/. Git identity and token are restored from an existing project's Drive folder by notebook 00 and never printed or committed. Every notebook ends with the standard commit cell; src/ changes are %%writefile cells followed by importlib.reload; every built notebook is executed offline before it is uploaded; the design log states CPU or GPU for each notebook from a written count of model calls. Nothing in the code depends on a specific GPU. Datasets are downloaded into Drive once and reused; the repository stores only score caches and results.

## **7.2 Modules**

config.py (bins, grid, α grid, seeds), data_download.py, detector.py (fine-tune, inference, score cache), bins.py (altitude and luminance binning, GSD), pools.py (positive, negative and paired score pools by bin), estimate.py (isotonic and logistic fits for (2) and (3)), certify.py (CRC, weighted CRC, LTT), simulator.py (grid, prior, flights, sampling), agents.py (scout, verifier, coordinator, budgets, loss of an agent), auction.py (sequential single-item auction), allocator_cpsat.py, baselines.py (B0 to B8), metrics.py, shift.py, llm_front.py (Tier 2), paper_figures.py, paper_tables.py.

## **7.3 Notebooks**

| **Notebook**                 | **What it does**                                                                                                                                                                   | **Runtime (from counts)**                                                                                                                                                  | **Gate or output**                                         |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| 00_setup                     | Repository, credentials, layout, config, unit tests.                                                                                                                               | CPU                                                                                                                                                                        | G0: tests pass                                             |
| 01_data_and_detectors        | Downloads SeaDronesSee, WiSARD, MOBDrone sample, AFO, HERIDAL; fine-tunes the scout and verifier detectors; runs inference once over about 130,000 images; writes the score cache. | GPU: fine-tuning about 450,000 image passes per model (two to three models) plus about 130,000 inference images; resumable per dataset; commits at the end of each session | Score cache committed; detector validation recall reported |
| 02_bins_and_pools            | Assigns bins and GSD; builds positive, negative and paired pools; split by video and location; pool size table.                                                                    | CPU, no model calls                                                                                                                                                        | Pools committed                                            |
| 03_estimates_and_certificate | Fits (2) and (3); development missions (2,000); scout-only CRC and LTT on 1,000 calibration missions per α; joint-miss gain table.                                                 | CPU: about 3 × 3,000 missions of 1,600 cells                                                                                                                               | G1 (7.4)                                                   |
| 04_agents_and_allocation     | Auction, exact allocator on 200 small instances, mission loop, baselines B0 to B7 on development missions; agent-loss injection.                                                   | CPU: about 10 policies × 2,000 missions, plus CP-SAT                                                                                                                       | G2 (7.4)                                                   |
| 05_freeze_and_test           | Writes and commits docs/preregistration.md; generates 5,000 test missions from the held-out split; runs SweepBound and B0 to B7 at three α values.                                 | CPU: about 10 × 3 × 5,000 missions                                                                                                                                         | C1 to C5                                                   |
| 06_shift_and_ablations       | Cross-dataset shift, weighted CRC, refusal rule, all ablations of 5.7.                                                                                                             | CPU                                                                                                                                                                        | C6, ablation tables                                        |
| 07_llm_front_end             | Tier 2: local Qwen2.5-7B parsing of 300 operator instructions, KnowNo-style question rule, B8.                                                                                     | GPU: about 300 × 3 = 900 calls, cached by content                                                                                                                          | D1                                                         |
| 08_paper_figures_tables      | All figures at 600 dpi, tables, numbers JSON checked against reports/.                                                                                                             | CPU                                                                                                                                                                        | None                                                       |

## **7.4 Gates and the dig-deeper rule**

- **G0 (after 00):** unit tests pass for binning, pools, CRC on a synthetic case with known miss rate, and the auction on a hand-checked instance.

- **G1 (after 03, development missions only):** scout-only CRC holds α on development missions; the paired pool shows a correlated-miss bin (joint miss above the product of marginals by at least 0.05) in at least one dataset. If no correlation appears anywhere, C3 becomes an ablation and the occlusion data (NOMAD) is added before the freeze; the paper is not turned into an audit.

- **G2 (after 04):** the auction reaches 95% of the exact allocator on development instances and SweepBound beats B3 on certified area at equal flight time on development missions. If not, the gain rule (8) and the bid rule are reworked on development data and the change is logged as an amendment.

- **Freeze:** notebook 05 writes and commits docs/preregistration.md before it generates a test mission. Test seeds, test split and margins are fixed there.

## **7.5 Reproducibility**

All randomness is seeded by mission index and stage. Detector scores are cached by image hash and model revision. Missions are fully determined by (seed, split, condition profile). Every number in the manuscript is read from reports/ by notebook 08 and written to a numbers JSON that the manuscript build reads.

# **8. Reviewer objections and planned answers**

| **Objection**                                                       | **Answer in the paper**                                                                                                                                                                   |
|---------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| "This is RiskPath-PV applied to people."                            | Three mechanisms it cannot provide: joint-miss calibration, illumination conditioning with refusal, multi-agent risk budgets. B5 is RiskPath-style and is beaten on area at equal α (C5). |
| "Conformal needs exchangeability, but agents choose where to look." | The calibration unit is the mission, so the choices are inside the unit; condition drift is handled by weighted CRC and refusal (4.8, C6).                                                |
| "Second-look errors are correlated."                                | That is contribution 2: the paired pool, the gain rule (8), and C3.                                                                                                                       |
| "The guarantee is marginal, not per mission."                       | Stated plainly in the method. Per-bin results and the LTT high-probability variant are reported.                                                                                          |
| "No real flights."                                                  | Semi-synthetic resampling of real detector outputs, the pattern of the closest published work; splits by video and location; a field protocol is given as future work.                    |
| "Calibration does not match mission conditions."                    | C6: the violation is shown, then the weighted correction or refusal.                                                                                                                      |
| "Where does the prior come from; does the bound depend on it?"      | The miss fraction in (5) is over people present, so the bound does not use the prior; the prior only orders re-looks. Wrong-prior ablation.                                               |
| "Why multi-agent? A central optimiser would do."                    | B7 against the auction: near-equal area, fewer messages, graceful agent loss (C4).                                                                                                        |
| "The language model adds nothing."                                  | It is an optional interface; D1 shows the certificate is unchanged without it.                                                                                                            |
| "Cells and frames do not align; one person spans cells."            | Cell size from the footprint; detections mapped to cells by footprint; cell-size ablation.                                                                                                |
| "False positives waste verifier time."                              | Verifier load reported; the density regime analysis of Loewenich et al. is included.                                                                                                      |

# **9. Risks and items to verify**

- SeaDronesSee MOT per-frame altitude and track identity across altitude changes must be confirmed in notebook 01; if tracks do not span altitude bands, paired high and low looks come from WiSARD only and from MOBDrone bands.

- WiSARD and NOMAD per-image altitude and light fields must be checked in the annotation files; NOMAD access may need a request.

- Illumination labels are derived from luminance; the paper says so. If low-light pools are too small for calibration, the refusal rule applies and the low-light result is a refusal result, which is still a result.

- Fine-tuned detector recall must land in the published range for SeaDronesSee; otherwise a public pretrained aerial detector is used and stated.

- A Bortoff et al. follow-up (minimum-POD planner) may appear; a targeted search is rerun before the manuscript is written.

- Several key sources are 2026 preprints (the systematic review, SPARTAN, arXiv 2611.16524, MA-ICP, arXiv 2612.28444); their status is rechecked at manuscript time.

# **10. Candidate titles**

Every candidate contains UAV, search and rescue, and agent or multi-agent. The first is the working title.

5.  SweepBound: Certified Second Looks for Multi-Agent UAV Search and Rescue

6.  Risk-Budgeted Multi-Agent UAV Search and Rescue with Conformal Miss-Rate Certificates

7.  When Is a Cell Clear? Calibrated Missed-Person Maps for Multi-Agent UAV Search and Rescue

8.  Scout and Verifier Agents: Joint-Miss Calibration for Second Looks in UAV Search and Rescue

9.  Bidding for Second Looks: Distribution-Free Risk Allocation among UAV Agents in Search and Rescue

10. Altitude- and Illumination-Aware Certified Clearance for Multi-Agent UAV Search and Rescue

11. From Detector Scores to Cleared Areas: Conformal Risk Control for Multi-Agent UAV Search and Rescue

# **11. References**

\[1\] I. Martinez-Alpiste, G. Golcarenarenji, Q. Wang, J. M. Alcaraz-Calero, "Search and rescue operation using UAVs: A case study," Expert Systems with Applications 178 (2021) 114937. doi:10.1016/j.eswa.2021.114937

\[2\] G. Golcarenarenji, I. Martinez-Alpiste, Q. Wang, J. M. Alcaraz-Calero, "Efficient real-time human detection using unmanned aerial vehicles optical imagery," International Journal of Remote Sensing 42(7) (2021) 2440-2462. doi:10.1080/01431161.2020.1862435

\[3\] G. Golcarenarenji, I. Martinez-Alpiste, Q. Wang, J. M. Alcaraz-Calero, "Illumination-aware image fusion for around-the-clock human detection in adverse environments from unmanned aerial vehicle," Expert Systems with Applications 204 (2022) 117413. doi:10.1016/j.eswa.2022.117413

\[4\] I. Martinez-Alpiste, G. Golcarenarenji, Q. Wang, J. M. Alcaraz-Calero, "Real-time low-pixel infrared human detection from unmanned aerial vehicles," DIVANet 2020 (ACM). doi:10.1145/3416014.3424600

\[5\] M. Woodford, G. Golcarenarenji, "Robust maritime search and rescue with UAVs on the edge," 9th Int. Symposium on Innovative Approaches in Smart Technologies (IEEE, 2025). https://ieeexplore.ieee.org/abstract/document/11101745/

\[6\] G. Golcarenarenji, A. Mohasseb, "An explainable CNN-based approach for maritime search and rescue on edge," ICARAI 2025 (IEEE).

\[7\] S. Dumenčić, L. Lanča, K. Jakac, S. Ivić, "Experimental validation of UAV search and detection system in real wilderness environment," Drones 9(7) (2025) 473. doi:10.3390/drones9070473

\[8\] "AegisBench: Auditing aerial search-and-rescue person detection under the conditions it is deployed in," arXiv:2611.00077 (2026).

\[9\] "Sensor pixels, not input pixels: Planning flight altitudes for thermal person detection from UAVs in search and rescue," arXiv:2612.32479 (2026).

\[10\] L. D. Stone, Theory of Optimal Search, 2nd ed., INFORMS, 2004; B. O. Koopman, Search and Screening, 1946/1980.

\[11\] S. Waharte, N. Trigoni, "Supporting search and rescue operations with UAVs," University of Oxford. http://www.cs.ox.ac.uk/files/3198/submission_waharte.pdf

\[12\] I.-K. Ha, Y.-Z. Cho, "A probabilistic target search algorithm based on hierarchical collaboration for improving rapidity of drones," Sensors 18(8) (2018) 2535. doi:10.3390/s18082535

\[13\] F. Loewenich, F. Maire, J. Sandino, F. Gonzalez, "Fly high or fly low? Selecting time-efficient UAV search strategies for high-recall aerial detection," Remote Sensing 18(18) (2026) 3129. doi:10.3390/rs18183129. Code: https://github.com/roguebytes/uav-survey-strategy-simulation

\[14\] L. Gonzalez, P. Jaillet, fleet search routing with Bayesian updating and re-optimisation, European Journal of Operational Research (as cited in \[16\]; full details to confirm).

\[15\] Reid et al., revisiting and systematic detection error in UAV search, AIAA SciTech (as cited in \[16\]; full details to confirm).

\[16\] Dantas, Martins, Chaves, Shiguemori, "A systematic review of planning and routing strategies for UAV-based search and rescue operations: Methods, evidence, and research gaps," Preprints.org 202611.1491 (2026), not peer-reviewed. doi:10.20944/preprints202611.1491.v1

\[17\] Z. Bortoff et al., "Using target detection probability to evaluate area coverage by a UAV," ICUAS 2025. https://cdcl.umd.edu/papers/icuas25.pdf

\[18\] "Autonomous aerial man-overboard search operations," arXiv:2612.28444 (2026).

\[19\] L. Yuan, J. McFadden, S. Ponomarev, C. G. Brinton, "Collaborative autonomy under limited communication: Planning, reasoning, and multi-agent coordination" (SPARTAN), arXiv:2612.23458 (2026).

\[20\] Y. Zhang et al., "A joint LLM and optimization agent solution for drone scheduling in victim search missions," arXiv:2611.16524 (2026). Code: https://github.com/1643204431/llm-uav-victim-search

\[21\] O. Sautenkov et al., "UAV-CodeAgents: Scalable UAV mission planning via multi-agent ReAct and vision-language reasoning," arXiv:2505.07236 (2025).

\[22\] A. Dong et al., "LEMUR: Large language model-enabled multimodal UAV for rescue," AIAA 2025-106062. doi:10.2514/6.2025-106062

\[23\] Giacomossi et al., "Market-based replanning for safety-critical UAV swarms in SAR missions," MIPRO (as cited in \[16\]; full details to confirm).

\[24\] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster, "Conformal risk control," ICLR 2024. arXiv:2208.02814

\[25\] A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei, "Learn then test: Calibrating predictive algorithms to achieve risk control," arXiv:2110.01052; S. Bates et al., "Distribution-free, risk-controlling prediction sets," J. ACM 68(6) (2021).

\[26\] V. Copley, G. Finlay, B. Hiett, "The uncertain object: Application of conformal prediction to aerial and satellite images," PMLR 230 (COPA 2024) 73-89.

\[27\] A. Z. Ren et al., "Robots that ask for help: Uncertainty alignment for large language model planners" (KnowNo), CoRL 2023, PMLR 229. arXiv:2307.01928

\[28\] D. M. Cherenson, D. Panagou, "Distributed interactive conformal prediction for multi-agent systems" (MA-ICP), arXiv:2611.29037 (2026). Code: https://github.com/dcherenson/maicp

\[29\] P. Talli, P. Popovski, O. Simeone, "Risk-aware online conformal state probing," arXiv:2609.25889 (2026).

\[30\] "RiskPath-PV: Risk-aware adaptive UAV path planning for automated inspection of photovoltaic arrays," Frontiers in Mechanical Engineering 12 (2026) 2000551. doi:10.3389/fmech.2026.2000551 (author order per the Frontiers page)

\[31\] R. J. Koester, D. C. Cooper, J. R. Frost, R. Q. Robe, "Sweep width estimation for ground search and rescue," US Coast Guard report (2004); R. J. Koester et al., Wilderness and Environmental Medicine 25(2) (2014) 132-142.

\[32\] R. J. Koester, "Land search and rescue probability of detection: New sweep width values, correction factors, models, and detection model validation," Journal of Search and Rescue 4(1) (2020). doi:10.61618/XNXL8704

\[33\] S. Koenig, C. Tovey, M. Lagoudakis, V. Markakis, D. Kempe, P. Keskinocak, A. Kleywegt, A. Meyerson, S. Jain, "The power of sequential single-item auctions for agent coordination," AAAI 2006.

\[34\] L. A. Varga, B. Kiefer, M. Messmer, A. Zell, "SeaDronesSee: A maritime benchmark for detecting humans in open water," WACV 2022. arXiv:2105.01922. https://seadronessee.cs.uni-tuebingen.de

\[35\] D. Broyles, C. R. Hayner, K. Leung, "WiSARD: A labeled visual and thermal image dataset for wilderness search and rescue," IROS 2022. arXiv:2309.04453

\[36\] D. Cafarelli et al., "MOBDrone: A drone video dataset for man overboard rescue," ICIAP 2022. arXiv:2203.07973. doi:10.5281/zenodo.5996890

\[37\] J. Gąsienica-Józkowy, M. Knapik, B. Cyganek, "An ensemble deep learning method with optimized weights for drone-based water rescue and surveillance" (AFO dataset), Integrated Computer-Aided Engineering 28(3) (2021). doi:10.3233/ICA-210649

\[38\] D. Božić-Štulić, Ž. Marušić, S. Gotovac, "Deep learning approach in aerial imagery for supporting land search and rescue missions" (HERIDAL), International Journal of Computer Vision 127 (2019) 1256-1278.

\[39\] A. Russell Bernal et al., "NOMAD: A natural, occluded, multi-scale aerial dataset, for emergency response scenarios," WACV 2024. arXiv:2309.09518
