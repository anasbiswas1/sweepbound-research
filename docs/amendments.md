# Amendments to plan v1

Every change to plan v1 after it was written is recorded here, with its reason, before the notebook that depends on it
is run. Plan v1 itself (`docs/plan_v1.md`) is not edited.

## Amendment 0 (notebook 00, 23 December 2026): decisions made while building the configuration

1. **Gate G0 scope.** Plan v1, Section 7.4, lists unit tests for binning, pools, conformal risk control and the
   auction under G0. Those modules are written by notebooks 02 to 04, so their tests arrive with them and run at G1
   and G2. Notebook 00 tests the layout, the configuration and the absence of tokens in the documents.
2. **Altitude bins.** Four bins from telemetry: (5, 30], (30, 60], (60, 100] and (100, 260] metres, chosen to cover
   SeaDronesSee's 5 to 260 m range with the verifier band at the bottom and the scout band in (60, 100]. Light bins
   are three bands of mean frame luminance (0 to 60, 60 to 120, 120 to 255). Both are observable in flight.
3. **Raw datasets outside the repository.** Downloads go to `SWEEPBOUND_Research/datasets/` on Drive and are
   reused across clones; the repository's gitignored `data/` holds only score caches and mission stores.
4. **Default fleet.** Two scouts, two RGB verifiers and one thermal verifier, each verifier with 900 flight seconds
   per mission, scout speed 10 m/s, verifier speed 6 m/s, dwell 8 s per second look. The grid is 40 by 40 cells with
   one to six people per mission. These are the development defaults; the test profile is fixed at the freeze.

## Amendment 1 (notebook 01, 23 December 2026): dataset access and detector choices

1. **SeaDronesSee is not fetched by the notebook.** The benchmark site requires registration and serves its archives
   from a Nextcloud folder. The archives are placed by hand in `SWEEPBOUND_Research/datasets/seadronessee/`; the
   notebook unpacks and indexes whatever it finds there on its next run. Until then the altitude-conditioned pools
   come from MOBDrone's six altitude bands (recorded per clip) and the illumination pools from WiSARD's day, dawn,
   dusk and night flights.
2. **HERIDAL and NOMAD are deferred.** The HERIDAL host did not answer and NOMAD needs a request. Both are shift sets
   in plan v1, Section 5.1, and are added when available; no claim depends on them.
3. **MOBDrone from its video archive.** The 5.5 GB video archive is used instead of the 243 GB image archive: frames
   are extracted from the videos at the annotated frame indexes, one annotated frame in ten per clip, because frames
   at 30 fps are near-duplicates. Altitude is read from an annotation field when present, else from the clip name.
4. **AFO from the Hugging Face copy** (CC BY-NC-SA 3.0, research use only); shift set only.
5. **Detectors.** yolo11s fine-tuned at 1280 px for 12 epochs with at most 8,000 training images per detector and
   whole videos or flights on one side of the split: one RGB scout detector (SeaDronesSee, WiSARD visual, MOBDrone)
   and one thermal verifier detector (WiSARD thermal). The low-altitude RGB verifier is the scout detector applied to
   low-altitude frames. Pretrained weights come from the ultralytics release.
6. **Illumination bins from mean frame luminance** (observable in flight, plan v1, Section 4.2); WiSARD's time-of-day
   tags are kept in the index as a check on the bins.
7. **Raw datasets outside the repository.** Downloads, extracted frames and training copies are never committed; the
   repository keeps the index (`data/index/`, gitignored but reproducible), the score caches and the reports.

## Amendment 2 (before notebook 02, 23 December 2026): changes from the plan v1 self-review

1. **Per-bin certificate.** Conformal risk control chooses one λ̂_b per (altitude, light) bin from the calibration
   missions' people in that bin, so the bound holds in every bin, not only on average. A mission's certificate lists
   the bins it used. Bins with fewer than `N_MIN_POSITIVES_PER_BIN` calibration positives are refused. The single
   global λ̂ of plan v1, Eq. (6), is kept as an ablation only.
2. **Fixed number of people per mission profile** (`PEOPLE_PROFILES` = 1, 3, 6). Within a profile the average of
   per-mission missed fractions equals the share of present people missed, which is the quantity reported. Missions
   with nobody present are used for verifier load and false alarms only, never for calibration.
3. **Prior-free miss curve as the clearance statistic.** The per-cell quantity is m_b(s) = P(S ≤ s | a person is
   present, bin b), the empirical distribution of matched detector scores of annotated people in bin b, replacing
   plan v1's P(person present | score). A cell is cleared when m_b(s_c) ≤ λ̂_b. The presence prior enters only the
   ordering of second looks (plan v1, Eq. 8).
4. **A second look is a sub-sweep.** A verifier covers a scout cell with k = ceil(scout footprint area / verifier
   footprint area) frames; dwell is k times the per-frame time; a present person's verifier score comes from the
   paired pool; an empty cell's verifier score is the maximum of k negative draws. k follows from the two altitude
   bands and the sensor fields of view.
5. **Candidate confirmation is a verifier task.** Candidate cells (scout score at or above τ_S) enter the auction
   with priority over clearance looks; a confirmed person ends the search of that cell. Candidate counts come from the
   per-bin negative pool, so verifier budget left for clearance falls as the false-alarm rate rises.
6. **In-flight drift check on empty cells.** The scout pass's empty-cell scores are compared per bin with the
   calibration negative pool (two-sample test at a fixed level); on failure the bin is refused for that mission.
   Claim C6 is split: bin-mix shift handled by weighted calibration, within-bin shift caught by the drift check.
7. **Claim margins.** Per-bin validity (C1) is judged at α plus twice the bootstrap standard error of that bin, with
   at least 1,000 test missions per main bin; the overall margin stays α + 0.01 over 5,000 missions.
8. **C2 comparator.** Scouts only, with the verifier budget spent on a second scout pass at the verifier altitude
   band over the lowest-score cells, certified the same way but without the paired model and the auction.
9. **Altitude bands follow the data.** The scout band is the highest altitude band with enough calibration
   positives and the verifier band the lowest; notebook 02 fixes them from the pools present (MOBDrone until
   SeaDronesSee arrives). Thermal images get no luminance band; their light bin is the time-of-day tag.
10. **Minimum pair count.** Paired looks are conditioned on altitude band, light band and scout-score band; a
    conditioning cell with fewer than `N_MIN_PAIRS_PER_CELL` pairs yields no second-look gain, and the share of such
    cells is reported.
11. **MOBDrone grouped by video.** Clips cut from one video share a name stem and form one split group; MOBDrone's
    people are two individuals, so it supports the altitude curve and not person diversity, which WiSARD supplies.
12. **WiSARD sample fallback.** If the 40.5 GB file fails to download, the 1 GB multi-modal sample is fetched so
    that pairing and the thermal verifier can be built; the full set is retried each session.

## Amendment 3 (notebook 01, first session, 23 December 2026): AFO deferred

The Hugging Face copy of AFO is about 14,000 small files. Anonymous downloads are rate limited and the first session
spent 25 minutes in retries before the acquisition cell was interrupted. AFO, a shift set only, is now fetched only
when a Hugging Face token is present as the Colab secret `HF_TOKEN`; otherwise its status is recorded as deferred and
every other stage proceeds. In the running session the acquisition cell was replaced by an equivalent one-line cell
that skips AFO; the committed notebook 01 carries the token-aware version of `fetch_afo`.

## Amendment 4 (notebook 01, first session, 23 December 2026): archives on Drive, images on the local disk

Google Drive's mounted file system writes small files at a few per second, so unpacking WiSARD (about 66,000 image
and label files) or writing MOBDrone frames onto Drive would take hours per dataset. From this amendment the raw
datasets have two homes. Archives persist on Drive under `SWEEPBOUND_Research/datasets/` (`config.ARCHIVES`): the
MOBDrone videos and annotation file, `WiSARDv1.zip`, the SeaDronesSee archives the author drops in, and one cached
zip of the extracted MOBDrone frames. Images are unpacked onto the local disk under `/content/scratch/datasets/`
(`config.DATASETS`) at the start of every session that needs them; `data_download.fetch_all` does this and is
idempotent. The index already stores paths relative to `config.DATASETS`, so nothing else changes. Notebooks 02 to 07
work from the index and the score caches alone and need no images. In fixture mode both roots are the same folder.

The full WiSARD archive (43.5 GB) is a server-side Drive copy of the authors' file made with the author's account,
because the public link refuses anonymous downloads once its daily quota is used (both the full file and the sample
were refused in this session). The index is therefore built from the full dataset; the sample fallback of amendment
2.12 stays in the code for a session where the copy is absent.

## Amendment 5 (notebook 01, first session, 23 December 2026): WiSARD as released, and SeaDronesSee from the public share

WiSARD v1 is not laid out as plan v1 assumed (no per-flight metadata file, no visual and thermal sub-folders). It
is one folder per sequence, named `<yymmdd>_<site>_<drone>_<IR|VIS>_<n>`, holding JPEG frames, a YOLO label file
per labelled frame (class 0 = human) and a `count.txt`; about one frame in five has no label file and is not
indexed. Three consequences for the pipeline.

1. Modality comes from the folder name (IR = thermal, VIS = visual); time of day is not recorded, so the luminance
   band alone carries lighting, as amendment 2.6 already allowed.
2. The split unit for WiSARD is the flight day (date, site and drone), not the sequence, so a visual sequence and
   its thermal partner always fall on the same side of a split and two sequences of one flight never straddle
   calibration and test.
3. Paired looks are defined by the release itself: the Enterprise Dual writes the visual video as DJI_n and the
   thermal video as DJI_n+1 (at one site the same n) with the same frame count, so visual sequence n is paired with
   thermal sequence n+1 (else n) when their frame counts differ by at most three; the authors' multi-modal sample
   is exactly one such pair (MtErie VIS_0003 and IR_0004), which confirms the rule. The two cameras share a mount
   but not a field of view, so boxes are not matched across modalities: one pair per instant, each side contributing
   the best score on a labelled person in its frame, and only instants labelled on both sides enter the paired pool.

SeaDronesSee Object Detection v2 is fetched from the authors' public Nextcloud share (the compressed JPEG release,
CC0, the source the maite-datasets loader uses): the train and val annotation files and the images in 400-image
archives. The benchmark site itself was unreachable on this date and is needed only for the unlabelled test split,
which the paper does not use. The per-frame metadata in the annotation files (height above take-off, gimbal
pitch, date and time, source video and frame) is read as the plan's altitude and flight fields.

## Amendment 7 (before notebook 03, 23 December 2026): the simulator's truth for a second look comes from the mission's own split

1. **Problem found on the real pools.** The paired miss statistic m_{b,b'}(s, v) and the gain table are fitted on the
   development pairs. Until now the simulator also drew the verifier score of a present person from those same
   development pairs, for calibration and test missions alike, so the certificate would have been checked against the
   data that fitted it.
2. **Rule.** A mission's verifier score for a present person with scout score s is now drawn from the paired looks of
   the mission's own split (development, calibration or test, which never share a flight day): the 25 pairs of that
   split and bin pair whose scout score is nearest to s. When a split holds fewer than 25 pairs for a bin pair the
   draw falls back to that split's positive pool of the verifier bin, as before. The policy's statistic and gains
   are unchanged and still come from the development model. Test missions therefore test the model on flight days it
   never saw, which is what the certificate claims.
3. **What the real pools look like (notebook 02, reports/02_pools_summary.json).** The sea data (MOBDrone) gives the
   recorded altitude bands 5 to 30 m and 30 to 60 m but no cross-altitude pairs of the same person, so the scenario
   `scout_alt_1` is scout-only. The land data (WiSARD) gives the visual-thermal pairs (4,640 paired looks) and the
   scenario `scout_alt_None` with its thermal verifier; its bright light band has too few positives in the calibration
   split (78) and is excluded from that scenario by the preset minimum of 200, so the paired scenario has one light
   bin and the bin-mix shift of claim C6 is run on `scout_alt_1`. Nothing about the test split was looked at.
4. **Tests.** The unit tests that build synthetic pools now size their synthetic calibration sets from the production
   minimums (`N_MIN_CALIBRATION_MISSIONS_PER_BIN`, `N_MIN_PAIRS_PER_CELL`) instead of the fixture values, after one
   of them failed on the production configuration at the start of notebook 03. No science changed with that fix.

## Amendment 6 (before notebook 04, 23 December 2026): definitions fixed in code for the agents, baselines and claims

1. **Second-look gain (plan v1, Eq. 8).** A look at an open cell is a gain when it resolves the cell: a present
   person is found (verifier score at or above the verifier's candidate threshold) or the joint statistic falls to or
   below the development level lambda_0; an empty cell is resolved when the maximum of its k negative draws leaves the
   joint statistic at or below lambda_0. The gain is the presence weight times the present-case probability plus one
   minus the weight times the empty-case probability; the presence weight is the prior updated by the scout score
   band's likelihood ratio from the development pools. Both probabilities are tabulated once per (scout bin, scout
   score band) from the paired pool; a thin conditioning cell (amendment 2.10) gives no gain.
2. **Auction and exact reference.** The sequential single-item auction awards the best gain per marginal cost, where
   the cost is the travel from the end of the bidder's route plus the dwell; candidates are confirmed first at cost
   alone. The exact reference solves the team-orienteering programme with the same route costs (a mixed-integer
   programme), not an assignment with fixed costs, so the auction is compared with the true optimum of plan v1 Eq. (9).
3. **Agent loss.** The first verifier is lost after half of its awarded looks; its remaining cells return to the pool
   and are re-auctioned among the verifiers still flying.
4. **C2 comparator (amendment 2.8).** The same fleet and budgets, the lowest scout scores re-looked first, the second
   look's own marginal statistic, no paired model and no gain-based auction (policy `second_pass`). B5 keeps one
   verifier-altitude UAV with the same rule.
5. **Fixed-rule baselines.** B0 clears every non-candidate cell whose scout score is below a fixed confidence. B1 ranks
   cells by the residual probability of containment, prior times one minus the assumed probability of detection
   (constant 0.8, or a table by altitude band), and clears them in that order until the summed residual reaches
   alpha times the expected number of people. B3 re-looks every cell whose scout score reaches a fixed level and
   clears at a fixed verifier confidence. B4 clears when a logistic fit of the miss curve is at or below the nominal
   alpha, without conformal adjustment. B2 flies the whole grid at the verifier's altitude in lawnmower order until the
   same total flight time is spent and is certified on its own looks.
6. **Scenarios.** One scenario per usable scout altitude band family: the highest recorded band with enough positives
   and the unrecorded band of the land data; the verifier is the thermal detector where visual-thermal pairs exist,
   else the visual scout at the lowest recorded band where high-low pairs exist, else none.
7. **Claim C6 (amendment 2.6).** A bin-mix shift reverses the light-band proportions of the test missions; the per-bin
   certificate is the main result, the single global lambda of plan v1 Eq. (6) the ablation that breaks, and the
   weighted global lambda with the observable bin frequencies the repair. Within-bin drift feeds a bin from its
   neighbouring band's pool while telemetry still names the bin; the empty-cell drift check (a two-sample
   Kolmogorov-Smirnov test at level 0.01 against the calibration negative pool) refuses the bin.
8. **Claim D1.** The front end answers two multiple-choice questions (accepted miss rate; priority region) with a
   local open model; split-conformal prediction sets over the option letters at level 0.9 trigger a question when a
   set is not exactly one stated option. The certificate is computed from the parsed alpha alone, so D1 holds when
   every committed parse gives the same certificate as the true parameters and ambiguous instructions trigger a
   question at least 90 in 100 times.

## Amendment 8 (before notebook 04's first result, 23 December 2026): the verifier flight budget follows the scout pass

1. **Problem.** Plan v1 gave every verifier a fixed 900 s of flight per mission. On the 40 x 40 grid of 60 m cells
   (2.4 km by 2.4 km) a verifier at 6 m/s with an 8 s dwell buys about 17 looks with that budget, most of them spent
   confirming candidates, so no second-look question exists at that scale: every re-look policy makes the same
   handful of looks and claim C2 (ten points of certified area) could not be reached by any policy. The first
   production run of notebook 04 died before any policy result was produced; the budget was examined on synthetic
   pools only, and nothing from the calibration or test split was looked at.
2. **Rule.** Each verifier flies for as long as the scout pass of the mission's grid (`VERIFIER_BUDGET_RATIO` = 1):
   the verifiers fly alongside the scouts for the whole sweep, 4,800 s on the default grid. The budget scales with
   the grid and the cell size, so the equal-flight-time comparisons (B2, the C2 comparator, the cell-size ablation)
   keep their meaning. The small 10 x 10 allocation instances of gate G2 and claim C4 keep a fixed tight budget of
   315 s per verifier so that the exact allocator and the auction have a real choice to make.
3. **What is unchanged.** Dwell, speeds, the number of verifiers per detector, the gain rule, the auction, the
   candidate-first rule, every claim and every margin.

## Amendment 9 (before the second freeze, 24 December 2026): clear cells in the order of the evidence of absence

1. **What the development data showed.** On the land data the scout detector returns no detection at all for 12 in
   100 of the annotated people, but also for only 4.5 in 100 of the empty frames: a silent cell holds 2.7 times more
   people than an average cell, while a weak detection (a score below the candidate threshold) is the usual signature
   of an empty cell. The miss curve of amendment 2.3, m_b(s) = P(S <= s | present), orders cells by the scout's
   score and so puts the silent cells first in line to be cleared. With that ordering no level could clear any cell
   of the land scenario at alpha = 0.05 on the development missions (the silent cells alone hold more than alpha of
   the people), the second-look policies could only clear the cells they visited, and a naive single-UAV rule that
   revisits the silent cells looked better than the method. The first production run of notebook 04 showed this
   before any calibration or test result was computed; the test missions of the first freeze (commit 7868015) had
   been generated and partly run by notebook 05, but no test result was read, reported or committed, and those
   result files were deleted before this amendment.
2. **Scout statistic.** A cell's statistic is now the evidence ratio R_b(s) = f_b(s | present) / f_b(s | empty): the
   frequency of the scout's score among annotated people divided by its frequency among empty frames of the same bin,
   on a fixed partition of the score range (the exact zero is its own part; the rest is cut at quantiles of the empty
   frames' scores, 24 parts, each share smoothed by half a count). Cells are cleared when R_b(s) is at or below the
   bin's level. For a given budget of missed people this ordering clears the most area (the Neyman-Pearson
   ordering); conformal risk control sets the level per bin exactly as before, so the guarantee of claim C1 is
   unchanged. The miss curve stays in the code for diagnostics, for the logistic baseline B4 and as an ablation
   ("miss-curve ordering", notebook 06). The levels now live on a geometric grid from 0.005 to 20.
3. **Second-look statistic.** After a verifier look with score v the statistic is R_b(s) times the verifier's
   likelihood ratio conditioned on the scout's score band, P(V in part | present, band of s) / P(V in part | empty),
   estimated on the paired pool of looks at the same person (verifier parts: the exact zero and four score bands).
   A verifier that tends to miss the people the scout missed adds little evidence for those cells, which is what
   "correlated misses" means here, and the planner does not count on clearing them. The independence ablation uses
   the unconditional ratio P(V in part | present) / P(V in part | empty). The single-UAV baseline B5 uses the
   verifier's unconditional ratio alone.
4. **Paired pool per person.** Until now one pair per instant was built from the best score on each side of the
   frame, which hides individual misses in frames with several people (1 in 100 silent pairs against 8 in 100 silent
   people). The two cameras share a mount, so when both frames hold the same number of people the people keep their
   left-to-right order: the i-th box from the left on one side is now paired with the i-th on the other, one pair per
   person; instants with different counts on the two sides are skipped. Empty instants seen by both cameras show
   a correlation of 0.06 between the two false-alarm scores, so the empty-cell parts are treated as independent.
5. **Development level and gain.** The level lambda_0 that defines an open cell and a resolved cell is the scout-only
   CRC level at alpha = 0.05 on the development missions of each scenario (notebook 03 writes it), not a fixed
   constant on the old scale. The gain of a second look counts a found person as resolving the cells one person
   accounts for (N / expected people) and an empty cell as resolved when its evidence falls to or below lambda_0:
   gain = w * (N / k) * P(found | present) + (1 - w) * P(cleared | empty), with w the presence weight from the
   prior and R_b(s). A cell cleared while a person is present is a miss, not a resolution, and is no longer counted
   as a gain.
6. **Two verifiers of either kind.** The thermal fleet had one verifier, which leaves the auction with a single bidder
   and makes the agent-loss test of claim C4 the loss of the whole fleet; the fleet now has two verifiers of either
   kind, each with the budget of amendment 8.
7. **Claim C3 restated.** Under conformal risk control any monotone statistic is valid on exchangeable missions, so
   "the independence ablation exceeds alpha" could not fail by construction and was mis-specified. C3 now reads: in
   the paired scenario at alpha = 0.05, the paired statistic certifies at least 2 points more area than the
   independence ablation at equal flight time, and the independence statistic evaluated at the paired statistic's
   calibrated levels (that is, without its own re-calibration) misses more than alpha + 0.02. The other claims and
   margins are unchanged. The second freeze (preregistration v2) records all of this before any test result exists.

## Amendment 10 (before the third freeze, 24 December 2026): the detectors never see a calibration or test flight

1. **What was found.** The paired-pool check of amendment 9 showed the thermal verifier's scores for the same kind of
   person differing sharply between splits (people the scout had missed got a thermal score of 0.7 or more in none
   of the development pairs, in 28 in 100 of the test pairs). The cause is the training protocol of plan v1: the
   detectors were fine-tuned on 80 in 100 of the flights and videos, drawn without regard to the development,
   calibration and test split of notebook 02, so most calibration and test images were images the detectors had
   trained on. Scores on those images are optimistic, the miss model fitted on the development split (which held
   most of the detectors' held-out flights) was pessimistic by comparison, and a certificate checked on such a test
   split would not say what it claims about a new flight.
2. **Rule.** The split of flights and videos is drawn once, before any detector is trained (notebook 01 writes it to
   `reports/01_splits.json`; notebook 02 checks that its own draw is identical), and both detectors are fine-tuned
   on the development groups alone, with their own validation subset inside the development groups. The development
   split therefore carries the training flights and is in-sample for the detectors; the calibration and test
   splits are flights the detectors have never seen, and they stand in for a new mission. The split fractions move
   from 30/35/35 to 50/25/25 so that enough flights remain for training. A stored training run whose recipe differs
   from the current one is retrained and its score caches are dropped.
3. **What this changes for the certificate.** The evidence tables and gain tables (development split) may be
   optimistic about the detectors; conformal risk control on the calibration missions, which now come from unseen
   flights, sets the levels against that optimism, and the test missions come from other unseen flights. The
   validity claim C1 is then a claim about new flights, which is the claim the paper needs. The third freeze
   (preregistration v3) records this before any test result exists; the second freeze's test missions were never
   run.
4. **The silent scout score is its own band.** The same paired-pool check showed that people the scout did not
   detect at all (score exactly zero) and people it detected with a tiny score (below 0.05) have different
   verifier-score distributions, so the first scout band is now the exact zero alone and the tiny scores form the
   next band. The conditional verifier shares of amendment 9 are otherwise unchanged.

## Amendment 11 (before the fourth freeze, 24 December 2026): every split holds a flight with synchronised pairs

1. **What was found.** The pools of the third run showed the calibration split without a single synchronised
   visual-thermal pair: WiSARD holds only four flights with pairs, and the random draw of amendment 10 put three of
   them in development and one in test. Calibration missions would then draw the verifier's truth for a present
   person from the plain positive pool (amendment 7's fallback), uncorrelated with the scout, while test missions
   draw it from real pairs. The certificate would be calibrated on one kind of mission and tested on another, and
   the exchangeability it rests on would not hold. The run was stopped while the test missions were being
   generated; no test result existed, and the calibration result files were deleted.
2. **Rule.** Groups are assigned to splits per dataset and per *stratum* (the set of cameras a group holds, and
   whether it holds pairs). A stratum with at least six groups is drawn at random with the 50/25/25 fractions and at
   least one group per split, as before. A stratum with fewer groups is dealt by size, largest first, to
   development, calibration, test, development, and so on, so that every split holds a group of that kind and the
   development split, which fits the evidence and gain tables, holds the most frames. On WiSARD this gives the
   paired flights FHL and MtErie to development, Baker to calibration and Carnation to test; the visual-only and
   thermal-only flights are dealt the same way; MOBDrone's video families are drawn at random as before.
3. **Consequences.** The detectors are retrained on the new development split (the training recipe name changes,
   so the stored runs are retrained and the score caches rebuilt); the pools, tables, levels and gates are
   recomputed; the fourth freeze (preregistration v4) records this before any test result exists.

## Amendment 12 (drafted after the fourth run, 24 December 2026, not applied): the thin-band fallback

A fallback for scout score bands too thin for a conditional verifier estimate (a per-bin development level and a
conditional gain in place of the "thin" gain of zero) was drafted after the fourth run and not applied: no notebook
was re-run with it, and every reported number comes from the rule of amendment 9. It is recorded here only so that
the numbering of the working notes and of this log agree.

## Amendment 13 (after the fourth run, 25 December 2026): three questions answered on the frozen missions

1. **Scope.** The fourth run (preregistration v5) is complete and its results stand as reported. Three questions
   a reader would ask are answered in notebook 09 on the same frozen calibration and test missions, from the cached
   detector scores: no new split, no detector training, no new mission batch. Notebook 09 writes only
   `reports/09_*.json`, `figures/09_*.png` and result files whose names start with `09_` under `data/results/`.
   Nothing that notebooks 00 to 08 wrote is changed.

2. **Second looks by the same camera (land and sea).** The paired model was built for correlated second looks, but
   the run only had a thermal verifier on land, whose misses are weakly tied to the scout's. The strongest
   correlation a second look can have is the scout's own camera returning to the cell. Notebook 09 builds pairs of
   looks by the same camera from the labelled RGB frames of one sequence (WiSARD visual sequences; MOBDrone clips):
   frame i is paired with the labelled frame five positions later (gaps of one and twenty positions are reported as
   diagnostics, with the frame-index separation each gap gives), when both frames hold the same number of people and
   fall in the same bin, each person matched left to right as in amendment 9. Two things are new in the model and
   the simulator. (a) Each frame pair also gives an *empty pair*, the two frames' false-alarm scores, so that the
   second look at an empty cell is drawn from the same frame pair (near the scout's own score) rather than
   independently from the empty pool, and the verifier ratio's empty side is conditioned on the scout band where
   empty pairs exist. Scenarios without empty pairs (the thermal verifier) are unchanged: the regression check on
   the fixture repository reproduces the committed gain tables and results exactly. (b) A derived scenario per base
   scenario, `<base>_same_camera`, whose second look is the scout detector at the scout's own altitude and light
   (verifier bin = scout bin, one frame, two verifier agents); it reuses the base scenario's missions, since the
   scout pass is the same and only the second look differs.
   *What this tests.* Under conformal risk control every certified policy holds the target on exchangeable
   missions whatever its statistic (amendment 9, point 7), so the SweepBound and independence certificates are not
   expected to break; what the paired model buys under same-camera correlation is allocation (people found, area
   certified) and an honest per-cell evidence, measured by the independence statistic read at the paired
   statistic's levels. The rules that can break are the uncalibrated updates that treat the second look as
   independent: B1 with the second look as a second independent probability of detection, and B4 with the two
   miss estimates multiplied. Both are run on the SweepBound look pattern of the same missions, on the thermal
   scenario (a different sensor) and on the same-camera scenarios, and reported as found. A working note of 25
   December said the independence model "should break the target" on same-camera looks; that was wrong for a
   calibrated certificate and is corrected here before any number exists.

3. **A flight-level threshold for the drift check.** The in-flight drift check of amendment 2.6 tests a mission's
   empty-cell scores against the calibration pool at a fixed level of 0.01 and refused 85 in 100 unshifted sea
   missions and every land mission in notebook 06: the calibration and test pools come from different flights, and
   with a thousand empty cells the test finds that ordinary difference. The check is re-set so that its threshold
   is the distance ordinary flight-to-flight variation produces: the development flights of a bin are split at
   random into two halves (fifty splits), one half pooled standing for the calibration pool and the other for the
   mission, whose empty cells are n draws from it; the 95th percentile of the Kolmogorov-Smirnov distance over the
   splits, tabulated at n = 100 to 1,600 empty cells and interpolated in 1 / sqrt(n), is the threshold. Both checks
   (fixed level and flight-level threshold) are reported on the unshifted test missions and on the drifted missions
   of notebook 06, with the missed fraction and area after refusals; results as found.

4. **A monotone evidence ratio, as an ablation.** The per-part evidence ratio of amendment 9 is not monotone in the
   score where a part holds few people, and notebook 06 showed the miss-curve ordering certifying more area for the
   scout-only certificate on land (91.9 against 84.7 in 100). Notebook 09 fits the same ratio under the constraint
   that a higher detection confidence is never weaker evidence of a person (weighted pool-adjacent-violators over
   the detection parts) in two variants, the exact zero kept as its own part and the exact zero placed as the lowest
   part of the ordering (silence never stronger evidence of a person than a detection), and reruns, on the frozen
   missions, the scout-only certificate of both variants on both scenarios at every alpha, then SweepBound with the
   monotone scout ratio on the land scenario at alpha 0.05 (recalibrated on the frozen calibration missions, with
   its own development level and gain table), using the variant that certified more area in the scout-only
   comparison on that scenario at alpha 0.05; the choice is recorded in the report.
   This is an ablation of the fourth run, not a change of method: making the monotone ratio the method would mean
   re-running notebooks 03 to 08 with the mission and result caches cleared and rewriting every result, and that
   decision is taken after the numbers are seen, not before.

5. **Longer separations of the same-camera look (notebook 10, 25 December 2026).** WiSARD labels every video frame,
   so the gap of five labelled positions in point 2 is about a fifth of a second: the strongest correlation a second
   look can have, but not a returning aircraft. Notebook 10 repeats point 2 at gaps of 20 and 100 positions (about
   one and four seconds) with the same pair construction, the same derived scenarios and the same policies and
   rules, on the same frozen missions, so the paper can report how the correlation and the results change with the
   separation. Nothing else changes.

## Amendment 14 (25 December 2026): the drift check uses only what a live mission can see

**Change.** The within-bin drift check of amendment 2.6 and the flight-level threshold of amendment 13 compared the
calibration negative pool with the scout scores of the mission's *empty* cells, selected with the simulator's
knowledge of where the people are. A live mission does not have that knowledge. From notebook 11 on, both checks
use the scout scores of the bin's *unflagged* cells: every cell the scout did not report as a detection, with no
look at whether a person is there. The few unflagged cells that hold a person (at most the people in the mission,
among roughly fifteen hundred unflagged cells) move the Kolmogorov-Smirnov distance by at most their share of the
tested cells. The thresholds of amendment 13 are unchanged: they are set on development flights, where the labels
are known, as the model and the evidence tables are.

**Why.** The check is meant to run in flight; a test that needs ground truth is a diagnostic, not a safeguard.

**Scope.** `src/shift.py` only (`drift_cells`, used by `drift_refusals` and `drift_refusals_flight`). No model, no
mission, no level and no result of notebooks 01 to 10 changes. Notebook 11 re-evaluates the drift check on the
frozen test and drifted missions and writes `reports/11_drift_check.json`; the numbers are reported as found and
replace those of `reports/09_drift_check.json` in the paper.
