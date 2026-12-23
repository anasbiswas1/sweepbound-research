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
