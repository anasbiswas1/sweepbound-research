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
