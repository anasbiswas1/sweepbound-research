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
