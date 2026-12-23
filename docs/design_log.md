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
