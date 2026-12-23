# sweepbound-research

SweepBound (working name): certified second looks for multi-agent UAV search and rescue. Scout drones fly high and
run an ordinary edge detector; every map cell gets a score instead of a "searched" tick. A calibration step on
held-out flight data turns scores into a per-cell chance that a person was missed, conditioned on altitude, light
and ground sampling distance. Verifier drones (low altitude or thermal) bid for second looks at doubtful cells
under battery and time limits. The mission ends with a three-colour map (certified clear, cleared after a second
look, not cleared) and a certificate: among people present in the certified-clear area, the expected fraction
missed is at most alpha, with alpha set by the operator. The certificate is built with conformal risk control at
mission level, so the agents' own choice of where to look does not break it, and it is refused for conditions
with no calibration data.

## Layout
- `notebooks/` numbered, independently runnable; each ends with the standard commit cell
- `src/` shared modules; `config.py` holds every path, constant and seed namespace
- `reports/` result files written by the notebook that produced them
- `figures/` paper figures
- `docs/` the research plan (`plan_v1.md`), its amendments (`amendments.md`) and the design log
- `tests/` CPU tests (`python -m pytest -q tests`)

Experiments resample real detector outputs from public aerial search and rescue datasets (SeaDronesSee, WiSARD,
MOBDrone, AFO, HERIDAL, NOMAD) inside a mission simulator. No new flights are flown. Raw datasets stay outside the
repository; only score caches and results are stored.

## License
MIT
