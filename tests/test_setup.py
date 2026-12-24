"""Layout and configuration checks for notebook 00."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402


def test_layout():
    for d in ("src", "tools", "tests", "reports", "figures", "docs", "notebooks"):
        assert (config.REPO_DIR / d).is_dir(), d
    assert (config.REPO_DIR / "tools" / "commit_cell.py").is_file()
    for f in ("plan_v1.md", "amendments.md", "design_log.md"):
        assert (config.DOCS / f).is_file(), f


def test_docs_carry_no_tokens():
    pat = re.compile(r"(ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{20,})")
    for f in config.DOCS.glob("*.md"):
        assert not pat.search(f.read_text()), f.name


def test_seed_namespaces_are_distinct():
    names = [config.NS_FIXTURE, config.NS_DEV, config.NS_CALIBRATION, config.NS_TEST, config.NS_SHIFT,
             config.NS_ABLATION, config.NS_LLM]
    assert len(set(names)) == len(names)


def test_bins_are_ordered_and_cover_their_ranges():
    alts = config.ALT_BANDS_M
    assert all(lo < hi for lo, hi in alts)
    assert all(alts[i][1] == alts[i + 1][0] for i in range(len(alts) - 1))
    lums = config.LUM_BANDS
    assert lums[0][0] == 0 and lums[-1][1] == 256
    assert all(lums[i][1] == lums[i + 1][0] for i in range(len(lums) - 1))
    assert 0 <= config.SCOUT_ALT_BAND < len(alts) and 0 <= config.VERIFIER_ALT_BAND < len(alts)
    assert config.VERIFIER_ALT_BAND < config.SCOUT_ALT_BAND


def test_certificate_constants():
    assert all(0 < a < 1 for a in config.ALPHAS)
    grid = config.LAMBDA_GRID
    assert all(grid[i] < grid[i + 1] for i in range(len(grid) - 1))
    assert grid[0] > 0 and grid[-1] >= 10 and all(b > a for a, b in zip(grid, grid[1:]))
    assert sum(config.SPLIT_FRACTIONS.values()) == 1.0


def test_dataset_specs_have_roles():
    for name, spec in config.DATASET_SPECS.items():
        assert spec["role"] in ("main", "shift", "occlusion"), name
        assert isinstance(spec["paired"], bool), name
