import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "phase3" / "splits"


def test_split_manifest_has_six_reserved_states_and_no_overlap():
    summary = json.loads((SPLIT_DIR / "phase3_split_summary.json").read_text(encoding="utf-8"))
    development_states = set(summary["development_states"])
    final_states = set(summary["final_test_states"])
    assert len(final_states) == 6
    assert len(development_states) == 26
    assert development_states.isdisjoint(final_states)
    assert summary["development_rows"] == 120836
    assert summary["final_test_rows"] == 47568


def test_locked_data_states_match_manifest():
    summary = json.loads((SPLIT_DIR / "phase3_split_summary.json").read_text(encoding="utf-8"))
    final_test = pd.read_csv(SPLIT_DIR / "phase3_final_test_LOCKED.csv", usecols=["estado"])
    development = pd.read_csv(SPLIT_DIR / "phase3_development.csv", usecols=["estado"])
    assert set(final_test["estado"].unique()) == set(summary["final_test_states"])
    assert set(development["estado"].unique()) == set(summary["development_states"])
    assert set(final_test["estado"].unique()).isdisjoint(set(development["estado"].unique()))
