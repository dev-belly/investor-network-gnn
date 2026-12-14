"""Protect raw inputs and keep future labels out of model features."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import LoadedData, load_or_generate
from src.utils.common import load_config


@pytest.fixture
def smoke_config():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")


@pytest.mark.parametrize("existing", [1, 5])
def test_partial_inputs_are_preserved(tmp_path, smoke_config, existing):
    names = ["prices", "returns", "fundamentals", "fund_holdings", "stock_industry"]
    for name in names[:existing]:
        pd.DataFrame({"source": [name]}).to_parquet(tmp_path / f"{name}.parquet")

    def snapshot():
        return {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    before = snapshot()
    with pytest.raises(FileNotFoundError, match=r"market_regime\.parquet"):
        load_or_generate(tmp_path, smoke_config)
    assert snapshot() == before


def test_generate_reuse_and_explicit_regeneration(tmp_path, smoke_config):
    raw = tmp_path / "raw"
    initial = load_or_generate(raw, smoke_config)
    smoke_config["data"]["seed"] += 1
    cached = load_or_generate(raw, smoke_config)
    pd.testing.assert_frame_equal(cached.bundle.prices, initial.bundle.prices)
    regenerated = load_or_generate(raw, smoke_config, force=True)
    assert not regenerated.bundle.prices.equals(initial.bundle.prices)


@pytest.mark.parametrize("bounded", [False, True])
def test_feature_matrix_separates_targets_and_preserves_filtered_row_alignment(bounded):
    dates = pd.bdate_range("2024-01-02", periods=3)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "stock_id"])
    panel = pd.DataFrame(
        {
            "momentum_20d": range(6),
            "roe": range(10, 16),
            "y_dir": [0, 1] * 3,
            "y_risk": [0, 1, 2] * 2,
            "fwd_ret": [0.1, -0.1] * 3,
        },
        index=index,
    )
    feature_names = ["roe", "momentum_20d"]
    label_names = ["y_dir", "y_risk", "fwd_ret"]
    data = LoadedData(None, panel[feature_names], panel[label_names], panel, feature_names)
    bounds = {"start": dates[1], "end": dates[1]} if bounded else None

    X, y = data.feature_matrix(bounds)

    expected = panel.loc[[dates[1]]] if bounded else panel
    pd.testing.assert_frame_equal(X, expected[feature_names])
    pd.testing.assert_frame_equal(y, expected[label_names])
    assert X.columns.intersection(y.columns).empty
