"""Every city and town is on the map once, with the company counts MassGIS/DPU publish."""
import json

import pandas as pd
import pytest

from src import config

P = config.PROCESSED_DIR
pytestmark = pytest.mark.skipif(not (P / "ma_gas_territory.csv").exists(), reason="territory files not present")


def test_351_towns_and_published_counts():
    t = pd.read_csv(P / "ma_gas_territory.csv", keep_default_na=False)
    shapes = {f["id"] for f in json.loads((P / "ma_towns.geojson").read_text(encoding="utf-8"))["features"]}
    assert len(t) == 351 and t["town"].is_unique and set(t["town"]) == shapes
    one = t[t["company2"] == ""]["company"].value_counts()
    assert one["National Grid – Boston Gas"] + one["National Grid – Colonial Gas"] == 111
    assert (one["Eversource Gas of MA"], one["Eversource – NSTAR Gas"], one["Berkshire Gas"], one["Liberty"]) == (58, 44, 21, 7)
    assert one[""] == 91 and (t["company2"] != "").sum() == 12
