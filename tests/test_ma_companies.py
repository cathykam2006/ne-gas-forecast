"""MA company outlook: filed GAFs are used where they exist, forecasts carry a sensible range."""
import pandas as pd
import pytest

from src import config, ma_companies

needed = ["ma_gaf_ldaf_monthly.csv", "henry_hub_monthly_therm.csv", "nymex_strip_latest.csv",
          "company_forecasts.csv", "company_annual.csv"]
pytestmark = pytest.mark.skipif(not all((config.PROCESSED_DIR / f).exists() for f in needed),
                                reason="processed data not present")


def test_price_forecast_uses_filed_gaf_then_model():
    pf, fits = ma_companies.price_forecast()
    tf = pd.read_csv(config.PROCESSED_DIR / "ma_gaf_ldaf_monthly.csv", parse_dates=["month"])
    assert len(fits) >= 5 and (fits["b_hh"] > 0).all()
    filed = pf[pf["source"] == "filed"]
    assert filed["month"].max() <= tf["month"].max()
    fc = pf[pf["source"] == "forecast"]
    assert ((fc["gaf_lo90"] < fc["gaf_therm"]) & (fc["gaf_therm"] < fc["gaf_hi90"])).all()
    assert (pf["total_therm"] - pf["gaf_therm"] - pf["ldaf_therm"]).abs().max() < 1e-9


def test_supply_covers_demand_split():
    sd = ma_companies.supply_demand()
    parts = sd[["supply_normal_sales", "supply_normal_choice", "supply_normal_lng"]].sum(axis=1)
    assert (parts - sd["supply_normal"]).abs().max() < 1e-6
    assert (sd["cold"] >= sd["normal"] - 1e-9).all()
