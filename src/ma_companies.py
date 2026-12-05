"""Massachusetts gas companies: price and supply outlook by company.

Two forward-looking tables for the Massachusetts gas utilities, built from files the pipeline
already writes (so this runs in seconds and needs no download):

1. Price per therm by company, next 12 months (`ma_company_price_forecast.csv`).
   * GAF (gas supply cost). For months covered by a GAF the DPU has already approved, the filed
     value is used. Later months are forecast from the NYMEX futures strip with a per-company
     regression of each season's average residential-heating GAF on that season's average
     Henry Hub price, with separate peak (Nov-Apr) and off-peak (May-Oct) intercepts:
         GAF_season = a_peak * peak + a_offpeak * offpeak + b * HenryHub_season
     fitted on seasons since 2015. The 90% range comes from the regression's residuals.
   * LDAF (distribution adjustments) is held at the value in force today; it is reset by
     DPU filing, usually on November 1.
   Base distribution rates and customer charges are set in rate cases and are not included.

2. Supply and demand by company, next 12 months (`ma_company_supply_demand.csv`).
   * Demand: the Massachusetts utility-load forecast (normal, cold and warm weather) split by
     each company's share of state deliveries (company_forecasts.csv).
   * Supply needed: demand x the company's own ratio of total supply to customer deliveries over
     its latest three EIA-176 years (covers losses, company use and gas delivered to others,
     e.g. power plants on the system), split into gas bought for sales customers, gas
     delivered for choice (marketer) customers and LNG, in each company's recent proportions.

    python -m src.ma_companies
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

P = config.PROCESSED_DIR
FIT_FROM = 2015
CATEGORY = "Residential heating"
# DPU tariff names -> EIA-176 company names used everywhere else in the app
TARIFF_TO_EIA = {
    "National Grid – Boston Gas": "National Grid – Boston Gas",
    "National Grid – Colonial Gas": "National Grid – Boston Gas",
    "NSTAR Gas (Eversource)": "Eversource – NSTAR Gas",
    "Eversource Gas of MA (fmr. Bay State/Columbia)": "Eversource Gas of MA",
    "Berkshire Gas": "Berkshire Gas",
    "Liberty – Fall River/N. Attleboro": "Liberty – Fall River/N. Attleboro",
    "Liberty – Blackstone": "Liberty – Blackstone",
    "Unitil – Fitchburg Gas": "Unitil – Fitchburg Gas",
}
Z90 = 1.645


def _season(month: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Season label (peak seasons start in November, named by the starting year) and kind."""
    m, y = month.dt.month, month.dt.year
    peak = (m >= 11) | (m <= 4)
    start = np.where(peak & (m <= 4), y - 1, y)
    kind = np.where(peak, "peak", "offpeak")
    return pd.Series([f"{k}-{s}" for k, s in zip(kind, start)], index=month.index), pd.Series(kind, index=month.index)


def henry_hub_path(today: pd.Timestamp, months: pd.DatetimeIndex) -> pd.Series:
    """$/therm by month: realized Henry Hub where the month is over, NYMEX futures after."""
    hh = pd.read_csv(P / "henry_hub_monthly_therm.csv", parse_dates=["period"]).set_index("period")["henry_hub_therm"]
    strip = pd.read_csv(P / "nymex_strip_latest.csv")
    fut = pd.Series(strip["settle_therm"].to_numpy(), index=pd.to_datetime(strip["contract"] + "-01"))
    out = pd.Series(np.nan, index=months)
    out.update(hh)
    later = months >= today.to_period("M").to_timestamp()
    out[later] = fut.reindex(months[later]).to_numpy()
    return out.ffill().bfill()


def fit_gaf(tf: pd.DataFrame, hh: pd.Series) -> pd.DataFrame:
    """Per-company season regression of residential-heating GAF on Henry Hub."""
    rows = []
    t = tf[(tf["category"] == CATEGORY) & (tf["month"].dt.year >= FIT_FROM)].copy()
    t["company"] = t["company"].map(TARIFF_TO_EIA)
    t = t.dropna(subset=["company", "gaf_therm"])
    t = t.groupby(["company", "month"], as_index=False)["gaf_therm"].mean()
    t["hh"] = t["month"].map(hh)
    t["season"], t["kind"] = _season(t["month"])
    for co, g in t.groupby("company"):
        s = g.groupby(["season", "kind"], as_index=False).agg(gaf=("gaf_therm", "mean"), hh=("hh", "mean"),
                                                              n=("gaf_therm", "size"))
        s = s[s["n"] >= 4].dropna()
        if len(s) < 8:
            continue
        s = s.sort_values("season", key=lambda x: x.str.split("-").str[1] + x.str.startswith("peak").astype(str))
        X = np.column_stack([(s["kind"] == "peak"), (s["kind"] == "offpeak"), s["hh"]]).astype(float)
        y = s["gaf"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        # out of sample: refit without the last four seasons, then forecast them
        bh, *_ = np.linalg.lstsq(X[:-4], y[:-4], rcond=None)
        ho = np.abs(y[-4:] - X[-4:] @ bh)
        rows.append({"company": co, "a_peak": beta[0], "a_offpeak": beta[1], "b_hh": beta[2],
                     "resid_sd": float(np.std(resid, ddof=3)), "seasons": len(s),
                     "r2": float(1 - resid.var() / y.var()),
                     "holdout_mae": float(ho.mean()), "holdout_seasons": ", ".join(s["season"].iloc[-4:])})
    return pd.DataFrame(rows)


def price_forecast(today: pd.Timestamp | None = None, horizon: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    today = (today or pd.Timestamp.today()).normalize()
    tf = pd.read_csv(P / "ma_gaf_ldaf_monthly.csv", parse_dates=["month"])
    first = today.to_period("M").to_timestamp()
    months = pd.date_range(first, periods=horizon, freq="MS")
    hh = henry_hub_path(today, pd.date_range(f"{FIT_FROM}-01-01", months[-1], freq="MS"))
    fits = fit_gaf(tf, hh)

    r = tf[tf["category"] == CATEGORY].copy()
    r["company"] = r["company"].map(TARIFF_TO_EIA)
    r = r.dropna(subset=["company"]).groupby(["company", "month"], as_index=False)[["gaf_therm", "ldaf_therm"]].mean()
    filed_through = r["month"].max()
    rows = []
    fut = pd.DataFrame({"month": months})
    fut["season"], fut["kind"] = _season(fut["month"])
    fut["hh"] = fut["month"].map(hh)
    season_hh = fut.groupby("season")["hh"].mean()
    for _, f in fits.iterrows():
        co = f["company"]
        rc = r[r["company"] == co].set_index("month")
        ldaf_now = float(rc["ldaf_therm"].dropna().iloc[-1]) if rc["ldaf_therm"].notna().any() else 0.0
        # the filed GAF stays in force to the end of its season unless the DPU revises it
        last = rc.index.max()
        last_season = _season(pd.Series([last]))[0].iloc[0]
        for _, mrow in fut.iterrows():
            mth, season, kind = mrow["month"], mrow["season"], mrow["kind"]
            a = f["a_peak"] if kind == "peak" else f["a_offpeak"]
            model = a + f["b_hh"] * season_hh[season]
            if mth in rc.index and pd.notna(rc.at[mth, "gaf_therm"]):
                gaf, lo, hi, src = rc.at[mth, "gaf_therm"], np.nan, np.nan, "filed"
            elif season == last_season:
                gaf, lo, hi, src = rc.at[last, "gaf_therm"], np.nan, np.nan, "filed (in force for the season)"
            else:
                gaf, src = model, "forecast"
                lo, hi = model - Z90 * f["resid_sd"], model + Z90 * f["resid_sd"]
            rows.append({"company": co, "month": mth, "season": season, "henry_hub_therm": mrow["hh"],
                         "gaf_therm": gaf, "gaf_lo90": lo, "gaf_hi90": hi, "ldaf_therm": ldaf_now,
                         "total_therm": gaf + ldaf_now, "source": src})
    out = pd.DataFrame(rows)
    out.attrs["filed_through"] = str(filed_through.date())
    return out, fits


def supply_demand() -> pd.DataFrame:
    cf = pd.read_csv(P / "company_forecasts.csv", parse_dates=["month"])
    cf = cf[cf["state"] == "MA"]
    ca = pd.read_csv(P / "company_annual.csv")
    ca = ca[ca["state"] == "MA"]
    last = ca["year"].max()
    rec = ca[ca["year"] > last - 3].groupby("company")[
        ["ldc_volume_mcf", "total_supply", "citygate_sales_volume", "citygate_transport_volume",
         "lng_withdrawals"]].sum(min_count=1)
    ratio = (rec["total_supply"] / rec["ldc_volume_mcf"]).clip(0.95, 1.6).fillna(1.1)
    src = rec[["citygate_sales_volume", "citygate_transport_volume", "lng_withdrawals"]].fillna(0)
    mix = src.div(src.sum(axis=1), axis=0).fillna({"citygate_sales_volume": 1.0}).fillna(0)
    out = cf.copy()
    out["supply_ratio"] = out["company"].map(ratio).fillna(1.1)
    for scen in ("normal", "cold", "warm"):
        out[f"supply_{scen}"] = out[scen] * out["supply_ratio"]
    for col, nm in (("citygate_sales_volume", "sales"), ("citygate_transport_volume", "choice"),
                    ("lng_withdrawals", "lng")):
        out[f"supply_normal_{nm}"] = out["supply_normal"] * out["company"].map(mix[col]).fillna(
            1.0 if nm == "sales" else 0.0)
    out.attrs["eia_years"] = f"{last - 2}-{last}"
    return out


def run(today: pd.Timestamp | None = None) -> None:
    pf, fits = price_forecast(today)
    pf.to_csv(P / "ma_company_price_forecast.csv", index=False)
    fits.to_csv(P / "ma_company_gaf_fit.csv", index=False)
    sd = supply_demand()
    sd.to_csv(P / "ma_company_supply_demand.csv", index=False)
    print(f"  MA company outlook: {pf['company'].nunique()} price forecasts (GAF filed through "
          f"{pf.attrs['filed_through']}), {sd['company'].nunique()} supply/demand forecasts")


if __name__ == "__main__":
    run()
