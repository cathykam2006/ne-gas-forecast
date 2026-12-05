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

3. Demand headline metrics by company (`ma_company_metrics.csv`), the company version of the
   Massachusetts demand tab's cards:
   * next-winter demand (normal weather) from the share-split forecast;
   * weather sensitivity: each company's annual EIA-176 deliveries regressed on Massachusetts
     annual HDD (with a trend), rescaled so the companies add up to the state's MMcf/HDD;
   * cold-winter upside: the state's cold-minus-normal swing each month is shared among companies
     by weather sensitivity rather than volume (a heating-heavy utility swings more than one
     with more process load); the companies still add up to the state's cold winter;
   * backtest of the method the app uses (state forecast x company share): for each year since
     2016, the state model's December-origin rolling backtest forecast for the next 12 months
     (normal weather, from demand_backtest.csv) is multiplied by the company's share of state
     deliveries over the three years before, and compared with the company's actual EIA-176
     deliveries that year. The seasonal-naive state forecast, split the same way, is the
     benchmark, as on the state card.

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
    "National Grid – Colonial Gas": "National Grid – Colonial Gas",   # own GAF/LDAF; EIA-176 reports it in Boston Gas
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
    f = fut.reindex(months[later])
    out[later] = f.fillna(out[later]).to_numpy()     # no contract left for the current month: keep its actual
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
        s["order"] = s["season"].str.split("-").str[1].astype(int) * 2 + (s["kind"] == "peak")
        s = s.sort_values("order").reset_index(drop=True)          # off-peak (May) before peak (Nov)
        X = np.column_stack([(s["kind"] == "peak"), (s["kind"] == "offpeak"), s["hh"]]).astype(float)
        y = s["gaf"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        # out of sample: refit without the last four seasons, then forecast them
        bh, *_ = np.linalg.lstsq(X[:-4], y[:-4], rcond=None)
        ho = np.abs(y[-4:] - X[-4:] @ bh)
        # benchmarks on the same four seasons: (1) the same season a year earlier;
        # (2) that season's Henry Hub + the company's average GAF-minus-Henry Hub spread for the season type
        test = s.iloc[-4:]
        last = [s.loc[(s["kind"] == k) & (s["order"] == o - 2), "gaf"] for k, o in zip(test["kind"], test["order"])]
        naive_ly = np.array([v.iloc[0] if len(v) else np.nan for v in last])
        spread = (s.iloc[:-4]["gaf"] - s.iloc[:-4]["hh"]).groupby(s.iloc[:-4]["kind"]).mean()
        naive_sp = test["hh"].to_numpy() + test["kind"].map(spread).to_numpy()
        rows.append({"company": co, "a_peak": beta[0], "a_offpeak": beta[1], "b_hh": beta[2],
                     "resid_sd": float(np.std(resid, ddof=3)), "seasons": len(s),
                     "r2": float(1 - resid.var() / y.var()),
                     "holdout_mae": float(ho.mean()), "holdout_seasons": ", ".join(s["season"].iloc[-4:]),
                     "holdout_mae_last_year": float(np.nanmean(np.abs(naive_ly - y[-4:]))),
                     "holdout_mae_hh_spread": float(np.mean(np.abs(naive_sp - y[-4:]))),
                     "holdout_avg_gaf": float(y[-4:].mean())})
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
    # cold/warm: the state's weather swing each month shared by weather sensitivity, not by volume,
    # so heating-heavy utilities swing more; the companies still add up to the state forecast
    wts = weather_weights().reindex(out["company"].unique()).fillna(0)
    wts = wts / wts.sum()
    st_ = out.groupby("month")[["normal", "cold", "warm"]].sum()
    for scen in ("cold", "warm"):
        swing = out["month"].map(st_[scen] - st_["normal"])
        out[scen] = out["normal"] + swing * out["company"].map(wts)
    out["supply_ratio"] = out["company"].map(ratio).fillna(1.1)
    for scen in ("normal", "cold", "warm"):
        out[f"supply_{scen}"] = out[scen] * out["supply_ratio"]
    for col, nm in (("citygate_sales_volume", "sales"), ("citygate_transport_volume", "choice"),
                    ("lng_withdrawals", "lng")):
        out[f"supply_normal_{nm}"] = out["supply_normal"] * out["company"].map(mix[col]).fillna(
            1.0 if nm == "sales" else 0.0)
    out.attrs["eia_years"] = f"{last - 2}-{last}"
    return out


def weather_weights() -> pd.Series:
    """Each MA company's share of the state's weather sensitivity: annual EIA-176 deliveries
    regressed on Massachusetts annual HDD with a trend (MMcf per HDD), normalized to sum to 1."""
    d = pd.read_csv(P / "demand_frame.csv", index_col=0, parse_dates=True)
    full = d.groupby(d.index.year).size()
    hdd = d["hdd"].groupby(d.index.year).sum()[full == 12]
    ca = pd.read_csv(P / "company_annual.csv")
    ca = ca[(ca["state"] == "MA") & (ca["year"] >= 2011)]
    b = {}
    for co, g in ca.groupby("company"):
        y = (g.set_index("year")["ldc_volume_mcf"] / 1e3).dropna()
        y = y[y.index.isin(hdd.index)]
        if len(y) < 8:
            continue
        X = np.column_stack([np.ones(len(y)), hdd.reindex(y.index), y.index - 2020])
        b[co] = max(float(np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0][1]), 0.0)
    b = pd.Series(b)
    return b / b.sum()


def company_metrics(first_test: int = 2016) -> pd.DataFrame:
    import json
    meta = json.loads((P / "meta.json").read_text())
    d = pd.read_csv(P / "demand_frame.csv", index_col=0, parse_dates=True)
    hdd = d["hdd"].groupby(d.index.year).sum()
    full = d.groupby(d.index.year).size()
    hdd = hdd[full == 12]
    ca = pd.read_csv(P / "company_annual.csv")
    ca = ca[(ca["state"] == "MA") & (ca["year"] >= 2011)]
    cf = supply_demand()
    win = cf[cf["month"].dt.month.isin([11, 12, 1, 2, 3])].groupby("company")[["normal", "cold"]].sum()
    fc = pd.read_csv(P / "demand_forecast.csv", parse_dates=["month"])
    w = fc[fc["month"].dt.month.isin([11, 12, 1, 2, 3])]
    state_up = w["cold"].sum() / w["normal"].sum() - 1
    # state model's 12-month forecasts made each December, summed to calendar years (MMcf)
    best = meta["best_demand_model"]
    bt = pd.read_csv(P / "demand_backtest.csv", parse_dates=["origin", "date"])
    bt = bt[(bt["origin"].dt.month == 12) & (bt["date"].dt.year == bt["origin"].dt.year + 1)]
    state_fc = bt.pivot_table(index=bt["date"].dt.year, columns="model", values="yhat", aggfunc="sum")
    state_fc = state_fc[bt.groupby([bt["date"].dt.year, "model"]).size().unstack().min(axis=1) == 12]
    state_y = d["y"].groupby(d.index.year).sum()[full == 12]
    rows = []
    for co, g in ca.groupby("company"):
        if co not in win.index:
            continue
        y = (g.set_index("year")["ldc_volume_mcf"] / 1e3).dropna()          # MMcf per year
        y = y[y.index.isin(hdd.index)]
        if len(y) < 8:
            continue
        X = np.column_stack([np.ones(len(y)), hdd.reindex(y.index), y.index - 2020])
        beta, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
        err, naive = [], []
        for yr in y.index[y.index >= first_test]:
            prior = [yy for yy in (yr - 3, yr - 2, yr - 1) if yy in y.index and yy in state_y.index]
            if not prior or yr not in state_fc.index:
                continue
            share = float(np.mean([y[yy] / state_y[yy] for yy in prior]))
            err.append(abs(share * state_fc.at[yr, best] - y[yr]) / y[yr])
            naive.append(abs(share * state_fc.at[yr, "Seasonal naive"] - y[yr]) / y[yr])
        rows.append({"company": co, "b_raw": max(beta[1], 0.0), "winter_normal_mmcf": win.at[co, "normal"],
                     "winter_cold_mmcf": win.at[co, "cold"], "backtest_model": best,
                     "backtest_mape_pct": 100 * float(np.mean(err)) if err else np.nan,
                     "naive_mape_pct": 100 * float(np.mean(naive)) if naive else np.nan,
                     "backtest_years": f"{y.index[y.index >= first_test].min()}-{y.index.max()}"})
    m = pd.DataFrame(rows)
    m["mmcf_per_hdd"] = m["b_raw"] * meta["mmcf_per_hdd"] / m["b_raw"].sum()
    m["cold_upside_pct"] = 100 * (m["winter_cold_mmcf"] / m["winter_normal_mmcf"] - 1)
    m.attrs["state_upside_pct"] = 100 * state_up
    m["vs_naive_pts"] = m["backtest_mape_pct"] - m["naive_mape_pct"]
    return m.drop(columns="b_raw")


def heat_contents(years: int = 3) -> pd.Series:
    """Btu per cubic foot by company (and 'MA', volume-weighted), from the companies' own EIA-176
    reports over the latest `years` years. Converts volumes to dekatherms: 1 MMcf x Btu/cf = Dth."""
    ca = pd.read_csv(P / "company_annual.csv")
    ca = ca[(ca["state"] == "MA") & ca["heat_content_btu_cf"].between(950, 1150)]
    ca = ca[ca["year"] > ca["year"].max() - years]
    w = ca.groupby("company").apply(lambda d: np.average(d["heat_content_btu_cf"], weights=d["ldc_volume_mcf"].fillna(0) + 1),
                                    include_groups=False)
    ma = float(np.average(ca["heat_content_btu_cf"], weights=ca["ldc_volume_mcf"].fillna(0) + 1))
    return pd.concat([w, pd.Series({"MA": ma})]).rename("btu_per_cf")


def run(today: pd.Timestamp | None = None) -> None:
    pf, fits = price_forecast(today)
    pf.to_csv(P / "ma_company_price_forecast.csv", index=False)
    fits.to_csv(P / "ma_company_gaf_fit.csv", index=False)
    sd = supply_demand()
    sd.to_csv(P / "ma_company_supply_demand.csv", index=False)
    company_metrics().to_csv(P / "ma_company_metrics.csv", index=False)
    heat_contents().rename_axis("company").reset_index().to_csv(P / "ma_heat_content.csv", index=False)
    print(f"  MA company outlook: {pf['company'].nunique()} price forecasts (GAF filed through "
          f"{pf.attrs['filed_through']}), {sd['company'].nunique()} supply/demand forecasts")


if __name__ == "__main__":
    run()
