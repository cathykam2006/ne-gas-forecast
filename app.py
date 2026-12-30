"""Streamlit app: Massachusetts gas utilities (territories, demand, supply, prices) & Henry Hub.

Reads the files written by `python -m src.pipeline` into data/processed/.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, outlook
from src.nymex import MARKET
from src.plotting import (GRID, INK, INK_2, MODEL_COLORS, NEUTRAL, SCENARIO_COLORS,
                          SERIES, SURFACE)

st.set_page_config(page_title="Massachusetts Gas Companies", layout="wide", page_icon=":material/local_fire_department:")

# ------------------------------------------------------------------ look (styling only)
PINE, PINE2, FLAME, UI_MUTE, UI_LINE = "#0E2A21", "#1C4535", "#F2A541", "#5C615E", "#E4E3DF"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp td, .stApp th, .stApp summary,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-baseweb="select"] div {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1320px; padding-top: 3.2rem; }}
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"] {{ display: none; }}
.stApp h2, .stApp h3 {{ letter-spacing: -.015em; }}

/* header band */
.nehead {{ position: relative; overflow: hidden; border-radius: 20px; padding: 30px 34px 26px; color: #fff; margin-bottom: 4px;
          background: radial-gradient(500px 260px at 92% 0%, #F2A54133 0%, transparent 62%),
                      linear-gradient(135deg, {PINE} 0%, {PINE2} 100%); }}
.nehead::before {{ content: ""; position: absolute; right: -40px; bottom: -70px; width: 420px; height: 220px; opacity: .22; pointer-events: none;
   background: repeating-radial-gradient(ellipse at 100% 100%, transparent 0 18px, #ffffff 18px 19px); }}
.nehead .tag {{ position: relative; display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; letter-spacing: .08em;
               text-transform: uppercase; color: {FLAME}; background: #F2A54114; border: 1px solid #F2A54145; border-radius: 999px; padding: 5px 12px; }}
.stApp .nehead h1 {{ position: relative; color: #fff !important; font-size: clamp(26px, 3.6vw, 42px) !important; font-weight: 800 !important;
                    letter-spacing: -.02em; line-height: 1.08; margin: 14px 0 8px; padding: 0; }}
.stApp .nehead h1 [data-heading-text] {{ color: #fff !important; }}
.nehead [data-testid="stHeaderActionElements"] {{ display: none; }}
.stApp .nehead p.sub {{ position: relative; color: #CFDDD6; font-size: 16px !important; line-height: 1.55; max-width: 78ch; margin: 0; }}
.stApp .nehead p.by {{ position: relative; color: #9DB5AA; font-size: 14px !important; margin: 12px 0 0; }}
.nehead p.by b {{ color: #F2F7F4; }}
.nstats {{ position: relative; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 20px; }}
.nstat {{ background: #ffffff0D; border: 1px solid #ffffff1F; border-radius: 14px; padding: 13px 15px; }}
.nstat b {{ display: flex; align-items: center; flex-wrap: nowrap; white-space: nowrap; font-size: 24px; font-weight: 700; letter-spacing: -.01em; color: #fff; font-variant-numeric: tabular-nums; }}
.nstat span {{ display: block; font-size: 12.5px; line-height: 1.35; color: #B4C9BF; margin-top: 2px; }}
.nstat.live b::before {{ content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {FLAME};
                        flex: none; margin: 0 8px 0 0; box-shadow: 0 0 0 3px #F2A54133; }}
@media (max-width: 900px) {{ .nstats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{ .nehead {{ padding: 24px 18px 20px; }} .nstat b {{ font-size: 20px; }} }}

/* tab bar: large and pinned to the top while scrolling */
[data-testid="stTabs"] [role="tablist"] {{ position: sticky; top: 0; z-index: 20; background: #fcfcfbF2; backdrop-filter: blur(6px);
   border-bottom: 1px solid {UI_LINE}; gap: 2px; padding-top: 6px; margin-top: 8px; }}
[data-testid="stTabs"] [role="tab"] {{ min-height: 50px; padding: 0 14px; }}
[data-testid="stTabs"] [role="tab"] p {{ font-size: 15.5px; font-weight: 600; color: {UI_MUTE}; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: #0b0b0b; }}
/* tabs wrap onto a second row instead of scrolling out of view; the selected tab draws its own underline */
[data-testid="stTabs"] [role="tablist"], [data-testid="stTabs"] [role="tablist"] > div {{ flex-wrap: wrap; overflow: visible !important; }}
[data-testid="stTabs"] [role="tab"] {{ flex: 0 0 auto; box-shadow: inset 0 -3px 0 transparent; }}
[data-testid="stTabs"] [role="tab"] p {{ white-space: nowrap; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{ box-shadow: inset 0 -3px 0 #2a78d6; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none !important; }}

/* headline figures as cards */
[data-testid="stMain"] [data-testid="stMetric"] {{ background: #fff; border: 1px solid {UI_LINE}; border-radius: 14px; padding: 14px 16px 12px; height: 100%; }}
[data-testid="stMain"] [data-testid="stMetricLabel"] p {{ font-weight: 600; color: {UI_MUTE}; font-size: 13.5px; }}
[data-testid="stMain"] [data-testid="stMetricLabel"], [data-testid="stMain"] [data-testid="stMetricLabel"] div,
[data-testid="stMain"] [data-testid="stMetricLabel"] p {{ white-space: normal; overflow: visible; text-overflow: clip; }}
[data-testid="stMain"] [data-testid="stMetricValue"] {{ font-weight: 700; letter-spacing: -.01em; font-variant-numeric: tabular-nums; }}
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) {{ height: 100%; }}

/* charts and tables sit on cards */
[data-testid="stMain"] [data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid {UI_LINE}; border-radius: 14px; padding: 8px 6px 2px; }}
[data-testid="stMain"] [data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ border-radius: 12px; border-color: {UI_LINE}; background: #fff; }}

/* choice buttons (all are side-by-side options) look like a segmented control */
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {{ display: inline-flex; flex-wrap: wrap; gap: 0; background: #EFEEEA;
   border-radius: 11px; padding: 3px; }}
[data-testid="stMain"] [data-testid="stRadioOption"] {{ margin: 0; padding: 7px 14px; border-radius: 8px; min-height: 38px;
   display: flex; align-items: center; cursor: pointer; }}
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
[data-testid="stMain"] [data-testid="stRadioOption"]:hover {{ background: #ffffff99; }}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] {{ background: #fff; box-shadow: 0 1px 3px #0b0b0b26; }}
[data-testid="stMain"] [data-testid="stRadioOption"] p {{ font-size: 14px; font-weight: 500; }}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] p {{ font-weight: 700; color: #1d5fae; }}
[data-testid="stMain"] [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid #2a78d6; }}
[data-testid="stMain"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] p {{ font-weight: 600; color: {UI_MUTE}; font-size: 13.5px; }}
</style>""", unsafe_allow_html=True)
P = config.PROCESSED_DIR


# ------------------------------------------------------------------ data
def _safe(fn, *a):
    """Forward-looking charts are optional: a missing file hides the chart instead of breaking the app."""
    try:
        return fn(*a)
    except (FileNotFoundError, KeyError, IndexError, ValueError):
        return None


def data_stamp() -> float:
    """Latest change to any processed file. The cache below is keyed on it, so a refresh that
    commits new data shows up on the next page load instead of after an app restart."""
    return max((f.stat().st_mtime for f in P.glob("*") if f.is_file()), default=0.0)


@st.cache_data(max_entries=2)
def load(stamp: float):
    if not (P / "meta.json").exists():
        return None
    r = lambda f, **k: pd.read_csv(P / f, **k)
    opt = lambda f, **k: pd.read_csv(P / f, **k) if (P / f).exists() else None
    # the EIA company files cover all of New England; this app shows Massachusetts only
    ma = lambda d: d[d["state"] == "MA"].reset_index(drop=True) if d is not None else None
    return {
        "meta": json.loads((P / "meta.json").read_text()),
        "dfd": r("demand_frame.csv", index_col=0, parse_dates=True),
        "fc": r("demand_forecast.csv", index_col=0, parse_dates=True),
        "scores": r("demand_scores.csv", index_col=0),
        "scores_x": r("demand_scores_actualwx.csv", index_col=0),
        "mape_h": r("demand_mape_by_h.csv", index_col=0),
        "wn": r("demand_weather_normalized.csv", index_col=0, parse_dates=True),
        "dfp": r("price_frame.csv", index_col=0, parse_dates=True),
        "ps1": r("price_scores_h1.csv", index_col=0),
        "ps4": r("price_scores_h4.csv", index_col=0),
        "wf4": r("price_wf_h4.csv", parse_dates=["date"]),
        "wf1": r("price_wf_h1.csv", parse_dates=["date"]),
        "latest": r("price_latest_forecasts.csv", parse_dates=["as_of"]),
        "shap": r("price_shap_h4.csv", index_col=0, parse_dates=True),
        # optional extensions (present when the pipeline produced them)
        "terr": opt("ma_gas_territory.csv", keep_default_na=False),
        "towns": json.loads((P / "ma_towns.geojson").read_text(encoding="utf-8"))
                 if (P / "ma_towns.geojson").exists() else None,
        "tariff": opt("ma_gaf_ldaf_monthly.csv", parse_dates=["month", "effective"]),
        "hh_therm": opt("henry_hub_monthly_therm.csv", index_col=0, parse_dates=True),
        "co_fc": ma(opt("company_forecasts.csv", parse_dates=["month"])),
        "co_shares": ma(opt("company_shares.csv")),
        "co_annual": ma(opt("company_annual.csv")),
        "ma_price_fc": opt("ma_company_price_forecast.csv", parse_dates=["month"]),
        "ma_gaf_fit": opt("ma_company_gaf_fit.csv"),
        "ma_sd": opt("ma_company_supply_demand.csv", parse_dates=["month"]),
        "ma_metrics": opt("ma_company_metrics.csv"),
        "ma_hc": opt("ma_heat_content.csv"),
        "ma_fsp": opt("ma_fsp_check.csv"),
        "ma_seg": opt("ma_fsp_segments.csv"),
        # NYMEX futures (updated every weekday by .github/workflows/nymex-daily.yml)
        "nx_daily": opt("nymex_daily.csv", index_col=0, parse_dates=True),
        "vm1": opt("price_vs_market_h1.csv", index_col="challenger"),
        "vm4": opt("price_vs_market_h4.csv", index_col="challenger"),
        "nx_strip": opt("nymex_strip_latest.csv", parse_dates=["as_of", "prior_as_of"]),
        "nx_meta": json.loads((P / "nymex_meta.json").read_text()) if (P / "nymex_meta.json").exists() else {},
        "po": _safe(outlook.price_outlook, P),
        "do": _safe(outlook.demand_outlook, P),
    }


LEGEND_WIDTH = 620   # px a legend row is assumed to have (narrow screens); wider screens just get spare room
LEGEND_ROW = 22      # px per legend row


def legend_rows(fig) -> int:
    """How many rows a horizontal legend needs at LEGEND_WIDTH (over- rather than under-estimated)."""
    names = [t.name for t in fig.data if t.name and t.showlegend is not False]
    rows, used = (1 if names else 0), 0
    for n in names:
        w = 8 * len(n) + 50                                          # text + swatch + gap
        if used and used + w > LEGEND_WIDTH:
            rows, used = rows + 1, 0
        used += w
    return rows


def legend_below(fig):
    """Pin the legend to the bottom edge of the chart and reserve exactly enough room for it,
    so it never covers the title (above) or the x-axis dates (below the plot)."""
    rows = legend_rows(fig)
    axis = 30 + (22 if fig.layout.xaxis.title.text else 0)      # tick labels (+ axis title)
    fig.update_layout(
        legend=dict(orientation="h", x=0, xanchor="left", yref="container", y=0, yanchor="bottom",
                    font=dict(color=INK_2)),
        margin=dict(b=axis + rows * LEGEND_ROW + 8))
    return fig


def style(fig, title, ytitle, height=400):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16, color=INK)),
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, height=height,
        margin=dict(l=10, r=10, t=60, b=10), hovermode="x unified",
        font=dict(color=INK_2),
    )
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    # Legend below the plot: above it, a legend that wraps onto 2+ lines covers the title.
    return legend_below(fig)


def add_events_detailed(fig, start, end):
    """Events inside [start, end] with horizontal labels (for a one-year view): dotted line for a
    one-day event, shaded band for one that lasts weeks. Labels alternate between two heights so
    neighbouring ones don't collide. Returns the labels shown, for the notes under the chart."""
    periods = {lab: (pd.Timestamp(a), pd.Timestamp(b)) for a, b, lab in config.EVENT_PERIODS}
    items = [(pd.Timestamp(d), lab) for d, lab in config.EVENTS if lab not in periods]
    items += [(a, lab) for lab, (a, b) in periods.items()]
    shown = []
    for i, (d, lab) in enumerate(sorted(x for x in items if start <= x[0] <= end)):
        if lab in periods and (periods[lab][1] - periods[lab][0]).days >= 7:
            fig.add_vrect(x0=periods[lab][0], x1=periods[lab][1], fillcolor=SERIES[1], opacity=0.10,
                          line_width=0, layer="below")
        else:
            fig.add_vline(x=d, line=dict(color=INK_2, width=1, dash="dot"))
        fig.add_annotation(x=d, y=1.0 if i % 2 == 0 else 0.90, yref="paper", text=f"<b>{lab}</b>",
                           showarrow=False, xanchor="left", yanchor="top", xshift=4,
                           bgcolor=SURFACE, opacity=0.95, borderpad=2, font=dict(size=11, color=INK))
        shown.append(lab)
    return shown


def add_events(fig, start):
    """Dotted markers for major market events (context only, not model inputs)."""
    for d, label in config.EVENTS:
        d = pd.Timestamp(d)
        if d >= start:
            fig.add_vline(x=d, line=dict(color=INK_2, width=1, dash="dot"))
            # background box keeps the label readable where it crosses a price line
            fig.add_annotation(x=d, y=1, yref="paper", text=label, showarrow=False,
                               textangle=-90, xanchor="right", yanchor="top",
                               bgcolor=SURFACE, opacity=0.95, borderpad=1,
                               font=dict(size=10, color=INK_2))


WINTER_M = [11, 12, 1, 2, 3]
FC_WASH = "rgba(42,120,214,0.07)"     # background of the forecast zone
FC_BAND = "rgba(42,120,214,0.18)"     # model uncertainty range
FUTURES_COLOR = "#0f7b6c"


def forecast_zone(fig, start, end, actual_label):
    """Shade everything after the latest actual and label the split, so forecast reads as forecast."""
    fig.add_vrect(x0=start, x1=end, fillcolor=FC_WASH, line_width=0, layer="below")
    fig.add_vline(x=start, line=dict(color=INK_2, width=1.2, dash="dot"))
    fig.add_annotation(x=start, y=1, yref="paper", text=actual_label, showarrow=False, xanchor="right",
                       yanchor="bottom", xshift=-4, font=dict(size=11, color=INK_2))
    fig.add_annotation(x=start, y=1, yref="paper", text="<b>FORECAST →</b>", showarrow=False, xanchor="left",
                       yanchor="bottom", xshift=6, font=dict(size=11, color=SERIES[0]))


def price_outlook_chart(po: dict, months_ahead: int):
    """Two Henry Hub lines, each continuous across the 'latest actual' split:
    spot (black, actual) running into the model forecast (blue dashed), and
    NYMEX futures (green): the front-month price in the past, then the futures curve by delivery month."""
    hist, path, fut, front = po["history"], po["path"], po["futures"], po.get("front", pd.DataFrame())
    last = po["last_date"]
    start, end = last - pd.DateOffset(months=12), last + pd.DateOffset(months=months_ahead)
    fut = fut[fut["date"] <= end]
    front = front[front["date"] >= start] if len(front) else front
    fig = go.Figure()
    # --- NYMEX: past front month + forward curve, one green line
    if len(front) or len(fut):
        fig.add_trace(go.Scatter(x=front["date"], y=front["price"], name="NYMEX Henry Hub futures (front month, past)",
                                 legendgroup="nymex", line=dict(color=FUTURES_COLOR, width=1.6), opacity=0.7,
                                 hovertemplate="%{x|%b %d, %Y}: $%{y:.2f}<extra>NYMEX front month</extra>"))
    if len(fut):
        bridge = front.iloc[-1:] if len(front) else pd.DataFrame(columns=["date", "price"])
        fig.add_trace(go.Scatter(
            x=list(bridge["date"]) + list(fut["date"]), y=list(bridge["price"]) + list(fut["price"]),
            name="NYMEX Henry Hub futures (by delivery month)", legendgroup="nymex", mode="lines+markers",
            line=dict(color=FUTURES_COLOR, width=2.4, dash="dot", shape="spline"),
            marker=dict(symbol="diamond", size=[0] * len(bridge) + [8] * len(fut), color=FUTURES_COLOR),
            customdata=[""] * len(bridge) + list(pd.to_datetime(fut["contract"] + "-01").dt.strftime("%B %Y")),
            hovertemplate="%{customdata} contract: $%{y:.3f}<extra>NYMEX futures</extra>"))
        fl = fut.iloc[-1]
        fig.add_annotation(x=fl["date"], y=fl["price"], text=f"<b>NYMEX {pd.Timestamp(fl['contract'] + '-01'):%b %Y}: ${fl['price']:.2f}</b>",
                           showarrow=False, xanchor="right", yanchor="bottom", yshift=8, font=dict(size=11, color=FUTURES_COLOR),
                           bgcolor=SURFACE)
    # --- Henry Hub spot: actual (black) running into the model forecast (blue)
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["price"], name="Henry Hub spot, actual (weekly average)",
                             line=dict(color=INK, width=2.4),
                             hovertemplate="%{x|%b %d, %Y}: $%{y:.2f}<extra>Henry Hub spot (actual)</extra>"))
    band = path[path["h"] > 0]
    fig.add_trace(go.Scatter(x=list(path["date"]) + list(path["date"][::-1]), y=list(path["hi"]) + list(path["lo"][::-1]),
                             fill="toself", fillcolor=FC_BAND, line=dict(width=0), hoverinfo="skip", mode="lines",
                             name=f"Likely range of the model forecast ({po['level']:.0%})"))
    fig.add_trace(go.Scatter(
        x=path["date"], y=path["fcst"], name=f"Henry Hub spot, model forecast ({po['model']})", mode="lines+markers",
        line=dict(color=SERIES[0], width=3.2, dash="dash"),
        marker=dict(size=[0] + [11] * len(band), color=SURFACE, line=dict(color=SERIES[0], width=2.5)),
        customdata=np.c_[path["h"], path["lo"], path["hi"]],
        hovertemplate="%{x|%b %d}: $%{y:.2f} (%{customdata[0]}-week forecast; likely $%{customdata[1]:.2f}–$%{customdata[2]:.2f})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[last], y=[po["last_price"]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=9, color=INK)))
    fig.add_annotation(x=last, y=po["last_price"], text=f"<b>Spot ${po['last_price']:.2f}</b><br>week of {last:%b %-d}",
                       showarrow=True, arrowhead=0, ax=-58, ay=34, font=dict(size=11, color=INK), arrowcolor=INK,
                       bgcolor=SURFACE, align="right")
    p4 = path[path["h"] == path["h"].max()].iloc[0]
    fig.add_annotation(x=p4["date"], y=p4["hi"], text=f"<b>Model: ${p4['fcst']:.2f} in {int(p4['h'])} wk</b>",
                       showarrow=True, arrowhead=0, ax=-20, ay=-30, font=dict(size=12, color=SERIES[0]),
                       arrowcolor=SERIES[0], bgcolor=SURFACE)
    forecast_zone(fig, last, end, f"Latest spot price · {last:%b %-d}")
    today = pd.Timestamp.today().normalize()
    if last < today < end:
        fig.add_vline(x=today, line=dict(color=GRID, width=1))
        fig.add_annotation(x=today, y=0, yref="paper", text="Today", showarrow=False, yanchor="bottom",
                           xanchor="left", xshift=3, font=dict(size=10, color=INK_2))
    # keep the forward view readable: cap the axis near the forecast range and flag any spike above it
    shown = hist[hist["date"] >= start]
    ymax = max(path["hi"].max(), fut["price"].max() if len(fut) else 0, shown["price"].quantile(0.9)) * 1.25
    if shown["price"].max() > ymax:
        pk = shown.loc[shown["price"].idxmax()]
        fig.add_annotation(x=pk["date"], y=ymax, text=f"↑ ${pk['price']:.2f} week of {pk['date']:%b %-d} (off scale)",
                           showarrow=False, yanchor="top", xanchor="left", xshift=6, font=dict(size=11, color=INK_2),
                           bgcolor=SURFACE)
    fig = style(fig, "Henry Hub: spot price and NYMEX futures, past year and ahead", "$/MMBtu", 460)
    ymin = min(path["lo"].min(), fut["price"].min() if len(fut) else 9e9, shown["price"].quantile(0.05),
               front["price"].quantile(0.05) if len(front) else 9e9) * 0.8
    fig.update_yaxes(range=[ymin, ymax], tickprefix="$")
    fig.update_xaxes(range=[start, end + pd.Timedelta(days=10)], dtick="M2" if months_ahead <= 12 else "M3",
                     tickformat="%b<br>%Y")
    fig.update_layout(margin=dict(t=80))
    return fig


def demand_outlook_chart(do: dict, k: float = 1.0, unit: str = "Bcf"):
    """k converts Bcf to the display unit (Btu per cf / 1000 for MMDth)."""
    hist, fc, last = do["history"] * k, do["forecast"] * k, do["last_actual"]
    end = fc.index[-1] + pd.DateOffset(days=20)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Actual", line=dict(color=INK, width=2),
                             mode="lines+markers", marker=dict(size=4),
                             hovertemplate="%{x|%b %Y}: %{y:.1f} " + unit + "<extra>Actual</extra>"))
    if "lo90" in fc:
        fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc["hi90"]) + list(fc["lo90"][::-1]),
                                 fill="toself", fillcolor=FC_BAND, line=dict(width=0), hoverinfo="skip", mode="lines",
                                 name="Likely range (90%)"))
    for s_ in ("cold", "warm"):
        fig.add_trace(go.Scatter(x=fc.index, y=fc[s_], name=f"{s_.title()} weather", mode="lines",
                                 line=dict(color=SCENARIO_COLORS[s_], width=1.6, dash="dot"),
                                 hovertemplate="%{x|%b %Y}: %{y:.1f} " + unit + "<extra>" + s_.title() + " weather</extra>"))
    # the normal-weather forecast continues from the latest actual so the hand-off is visible
    x = [last] + list(fc.index); y = [hist.iloc[-1]] + list(fc["normal"])
    fig.add_trace(go.Scatter(x=x, y=y, name="Forecast, normal weather", mode="lines+markers",
                             line=dict(color=SERIES[0], width=3.2, dash="dash"),
                             marker=dict(size=[0] + [8] * len(fc), color=SURFACE, line=dict(color=SERIES[0], width=2)),
                             hovertemplate="%{x|%b %Y}: %{y:.1f} " + unit + "<extra>Forecast, normal weather</extra>"))
    forecast_zone(fig, last, end, f"Latest actual · {last:%b %Y}")
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    if this_month in fc.index:
        v = fc.at[this_month, "normal"]
        fig.add_trace(go.Scatter(x=[this_month], y=[v], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=SERIES[0], width=2))))
        fig.add_annotation(x=this_month, y=v, text=f"<b>This month ({this_month:%b}): {v:.1f} {unit}</b>",
                           showarrow=True, arrowhead=0, ax=-70, ay=-40, font=dict(size=11, color=SERIES[0]),
                           arrowcolor=SERIES[0], bgcolor=SURFACE)
    peak = fc["normal"].idxmax()
    fig.add_annotation(x=peak, y=fc.at[peak, "normal"], text=f"Peak {peak:%b}: {fc.at[peak, 'normal']:.1f} {unit}",
                       showarrow=True, arrowhead=0, ax=50, ay=-28, font=dict(size=11, color=INK_2), arrowcolor=INK_2,
                       bgcolor=SURFACE)
    fig = style(fig, f"Massachusetts utility gas demand: recent and next 12 months · {do['model']}", f"{unit} per month", 460)
    fig.update_xaxes(range=[hist.index[0] - pd.DateOffset(days=15), end], dtick="M3", tickformat="%b<br>%Y")
    fig.update_layout(margin=dict(t=80))
    return fig


D = load(data_stamp())


def _heat_contents(ca: pd.DataFrame | None, years: int = 3) -> tuple[dict, dict]:
    """Btu per cf by (state, company) and by state, volume-weighted over the latest EIA-176 years.
    Volumes convert to dekatherms as MMcf x Btu/cf = Dth (1 Dth = 1 MMBtu = 10 therms)."""
    if ca is None:
        return {}, {}
    c = ca[ca["heat_content_btu_cf"].between(950, 1150)]
    c = c[c["year"] > c["year"].max() - years].assign(w=lambda x: x["ldc_volume_mcf"].fillna(0) + 1)
    wavg = lambda d: float(np.average(d["heat_content_btu_cf"], weights=d["w"]))
    co = c.groupby(["state", "company"]).apply(wavg, include_groups=False).to_dict()
    st_ = c.groupby("state").apply(wavg, include_groups=False).to_dict()
    return co, st_


HC_CO, HC_ST = _heat_contents(D["co_annual"]) if D is not None else ({}, {})


def _heating_season_label(fc_index) -> str:
    """'Heating Season 2026/27 (Nov–Mar)' for the first November in the forecast horizon (DPU split-year style)."""
    nov = [d for d in pd.DatetimeIndex(fc_index) if d.month == 11]
    y = nov[0].year if nov else pd.DatetimeIndex(fc_index)[0].year
    return f"Heating Season {y}/{str(y + 1)[-2:]} (Nov–Mar)"


HS = _heating_season_label(D["fc"].index) if D is not None else "Heating Season (Nov–Mar)"
UNITS_NOTE = ("Volumes in dekatherms, as in DPU filings: 1 Dth = 1 MMBtu = 10 therms; MDth = thousand Dth, MMDth = "
              "million Dth (1 MDth = 1 BBtu). Converted from EIA's cubic feet at each utility's own reported heat "
              "content (EIA-176, about 1,030 Btu/cf in Massachusetts).")
head_slot = st.empty()   # header band, filled once the data is loaded (below)

if D is None:
    st.warning("No processed data found. Run `python -m src.pipeline --pull` with "
               "`EIA_API_KEY` set, then commit `data/processed/`.")
    st.stop()

m = D["meta"]


def _month(s, fmt):
    try:
        return pd.Timestamp(s).strftime(fmt)
    except Exception:  # noqa: BLE001
        return str(s)


nxh = {**m, **(D.get("nx_meta") or {})}   # newest NYMEX figures win
tiles = []
if nxh.get("nymex_front_last") is not None:
    tiles.append(("live", f"${nxh['nymex_front_last']:.2f}/MMBtu",
                  f"NYMEX Henry Hub front month, settled {_month(nxh.get('nymex_front_through'), '%b %-d, %Y')}"))
ws = nxh.get("nymex_winter_strip") or {}
if ws.get("mmbtu") is not None:
    tiles.append(("", f"${ws['mmbtu']:.2f}/MMBtu", f"Futures average, {ws.get('label', 'rest of winter')}"))
if D["terr"] is not None:
    tiles.append(("", f"{(D['terr']['company'] != '').sum()} of {len(D['terr'])}", "Massachusetts cities and towns with gas utility service"))
tiles.append(("", _month(m.get("demand_data_through"), "%b %Y"), "Utility demand data through (EIA monthly)"))
head_slot.markdown(
    "<div class='nehead'><span class='tag'>Massachusetts gas companies · Demand, supply &amp; prices</span>"
    "<h1>Massachusetts Gas Companies: Territories, Demand &amp; Prices</h1>"
    "<p class='sub'>Where each Massachusetts gas utility serves, how much gas its customers need, and what they pay per "
    "therm (GAF/LDAF), with the Henry Hub price behind it · public DPU, MassGIS, EIA, CME NYMEX and ERA5 weather data</p>"
    "<p class='by'>Created by <b>Cathy Kam</b></p>"
    "<div class='nstats'>" + "".join(f"<div class='nstat {c}'><b>{v}</b><span>{k}</span></div>" for c, v, k in tiles)
    + "</div></div>", unsafe_allow_html=True)

tab_map, tab_co, tab_ma, tab_d, tab_t, tab_p, tab_m = st.tabs(
    ["Service territory map", "Gas companies", "12-month outlook", "Demand forecast",
     "Price per therm (GAF/LDAF)", "Henry Hub price", "Method"])

MA_SHORT = {"National Grid – Boston Gas": "Boston Gas (National Grid)", "National Grid – Colonial Gas": "Colonial Gas (National Grid)", "Eversource – NSTAR Gas": "NSTAR Gas (Eversource)",
            "Eversource Gas of MA": "Eversource Gas of MA", "Berkshire Gas": "Berkshire Gas",
            "Liberty – Fall River/N. Attleboro": "Liberty (Fall River)", "Liberty – Blackstone": "Liberty (Blackstone)",
            "Unitil – Fitchburg Gas": "Unitil (Fitchburg)", "Holyoke Gas & Electric (municipal)": "Holyoke G&E",
            "Westfield Gas & Electric (municipal)": "Westfield G&E", "Middleborough Gas & Electric (municipal)": "Middleborough G&E",
            "Wakefield Gas & Light (municipal)": "Wakefield G&L"}
MA_COLORS = SERIES + ["#5b6b7f", "#a3a3a3", "#c9a227"]
# One color per company, the same on the map and in every by-company chart. Companies that border each other on
# the map were checked to stay distinguishable with color-vision deficiency.
MUNI = "Municipal gas department"
CO_COLOR = {"National Grid – Boston Gas": "#2a78d6", "National Grid – Colonial Gas": "#0b2e6b",
            "Eversource – NSTAR Gas": "#eb6834", "Eversource Gas of MA": "#1baf7a", "Berkshire Gas": "#eda100",
            "Liberty": "#c2378f", "Liberty – Fall River/N. Attleboro": "#c2378f", "Liberty – Blackstone": "#e08cc0",
            "Unitil – Fitchburg Gas": "#7a4a1e", MUNI: "#e34948", "Holyoke Gas & Electric (municipal)": "#e34948",
            "Westfield Gas & Electric (municipal)": "#f08a89", "Middleborough Gas & Electric (municipal)": "#a32625",
            "Wakefield Gas & Light (municipal)": "#f7bcbb"}

# ---- customer types from each company's own Forecast and Supply Plan (DPU standard tables G-1 ... G-5) ----
CTYPES = ["Residential heating", "Residential non-heating", "Commercial & industrial", "Other firm",
          "Capacity-eligible transportation", "Capacity-exempt transportation", "Company use & unaccounted-for"]
CTYPE_HELP = {
    "Residential heating": "Residential customers who heat with gas (Table G-1)",
    "Residential non-heating": "Residential customers using gas for cooking/water heating only (Table G-2)",
    "Commercial & industrial": "Firm commercial and industrial customers: low/high load factor C&I (Tables G-3A/G-3B "
                               "or G-3(LLF)/G-3(HLF)); National Grid files commercial and industrial (G-3(A)/(B))",
    "Other firm": "National Grid Table G-3(C): G7, G17, company use and other customer choice",
    "Capacity-eligible transportation": "Eversource Table G-4A: transportation customers the company plans "
                                        "capacity for (capacity-assigned)",
    "Capacity-exempt transportation": "National Grid Table G-4(D): transportation customers who buy their own "
                                      "capacity. Berkshire and Liberty keep these inside their C&I classes; "
                                      "Eversource's planning load leaves them out",
    "Company use & unaccounted-for": "Gas the company uses itself and gas lost or unmeasured on the system",
}
CTYPE_ALL = "All customer types"


def fsp_rows(seg, company=None, ctype=None):
    """Customer-class rows (not totals) from the F&SP tables, optionally for one company and one type."""
    r = seg[seg["in_total"] == 1]
    if company is not None:
        r = r[r["company"] == company]
    if ctype not in (None, CTYPE_ALL):
        r = r[r["group"] == ctype]
    return r


def fsp_class_table(rows):
    """Filed classes as a display table, volumes in MDth (thousand Dth), as in the DPU tables."""
    t = rows.copy()
    t["Use per customer (Dth/yr)"] = ((t["normal_heating_dth"] + t["normal_nonheating_dth"]) / t["customers"]).where(
        t["customers"] > 0)
    t["Source"] = t["docket"] + ", " + t["source_table"]
    t["Customer type (as filed)"] = t["customer_type"] + t["division"].fillna("").map(
        lambda d: f" — {d}" if d == "Blackstone" else "")
    out = pd.DataFrame({
        "Customer type (as filed)": t["Customer type (as filed)"],
        "Source": t["Source"],
        "Customers": t["customers"],
        "Heating Season, Normal Year (MDth)": t["normal_heating_dth"] / 1000,
        "Non-Heating Season, Normal Year (MDth)": t["normal_nonheating_dth"] / 1000,
        "Heating Season, Design Year (MDth)": t["design_heating_dth"] / 1000,
        "Use per customer (Dth/yr)": t["Use per customer (Dth/yr)"],
    })
    if "company" in t and t["company"].nunique() > 1:
        out.insert(0, "Company", t["company"].map(MA_SHORT).fillna(t["company"]))
    return out


FSP_FMT = {"Customers": "{:,.0f}", "Heating Season, Normal Year (MDth)": "{:,.1f}",
           "Non-Heating Season, Normal Year (MDth)": "{:,.1f}", "Heating Season, Design Year (MDth)": "{:,.1f}",
           "Use per customer (Dth/yr)": "{:,.1f}"}
def fsp_mix_chart(rows, title, by="company"):
    """Horizontal stacked bars of Heating Season, Normal Year (MDth) by customer type."""
    fig = go.Figure()
    rows = rows.assign(name=rows["company"].map(MA_SHORT).fillna(rows["company"]))
    if by == "company":
        g = rows.groupby(["name", "group"])["normal_heating_dth"].sum().unstack(fill_value=0) / 1000
        g = g.loc[g.sum(axis=1).sort_values().index]
        for i, t_ in enumerate([t_ for t_ in CTYPES if t_ in g.columns]):
            fig.add_trace(go.Bar(y=g.index, x=g[t_], orientation="h", name=t_,
                                 marker=dict(color=MA_COLORS[CTYPES.index(t_) % len(MA_COLORS)]),
                                 hovertemplate="%{y}: %{x:,.1f} MDth<extra>" + t_ + "</extra>"))
        fig.update_layout(barmode="relative", legend=dict(orientation="h", y=-0.15))
        h = 140 + 46 * len(g)
    else:   # one company: each filed class, Normal vs. Design Year
        t = fsp_class_table(rows).iloc[::-1]
        lab = t["Customer type (as filed)"]
        fig.add_trace(go.Bar(y=lab, x=t["Heating Season, Normal Year (MDth)"], orientation="h", name="Normal Year",
                             marker=dict(color=SERIES[0]), hovertemplate="%{y}: %{x:,.1f} MDth<extra>Normal Year</extra>"))
        fig.add_trace(go.Bar(y=lab, x=t["Heating Season, Design Year (MDth)"], orientation="h", name="Design Year",
                             marker=dict(color=SERIES[1]), hovertemplate="%{y}: %{x:,.1f} MDth<extra>Design Year</extra>"))
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.15))
        h = 160 + 52 * len(t)
    fig.update_xaxes(title="MDth, Heating Season (Nov–Mar)")
    return style(fig, title, "", h)


def _mdth(v):
    return f"{v / 1000:,.0f} MDth" if abs(v) >= 1e6 else f"{v / 1000:,.1f} MDth"


def fsp_company_panel(seg, company, label, ctype):
    """Customer-type breakdown for one company from its F&SP."""
    allr = fsp_rows(seg, company)
    if allr.empty:
        st.info(f"{label}: no Forecast and Supply Plan customer-class tables are loaded for this utility, so it "
                "has no customer-type breakdown here.")
        return
    tot = seg[(seg["company"] == company) & (seg["in_total"] == 0)]
    tot_hs = tot["normal_heating_dth"].sum()
    src = f"{tot['docket'].iloc[0]} (filed {tot['filed'].iloc[0]})"
    if ctype == CTYPE_ALL:
        st.markdown(f"##### {label}: Heating Season 2026/27 (Nov–Mar) demand by customer type, from its "
                    f"Forecast and Supply Plan ({src})")
        st.plotly_chart(fsp_mix_chart(allr, f"{label}: Heating Season by customer type", by="class"),
                        width="stretch")
        rows = allr
    else:
        rows = fsp_rows(seg, company, ctype)
        st.markdown(f"##### {label}: {ctype}, from its Forecast and Supply Plan ({src})")
        k1, k2, k3, k4 = st.columns(4)
        hs, dz = rows["normal_heating_dth"].sum(), rows["design_heating_dth"].sum()
        k1.metric("Heating Season 2026/27, Normal Year", _mdth(hs),
                  f"{hs / tot_hs:.1%} of company total", delta_color="off")
        k2.metric("Heating Season 2026/27, Design Year", _mdth(dz),
                  f"{dz / hs - 1:+.1%} vs. Normal Year" if hs > 0 else None, delta_color="off")
        k3.metric("Non-Heating Season 2026/27, Normal Year",
                  _mdth(rows['normal_nonheating_dth'].sum()))
        cu = rows["customers"].sum(min_count=1)
        k4.metric("Customers (average, 2026/27)", f"{cu:,.0f}" if pd.notna(cu) else "not reported",
                  help="Average number of customers in the forecast year; the tables give no count for "
                       "transportation planning load or company use and unaccounted-for gas")
        st.caption(CTYPE_HELP.get(ctype, ""))
    tb = fsp_class_table(rows)
    st.dataframe(tb.style.format(FSP_FMT, na_rep="–"), width="stretch", hide_index=True)
    notes = [n_ for n_ in rows["note"].dropna().unique() if n_]
    st.caption(" ".join(f"{n_}." for n_ in notes) + " " + FSP_NOTE)


FSP_NOTE = ("Source: each company's latest Forecast and Supply Plan in the DPU File Room, forecast split-year "
            "2026/27 (Nov–Oct), Heating Season = Nov–Mar. Customer types and table numbers are as each company files "
            "them; National Grid's tables cover Boston Gas including the Colonial division; Liberty's are for "
            "Fall River/North Attleboro (its small Blackstone area reports annual figures only and is left out). Bases differ: Eversource reports planning load "
            "(capacity-exempt transportation left out), National Grid wholesale volumes with capacity-exempt shown "
            "separately (power plants left out), Berkshire and Liberty firm sendout with capacity-exempt load inside "
            "their C&I classes. Interruptible load is not included. Filings date from 2023 to 2026.")


# ------------------------------------------------------------------ demand
with tab_d:
    fc, dfd, sc = D["fc"], D["dfd"], D["scores"]
    best = m["best_demand_model"]
    winter = fc[fc.index.month.isin([11, 12, 1, 2, 3])]
    naive = sc.at["Seasonal naive", "MAPE %"] if "Seasonal naive" in sc.index else np.nan

    mm, msd = D["ma_metrics"], D["ma_sd"]
    HC = dict(zip(D["ma_hc"]["company"], D["ma_hc"]["btu_per_cf"])) if D["ma_hc"] is not None else {}
    hc_ma = HC.get("MA", 1030.0)               # Btu per cf; 1 MMcf x Btu/cf = Dth
    co_opts = ["All Massachusetts"]
    if mm is not None:
        mm = mm.assign(name=mm["company"].map(MA_SHORT).fillna(mm["company"])).sort_values(
            "winter_normal_mmcf", ascending=False)
        co_opts += mm["name"].tolist()
    seg = D["ma_seg"]
    s1_, s2_ = st.columns(2)
    view_co = s1_.selectbox("Gas company", co_opts, key="d_company",
                            help="Show the headline numbers for one Massachusetts gas utility")
    if seg is not None:
        _key_of = {MA_SHORT.get(c_, c_): c_ for c_ in seg["company"].unique()}
        _types = (CTYPES if view_co == "All Massachusetts" else
                  [t_ for t_ in CTYPES if t_ in set(fsp_rows(seg, _key_of.get(view_co, "?"))["group"])])
        view_ct = s2_.selectbox("Customer type", [CTYPE_ALL] + _types, key="d_ctype",
                                help="Customer classes from the companies' own Forecast and Supply Plans "
                                     "(DPU Tables G-1 to G-5), not EIA's broad sectors")
    else:
        view_ct = CTYPE_ALL
    if seg is not None and view_ct != CTYPE_ALL:
        if view_co != "All Massachusetts":
            fsp_company_panel(seg, _key_of.get(view_co, view_co), view_co, view_ct)
        else:
            st.markdown(f"##### {view_ct} by company, Heating Season 2026/27 (Nov–Mar), from the Forecast and Supply Plans")
            rows = fsp_rows(seg, None, view_ct)
            st.plotly_chart(fsp_mix_chart(rows, f"{view_ct}: Heating Season, Normal Year, by company"), width="stretch")
            st.dataframe(fsp_class_table(rows).style.format(FSP_FMT, na_rep="–"), width="stretch", hide_index=True)
            st.caption(CTYPE_HELP.get(view_ct, "") + ". " + FSP_NOTE + " Figures are not added across companies "
                       "because the filings use different bases and years.")
        st.markdown(f"##### {view_co}: all customer types, this app's 12-month forecast (EIA-176 basis)")

    c1, c2, c3, c4 = st.columns(4)
    if view_co == "All Massachusetts":
        c1.metric(f"{HS}, Normal Year", f"{winter['normal'].sum() * hc_ma / 1e6:,.1f} MMDth",
                  help="Sum of forecast Nov-Mar months within the 12-month horizon, converted at the Massachusetts "
                       f"utilities' reported heat content ({hc_ma:,.0f} Btu/cf, EIA-176)")
        c2.metric("Cold Year increase (90th pct. HDD)", f"{(winter['cold'].sum()/winter['normal'].sum()-1)*100:+.1f}%")
        c3.metric(f"Backtest MAPE · {best}", f"{sc.at[best, 'MAPE %']:.1f}%",
                  f"{sc.at[best, 'MAPE %'] - naive:+.1f} pts vs naive", delta_color="inverse")
        c4.metric("Weather sensitivity (Dth per HDD)", f"{m['mmcf_per_hdd'] * hc_ma:,.0f}")
        if D["do"] is not None:
            st.plotly_chart(demand_outlook_chart(D["do"], hc_ma / 1000, "MMDth"), width="stretch")
    else:
        r = mm[mm["name"] == view_co].iloc[0]
        hc = HC.get(r["company"], hc_ma)
        share = r["winter_normal_mmcf"] / mm["winter_normal_mmcf"].sum()
        c1.metric(f"{HS}, Normal Year", f"{r['winter_normal_mmcf'] * hc / 1e6:,.1f} MMDth",
                  f"{share:.1%} of Massachusetts", delta_color="off",
                  help="Sum of forecast Nov-Mar months: the state forecast split by the company's share, converted "
                       f"at the company's reported heat content ({hc:,.0f} Btu/cf, EIA-176)")
        c2.metric("Cold Year increase (90th pct. HDD)", f"{r['cold_upside_pct']:+.1f}%",
                  f"{r['cold_upside_pct'] - (winter['cold'].sum()/winter['normal'].sum()-1)*100:+.1f} pts vs state",
                  delta_color="off",
                  help="The state's cold-minus-normal swing shared by weather sensitivity, so heating-heavy "
                       "utilities swing more")
        c3.metric(f"Backtest MAPE · {r['backtest_model']} × share", f"{r['backtest_mape_pct']:.1f}%",
                  f"{r['vs_naive_pts']:+.1f} pts vs naive", delta_color="inverse",
                  help=f"Annual, {r['backtest_years']}: the state model's December forecast for the next year "
                       "x the company's prior 3-year share, vs. its actual EIA-176 deliveries")
        c4.metric("Weather sensitivity (Dth per HDD)", f"{r['mmcf_per_hdd'] * hc:,.0f}",
                  f"{r['mmcf_per_hdd'] / m['mmcf_per_hdd']:.0%} of state", delta_color="off")
        if msd is not None:
            g = msd[msd["company"] == r["company"]].set_index("month")
            fig = go.Figure()
            if "lo90" in g:
                fig.add_trace(go.Scatter(x=list(g.index) + list(g.index[::-1]),
                                         y=list(g["hi90"] * hc / 1e6) + list(g["lo90"][::-1] * hc / 1e6),
                                         fill="toself", fillcolor=FC_BAND, line=dict(width=0),
                                         name="90% interval", hoverinfo="skip"))
            for s_, dash in (("cold", "dash"), ("normal", "solid"), ("warm", "dash")):
                fig.add_trace(go.Scatter(x=g.index, y=g[s_] * hc / 1e6, name=f"{s_.title()} weather",
                                         line=dict(color=SCENARIO_COLORS[s_], dash=dash,
                                                   width=2.5 if s_ == "normal" else 1.8)))
            st.plotly_chart(style(fig, f"{view_co}: 12-month demand forecast", "MMDth per month", 440),
                            width="stretch")
        st.caption("Company figures: the Massachusetts forecast split by the company's share of state deliveries "
                   "(EIA-176, latest three years); cold/warm swings and weather sensitivity shared by each "
                   "company's own weather response (annual deliveries vs. HDD), so the companies add up to the "
                   "state. The backtest scorecard and charts below are for Massachusetts as a whole.")
    if seg is not None and view_co != "All Massachusetts" and view_ct == CTYPE_ALL:
        fsp_company_panel(seg, _key_of.get(view_co, view_co), view_co, view_ct)
    st.caption(UNITS_NOTE)
    st.caption(f"Actual data through {m['demand_data_through']} (EIA publishes about two months late), so the "
               "shaded forecast zone starts there. Dashed blue = forecast with normal weather; dotted = a cold or "
               "warm year (90th/10th percentile monthly HDD over the last 15 years); the band is the likely "
               "range from backtest errors at each horizon.")

    a, b = st.columns(2)
    with a:
        st.subheader("Backtest scorecard")
        view = st.radio("Future weather in backtest", ["Normal (ex-ante)", "Actual (ex-post)"],
                        horizontal=True)
        tbl = (sc if view.startswith("Normal") else D["scores_x"]).copy()
        if "RMSE (MMcf)" in tbl:
            tbl["RMSE (MMcf)"] = tbl["RMSE (MMcf)"] * hc_ma / 1000
            tbl = tbl.rename(columns={"RMSE (MMcf)": "RMSE (MDth)"})
        st.dataframe(tbl.drop(columns=["n"]).style.format("{:,.2f}"), width="stretch")
        st.caption("Rolling-origin backtest, 12-month horizon, origins every quarter since Dec 2015.")
    with b:
        mh = D["mape_h"]
        fig = go.Figure()
        for col in mh.columns:
            fig.add_trace(go.Scatter(x=mh.index, y=mh[col], name=col, mode="lines+markers",
                                     line=dict(color=MODEL_COLORS.get(col, NEUTRAL), width=2),
                                     marker=dict(size=7)))
        fig.update_xaxes(title="Months ahead")
        fig = style(fig, "Error by horizon", "MAPE (%)", 460)
        st.plotly_chart(fig, width="stretch")

    wn = D["wn"]
    roll = wn[["y", "y_wn"]].rolling(12).sum().dropna() * hc_ma / 1e6
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll.index, y=roll["y"], name="Actual", line=dict(color=NEUTRAL, width=1.5)))
    fig.add_trace(go.Scatter(x=roll.index, y=roll["y_wn"], name="Weather-normalized",
                             line=dict(color=SERIES[0], width=2.5)))
    st.plotly_chart(style(fig, "Rolling 12-month demand, actual vs. weather-normalized", "MMDth"),
                    width="stretch")
    st.caption("Weather-normalized = actual + sensitivity × (normal HDD − actual HDD). Volumes in dekatherms "
               f"(1 Dth = 1 MMBtu = 10 therms), converted from EIA's cubic feet at {hc_ma:,.0f} Btu/cf. "
               "Its trend shows structural change: efficiency, electrification, customer growth.")

# ------------------------------------------------------------------ price
# ------------------------------------------------------------------ Gas companies
# Names used in the DPU GAF/LDAF files vs. the EIA company names
TARIFF_NAME = {
    "National Grid – Boston Gas": ["National Grid – Boston Gas"],   # Colonial Gas has its own GAF/LDAF
    "Eversource – NSTAR Gas": ["NSTAR Gas (Eversource)"],
    "Eversource Gas of MA": ["Eversource Gas of MA (fmr. Bay State/Columbia)"],
    "Berkshire Gas": ["Berkshire Gas"],
    "Liberty – Fall River/N. Attleboro": ["Liberty – Fall River/N. Attleboro"],
    "Liberty – Blackstone": ["Liberty – Blackstone"],
    "Unitil – Fitchburg Gas": ["Unitil – Fitchburg Gas"],
}
# ------------------------------------------------------------------ service territory map
TWO_CO, NO_GAS = "Two gas companies, striped", "No gas utility service"
MAP_ORDER = ["National Grid – Boston Gas", "National Grid – Colonial Gas", "Eversource Gas of MA", "Eversource – NSTAR Gas",
             "Berkshire Gas", "Liberty", "Unitil – Fitchburg Gas", MUNI, TWO_CO, NO_GAS]
MAP_COLOR = CO_COLOR | {TWO_CO: "#6f6d68", NO_GAS: "#e6e5e0"}
MAJOR_CITIES = ["Boston", "Worcester", "Springfield", "Lowell", "New Bedford", "Fall River", "Brockton", "Pittsfield",
                "Fitchburg", "Barnstable", "Plymouth", "Gloucester", "Greenfield", "Northampton", "Framingham", "Lawrence",
                "Westfield", "North Adams", "Attleboro", "Nantucket"]


def _tint(hex_, t):
    """Mix a color with white by t (0 = the color itself)."""
    rgb = [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * t):02x}" for c in rgb)


def _served_by(r, company):
    return any(c == company or (company == MUNI and c.endswith("(municipal)")) for c in (r["company"], r["company2"]))


def _outline(geometry):
    """x and y of every ring of a town, separated by gaps, ready for one filled Scatter trace."""
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    x, y = [], []
    for poly in polys:
        for ring in poly:
            x += [c[0] for c in ring] + [None]
            y += [c[1] for c in ring] + [None]
    return x[:-1], y[:-1]


def _spread(d, width, size):
    """Keep only labels that don't collide, on a map `width` degrees wide and about 1,100 px across."""
    px, kept = 1100 / width, []
    for r in d.itertuples():
        x, y, w = r.lon * px, r.lat * px * 1.348, len(r.town) * size * .25
        if all(abs(x - x2) > w + w2 or abs(y - y2) > size * 1.15 for x2, y2, w2, _ in kept):
            kept.append((x, y, w, r.Index))
    return d.loc[[k[3] for k in kept]]


def territory_map(tr, gj, focus=None, town=None):
    """Every city and town in its gas company's color; neighbouring towns get different tints of that color so each
    one can be made out. focus dims every other company; town outlines one city or town. Drawn as plain filled
    shapes (not a Plotly geo map), so it needs no map files from an outside server."""
    fig, shapes = go.Figure(), {f["id"]: _outline(f["geometry"]) for f in gj["features"]}
    for r in tr.itertuples():
        on = r.focus or not focus
        color = MAP_COLOR[r.group] if on else "#efeeea"
        if on and r.group not in (NO_GAS, TWO_CO):
            color = _tint(color, (0, .17, .33)[r.shade])
        x, y = shapes[r.town]
        pattern = {}
        if on and r.group == TWO_CO:      # stripes in both companies' colors
            c1, c2 = (CO_COLOR[MUNI if c.endswith("(municipal)") else c] for c in (r.company, r.company2))
            pattern = dict(fillpattern=dict(shape="/", bgcolor=c1, fgcolor=c2, fillmode="overlay", fgopacity=1, size=9, solidity=.5))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, **pattern, line=dict(color="#ffffff", width=.8),
                                 hoveron="fills", hoverinfo="text", text=r.hover, showlegend=False))
    for g_ in MAP_ORDER:
        d = tr[tr["group"] == g_]
        if not focus or d["focus"].any():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{MA_SHORT.get(g_, g_)} ({len(d)})",
                                     marker=dict(symbol="square", size=13, color=MAP_COLOR[g_])))
    x0, x1, y0, y1 = -73.55, -69.88, 41.2, 42.92
    if focus:                              # zoom to the company's territory
        fx = [v for t_ in tr.loc[tr["focus"], "town"] for v in shapes[t_][0] if v is not None]
        fy = [v for t_ in tr.loc[tr["focus"], "town"] for v in shapes[t_][1] if v is not None]
        x0, x1, y0, y1 = min(fx) - .12, max(fx) + .12, min(fy) - .09, max(fy) + .09
    width_ = max(x1 - x0, (y1 - y0) * 2.4)   # degrees across, once the aspect ratio is kept
    if town:
        x, y = shapes[town]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=INK, width=3), hoverinfo="skip", showlegend=False))
    lab = tr[tr["focus"]] if focus else tr[tr["town"].isin(MAJOR_CITIES)]
    lab = lab.assign(first=~lab["town"].isin(MAJOR_CITIES) & (lab["town"] != town)).sort_values("first", kind="stable")
    lab = _spread(lab, width_, 12)
    lab = lab[lab["town"] != town]
    halo = "0 0 3px #fff, 0 0 3px #fff, 0 0 3px #fff, 0 0 4px #fff"
    fig.add_trace(go.Scatter(x=lab["lon"], y=lab["lat"], text=lab["town"], mode="text", showlegend=False, hoverinfo="skip",
                             textfont=dict(size=12, color=INK, shadow=halo)))
    if town:
        t_ = tr[tr["town"] == town]
        fig.add_trace(go.Scatter(x=t_["lon"], y=t_["lat"], text="<b>" + t_["town"] + "</b>", mode="text", showlegend=False,
                                 hoverinfo="skip", textfont=dict(size=15, color=INK, shadow=halo)))
    fig.update_xaxes(visible=False, range=[x0, x1])
    fig.update_yaxes(visible=False, range=[y0, y1], scaleanchor="x", scaleratio=1.348)   # 1 / cos(42.1 deg)
    fig.update_layout(height=760, margin=dict(l=4, r=14, t=46, b=90), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=INK_2), hovermode="closest", dragmode=False,
                      hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK, size=13)),
                      title=dict(text="Massachusetts gas companies by city and town", x=0, font=dict(size=16, color=INK)),
                      legend=dict(orientation="h", x=0, y=-0.01, yanchor="top", itemclick=False, itemdoubleclick=False,
                                  font=dict(size=12.5, color=INK_2)))
    return fig


with tab_map:
    tr, gj = D["terr"], D["towns"]
    if tr is None or gj is None:
        st.info("The map appears after `python scripts/build_service_territory.py`.")
    else:
        # residential heating GAF + LDAF in force now, by company
        rate = {}
        if D["tariff"] is not None:
            t = D["tariff"]
            t = t[(t["category"] == "Residential heating") & (t["month"] == t["month"].max())]
            rate_month = t["month"].max()
            now_ = t.groupby("company")["total_therm"].mean()
            for c_, names_ in (TARIFF_NAME | {"National Grid – Colonial Gas": ["National Grid – Colonial Gas"]}).items():
                if names_[0] in now_.index:
                    rate[c_] = now_[names_[0]]
        tr = tr.copy()
        tr["group"] = [NO_GAS if not a_ else TWO_CO if b_ else MUNI if a_.endswith("(municipal)") else a_
                       for a_, b_ in zip(tr["company"], tr["company2"])]
        tr["hover"] = [f"<b>{t_}</b><br>" + (NO_GAS if not a_ else "<br>".join(MA_SHORT.get(c_, c_) for c_ in (a_, b_) if c_))
                       for t_, a_, b_ in zip(tr["town"], tr["company"], tr["company2"])]
        st.markdown("#### Who serves each Massachusetts city and town")
        f1, f2 = st.columns(2)
        co_ = f1.selectbox("Gas company", ["All companies"] + MAP_ORDER[:8], key="map_co",
                           format_func=lambda c_: MA_SHORT.get(c_, c_),
                           help="Highlight one company's territory and name its cities and towns")
        town = f2.selectbox("Find a city or town", tr["town"].tolist(), index=None, key="map_town",
                            placeholder="Type a city or town")
        focus = None if co_ == "All companies" else co_
        tr["focus"] = [bool(focus) and _served_by(r_, focus) for _, r_ in tr.iterrows()]
        if town:
            r_ = tr[tr["town"] == town].iloc[0]
            cs_ = [MA_SHORT.get(c_, c_) for c_ in (r_["company"], r_["company2"]) if c_]
            st.markdown(f"**{town}:** " + (" and ".join(cs_) if cs_ else "no gas utility service"))
        st.plotly_chart(territory_map(tr, gj, focus, town), width="stretch")
        st.caption("Color = gas company; lighter and darker tints of the same color only separate neighbouring cities and "
                   "towns, and stripes mark towns with two companies. Hover for names; use the + and − buttons to zoom. A company shown for a town may not serve every "
                   "street. Colonial Gas is legally part of Boston Gas (National Grid) and is shown separately because it has "
                   "its own GAF and LDAF. Sources: MassGIS Public Utility Service Providers, January 2026 (DPU data, October "
                   "2025); DPU National Grid town list; MassGIS municipal boundaries (simplified).")

        ca_ = D["co_annual"]
        yr_ = int(ca_["year"].max()) if ca_ is not None else None
        cust = ca_[ca_["year"] == yr_].set_index("company")["total_customers"] if ca_ is not None else pd.Series(dtype=float)
        rows_ = []
        for c_ in MAP_ORDER[:7] + ["Holyoke Gas & Electric (municipal)", "Westfield Gas & Electric (municipal)",
                                   "Middleborough Gas & Electric (municipal)", "Wakefield Gas & Light (municipal)"]:
            mine = tr[(tr["company"] == c_) | (tr["company2"] == c_)]
            both = c_ == "Liberty"
            rt = (f"{rate.get('Liberty – Fall River/N. Attleboro', np.nan):.4f} (Blackstone "
                  f"{rate.get('Liberty – Blackstone', np.nan):.4f})" if both and rate else
                  f"{rate[c_]:.4f}" if c_ in rate else "–")
            cu_ = cust.get("Liberty – Fall River/N. Attleboro" if both else c_)
            rows_.append({"Gas company": MA_SHORT.get(c_, c_), "Cities and towns": len(mine),
                          "Shared with another company": int((mine["company2"] != "").sum()),
                          f"Customers ({yr_})": "in Boston Gas" if c_.endswith("Colonial Gas") else
                          f"{cu_:,.0f}" if cu_ is not None else "–",
                          "Residential heating GAF + LDAF ($/therm)": rt,
                          "Served": ", ".join(mine["town"])})
        st.markdown("##### Territories at a glance")
        st.dataframe(pd.DataFrame(rows_), width="stretch", hide_index=True, height=425)
        st.caption("Towns served by two companies count under both. Customers: EIA Form 176 (Liberty: its Fall River/North "
                   "Attleboro report). "
                   + (f"GAF + LDAF in force {rate_month:%B %Y} (DPU); " if rate else "")
                   + "municipal departments do not file GAFs with the DPU.")
        st.download_button("Download town list (CSV)", tr[["town", "company", "company2"]].rename(
            columns={"town": "City or town", "company": "Gas company", "company2": "Second gas company"}).to_csv(index=False)
            .encode("utf-8-sig"), file_name="ma_gas_companies_by_town.csv", mime="text/csv")

# ------------------------------------------------------------------ Gas companies

with tab_co:
    ca, sh, cf = D["co_annual"], D["co_shares"], D["co_fc"]
    if cf is not None and D["ma_sd"] is not None:
        # Massachusetts companies: cold/warm swings shared by weather sensitivity (src/ma_companies.py),
        # the same numbers as the 12-month outlook and Demand forecast tabs
        alt_ = D["ma_sd"].set_index(["company", "month"])[["cold", "warm"]]
        k = pd.MultiIndex.from_frame(cf[["company", "month"]])
        is_ma = (cf["state"] == "MA").to_numpy() & k.isin(alt_.index)
        cf = cf.copy()
        for c_ in ("cold", "warm"):
            cf.loc[is_ma, c_] = alt_[c_].reindex(k[is_ma]).to_numpy()
    if ca is None:
        st.info("Company data appears after `python -m src.companies` and a pipeline run.")
    else:
        last_y = int(ca["year"].max())
        lat = ca[ca["year"] == last_y].copy()
        # volumes in MMDth: Mcf x Btu/cf / 1e9 (each company's own reported heat content)
        hc_y = lat["heat_content_btu_cf"].where(lat["heat_content_btu_cf"].between(950, 1150))
        hc_y = hc_y.fillna(pd.Series([HC_CO.get((a_, b_)) for a_, b_ in zip(lat["state"], lat["company"])],
                                     index=lat.index)).fillna(1030.0)
        lat["deliveries_bcf"] = lat["ldc_volume_mcf"] * hc_y / 1e9          # MMDth (name kept)
        if cf is not None:
            cfk = cf[cf["month"].dt.month.isin(WINTER_M)].copy()
            k_ = np.array([HC_CO.get((a_, b_), HC_ST.get(a_, 1030.0)) for a_, b_ in zip(cfk["state"], cfk["company"])]) / 1e6
            cfk[["normal", "cold"]] = cfk[["normal", "cold"]].mul(k_, axis=0)   # MMcf -> MMDth
            w = cfk.groupby(["state", "company"])[["normal", "cold"]].sum().reset_index()
            lat = lat.merge(w, on=["state", "company"], how="left")
        if sh is not None:
            lat = lat.merge(sh[["state", "company", "share", "share_trend_pts"]],
                            on=["state", "company"], how="left")
        lat["label"] = lat["company"].map(MA_SHORT).fillna(lat["company"])

        st.markdown(f"#### {len(lat)} Massachusetts gas utilities · EIA Form 176, {last_y}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers served", f"{lat['total_customers'].sum() / 1e6:,.2f} M")
        c2.metric(f"Utility deliveries, {last_y}", f"{lat['deliveries_bcf'].sum():,.0f} MMDth")
        if "normal" in lat:
            c3.metric(f"{HS}, Normal Year", f"{lat['normal'].sum():,.0f} MMDth",
                      f"{(lat['cold'].sum() / lat['normal'].sum() - 1) * 100:+.1f}% in a Cold Year",
                      delta_color="off")
        wavg = (lat["res_price_per_therm"] * lat["res_sales_volume"]).sum() / lat.loc[
            lat["res_price_per_therm"].notna(), "res_sales_volume"].sum()
        c4.metric(f"Avg residential price, {last_y}", f"${wavg:.2f}/therm")

        metric_opts = {
            "Residential price ($/therm)": ("res_price_per_therm", "mean"),
            "Customers": ("total_customers", "sum"),
            f"Deliveries {last_y} (MMDth)": ("deliveries_bcf", "sum"),
            f"{HS}, Normal Year (MMDth)": ("normal", "sum"),
        }
        metric = st.radio("Compare companies by", [k for k, v in metric_opts.items() if v[0] in lat],
                          horizontal=True)
        col = metric_opts[metric][0]

        m1, m2 = st.columns([1.1, 1])
        with m1:
            r = lat.dropna(subset=[col]).sort_values(col)
            tf_ = "$%{x:.2f}" if "price" in col else "%{x:,.0f}" if col == "total_customers" else "%{x:,.1f}"
            fig = go.Figure(go.Bar(x=r[col], y=r["label"], orientation="h", texttemplate=tf_, textposition="outside",
                                   cliponaxis=False, marker=dict(color=[CO_COLOR.get(c_, NEUTRAL) for c_ in r["company"]]),
                                   hovertemplate="%{y}: " + tf_ + "<extra></extra>"))
            fig = style(fig, f"{metric}", "", 470)
            fig.update_layout(hovermode="closest", margin=dict(r=60))
            fig.update_xaxes(showticklabels=False)
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, width="stretch")
        with m2:
            tm = lat[lat["deliveries_bcf"] > 0]
            fig = go.Figure(go.Treemap(
                labels=tm["label"], parents=[""] * len(tm), values=tm["deliveries_bcf"],
                marker=dict(colors=[CO_COLOR.get(c_, NEUTRAL) for c_ in tm["company"]], line=dict(color=SURFACE, width=2)),
                texttemplate="<b>%{label}</b><br>%{value:,.1f} MMDth<br>%{percentRoot:.0%} of state",
                hovertemplate="%{label}<br>%{value:,.1f} MMDth · %{percentRoot:.1%} of state<extra></extra>"))
            fig.update_layout(height=470, margin=dict(l=4, r=16, t=40, b=16), paper_bgcolor=SURFACE,
                              title=dict(text=f"Who delivers Massachusetts' utility gas, {last_y}", x=0,
                                         font=dict(size=15, color=INK)))
            st.plotly_chart(fig, width="stretch")

        st.markdown("##### All companies")
        tbl = lat.set_index("label")[[c for c in [
            "share", "share_trend_pts", "normal", "cold", "deliveries_bcf", "total_customers",
            "res_price_per_therm", "com_price_per_therm", "use_per_res_customer_therms",
            "transport_share_pct", "unaccounted_pct"] if c in lat]].sort_values("deliveries_bcf",
                                                                                 ascending=False)
        tbl.columns = [{"share": "Share of state", "share_trend_pts": "Share chg 5y (pts)",
                        "normal": "Heating Season MMDth (Normal Year)", "cold": "Heating Season MMDth (Cold Year)",
                        "deliveries_bcf": f"Deliveries {last_y} (MMDth)",
                        "total_customers": "Customers", "res_price_per_therm": "Res $/therm",
                        "com_price_per_therm": "Com $/therm",
                        "use_per_res_customer_therms": "Therms/home",
                        "transport_share_pct": "Choice share %", "unaccounted_pct": "UAF %"}[c]
                       for c in tbl.columns]
        tbl.index.name = "Company"
        fmt = {"Share of state": "{:.1%}", "Share chg 5y (pts)": "{:+.1f}", "Heating Season MMDth (Normal Year)": "{:,.2f}",
               "Heating Season MMDth (Cold Year)": "{:,.2f}", f"Deliveries {last_y} (MMDth)": "{:,.2f}",
               "Customers": "{:,.0f}", "Res $/therm": "${:.2f}", "Com $/therm": "${:.2f}",
               "Therms/home": "{:,.0f}", "Choice share %": "{:.0f}", "UAF %": "{:+.1f}"}
        st.dataframe(tbl.style.format(fmt, na_rep="–"), width="stretch", height=420)
        st.caption("Share of state = average share of state utility deliveries, latest 3 years; Heating Season = "
                   "Nov–Mar forecast from the state model split by share. Prices = sales revenue ÷ sales "
                   "volume (supply, delivery and fixed charges together). Choice share = gas delivered for "
                   "customers who buy supply from a marketer. UAF = unaccounted-for gas as % of supply.")

        # ---------------- company deep dive ----------------
        st.divider()
        st.markdown("### Company deep dive")
        opts = lat.sort_values("deliveries_bcf", ascending=False)["label"].tolist()
        pick = st.selectbox("Company", opts)
        row = lat[lat["label"] == pick].iloc[0]
        co, stt = row["company"], row["state"]
        hist = ca[(ca["company"] == co) & (ca["state"] == stt)].set_index("year").copy()
        hc_co = HC_CO.get((stt, co), HC_ST.get(stt, 1030.0))
        k_hist = hist["heat_content_btu_cf"].where(hist["heat_content_btu_cf"].between(950, 1150)).fillna(hc_co) / 1000
        for c_ in ("citygate_sales_volume", "citygate_transport_volume", "lng_withdrawals", "ldc_volume_mcf"):
            hist[c_] = hist[c_] * k_hist                                    # Mcf -> Dth

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Share of state utility load", f"{row.get('share', np.nan):.1%}"
                  if pd.notna(row.get("share")) else "–",
                  f"{row.get('share_trend_pts', 0):+.1f} pts in 5 yrs" if pd.notna(row.get("share_trend_pts"))
                  else None, delta_color="off")
        k2.metric(f"Customers ({last_y})", f"{row['total_customers']:,.0f}")
        k3.metric(f"Residential price ({last_y})", f"${row['res_price_per_therm']:.2f}/therm"
                  if pd.notna(row["res_price_per_therm"]) else "–")
        if "normal" in row and pd.notna(row["normal"]):
            k4.metric(f"{HS}, Normal Year", f"{row['normal']:,.1f} MMDth",
                      f"{row['cold']:,.1f} MMDth in a Cold Year", delta_color="off")

        d1, d2 = st.columns(2)
        with d1:
            if cf is not None:
                f = cf[(cf["company"] == co) & (cf["state"] == stt)].set_index("month")
                fig = go.Figure()
                if "lo90" in f:
                    fig.add_trace(go.Scatter(x=list(f.index) + list(f.index[::-1]),
                                             y=list(f["hi90"] * hc_co / 1e6) + list(f["lo90"][::-1] * hc_co / 1e6),
                                             fill="toself", fillcolor="rgba(42,120,214,0.15)",
                                             line=dict(width=0), name="90% interval", hoverinfo="skip"))
                for s_, dash in (("cold", "dash"), ("normal", "solid"), ("warm", "dash")):
                    fig.add_trace(go.Scatter(x=f.index, y=f[s_] * hc_co / 1e6, name=f"{s_.title()} weather",
                                             line=dict(color=SCENARIO_COLORS[s_], dash=dash,
                                                       width=2.5 if s_ == "normal" else 1.8)))
                fig = style(fig, "12-month demand forecast", "MMDth per month", 420)
                st.plotly_chart(fig, width="stretch")
        with d2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist.index, y=hist["res_price_per_therm"], name="Residential",
                                     mode="lines+markers", line=dict(color=SERIES[0], width=2)))
            fig.add_trace(go.Scatter(x=hist.index, y=hist["com_price_per_therm"], name="Commercial",
                                     mode="lines+markers", line=dict(color=SERIES[1], width=2)))
            hh = D["hh_therm"]
            if hh is not None:
                hy = hh["henry_hub_therm"].groupby(hh.index.year).mean().reindex(hist.index)
                fig.add_trace(go.Scatter(x=hy.index, y=hy, name="Henry Hub (wholesale)",
                                         line=dict(color=NEUTRAL, dash="dot", width=2)))
            fig = style(fig, "Average price per therm", "$/therm", 420)
            st.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Bar(x=hist.index, y=hist["citygate_sales_volume"] / 1e6,
                             name="Supply: bought for sales customers", marker=dict(color=SERIES[0])))
        fig.add_trace(go.Bar(x=hist.index, y=hist["citygate_transport_volume"] / 1e6,
                             name="Supply: delivered for choice customers", marker=dict(color=SERIES[2])))
        fig.add_trace(go.Bar(x=hist.index, y=hist["lng_withdrawals"] / 1e6, name="Supply: LNG withdrawals",
                             marker=dict(color=SERIES[3])))
        fig.add_trace(go.Scatter(x=hist.index, y=hist["ldc_volume_mcf"] / 1e6, name="Demand: deliveries",
                                 mode="lines+markers", line=dict(color=INK, width=2.5)))
        fig.update_layout(barmode="stack")
        st.plotly_chart(style(fig, "Annual supply vs. customer deliveries", "MMDth per year", 420),
                        width="stretch")

        tf = D["tariff"]
        if stt == "MA" and tf is not None and co in TARIFF_NAME:
            t = tf[(tf["company"].isin(TARIFF_NAME[co])) & (tf["category"] == "Residential heating")]
            if len(t):
                t = t.groupby("month")[["gaf_therm", "ldaf_therm"]].mean().iloc[-48:]
                fig = go.Figure()
                fig.add_trace(go.Bar(x=t.index, y=t["gaf_therm"], name="GAF (supply)",
                                     marker=dict(color=SERIES[0])))
                fig.add_trace(go.Bar(x=t.index, y=t["ldaf_therm"], name="LDAF (delivery adjustments)",
                                     marker=dict(color=SERIES[1])))
                fig.update_layout(barmode="relative", bargap=0.15)
                st.plotly_chart(style(fig, "Residential heating GAF + LDAF in force each month (DPU)",
                                      "$/therm", 400), width="stretch")
                st.caption("Full breakdown by rate class in the **Price per therm (GAF/LDAF)** tab.")

# ------------------------------------------------------------------ MA companies outlook

with tab_ma:
    sd, pf, gf, ca = D["ma_sd"], D["ma_price_fc"], D["ma_gaf_fit"], D["co_annual"]
    if sd is None or pf is None:
        st.info("This tab appears after `python -m src.ma_companies` (run by the pipeline and the daily updates).")
    else:
        sd = sd.copy()
        sd["name"] = sd["company"].map(MA_SHORT).fillna(sd["company"])
        # volumes in dekatherms: MMcf x the company's reported Btu/cf = Dth; held here in MDth so
        # that "/ 1000" below gives MMDth
        HC = dict(zip(D["ma_hc"]["company"], D["ma_hc"]["btu_per_cf"])) if D["ma_hc"] is not None else {}
        hc_ma = HC.get("MA", 1030.0)
        k_sd = sd["company"].map(HC).fillna(hc_ma) / 1000
        vol_cols = [c_ for c_ in sd.columns if c_ in ("normal", "cold", "warm", "lo90", "hi90") or c_.startswith("supply_")
                    and c_ != "supply_ratio"]
        sd[vol_cols] = sd[vol_cols].mul(k_sd, axis=0)
        order = sd.groupby("name")["normal"].sum().sort_values(ascending=False).index.tolist()
        col_of = {MA_SHORT.get(c_, c_): CO_COLOR.get(c_, NEUTRAL) for c_ in sd["company"].unique()}
        win = sd[sd["month"].dt.month.isin(WINTER_M)]
        st.markdown("#### Massachusetts gas utilities: 12-month demand, price and supply outlook")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{HS}, Normal Year, all MA utilities", f"{win['normal'].sum() / 1000:,.1f} MMDth",
                  f"{(win['cold'].sum() / win['normal'].sum() - 1) * 100:+.1f}% in a Cold Year", delta_color="off")
        big = win.groupby("name")["normal"].sum().sort_values(ascending=False)
        c2.metric("Largest utility", big.index[0].split(" (")[0], f"{big.iloc[0] / big.sum():.0%} of Heating Season demand", delta_color="off")
        nxt = pf[pf["source"] == "forecast"]
        if len(nxt):
            ps = nxt[nxt["season"] == nxt["season"].iloc[-1]]
            _k, _y = ps["season"].iloc[0].split("-")
            _per = (f"Peak Period {_y}/{str(int(_y) + 1)[-2:]}" if _k == "peak" else f"Off-Peak Period {_y}")
            c3.metric(f"Forecast GAF, {_per}", f"${ps['gaf_therm'].mean():.2f}/therm",
                      "average of MA utilities, residential heating", delta_color="off")
        c4.metric(f"Supply needed, {HS.split(' (')[0]}", f"{win['supply_normal'].sum() / 1000:,.1f} MMDth",
                  "incl. losses and gas for others", delta_color="off")

        # ---------------- (1a) demand forecast by company ----------------
        st.markdown("### Demand forecast by company")
        scen = st.radio("Weather", ["Normal Year", "Cold Year (90th pct. HDD)", "Warm Year (10th pct. HDD)"], horizontal=True, key="ma_scen")
        sc_col = {"Normal Year": "normal", "Cold Year (90th pct. HDD)": "cold", "Warm Year (10th pct. HDD)": "warm"}[scen]
        fig = go.Figure()
        for n in order[::-1]:
            g = sd[sd["name"] == n]
            fig.add_trace(go.Bar(x=g["month"], y=g[sc_col] / 1000, name=n, marker=dict(color=col_of[n]),
                                 hovertemplate=n + ": %{y:,.2f} MMDth<extra></extra>"))
        fig.update_layout(barmode="stack", legend=dict(traceorder="reversed"))
        st.plotly_chart(style(fig, f"Monthly utility demand by company, {scen}", "MMDth per month", 480),
                        width="stretch")
        tbl = (win.groupby("name")[["normal", "cold", "warm"]].sum() / 1000).reindex(order)
        tbl["Share of MA"] = tbl["normal"] / tbl["normal"].sum()
        tbl.columns = ["Heating Season, Normal Year (MMDth)", "Heating Season, Cold Year (MMDth)", "Heating Season, Warm Year (MMDth)",
                       "Share of MA"]
        tbl.index.name = "Company"
        st.dataframe(tbl.style.format({"Share of MA": "{:.1%}"} | {c: "{:,.2f}" for c in tbl.columns[:3]}),
                     width="stretch")
        st.caption("The Massachusetts utility-load forecast (Demand forecast tab) split by each company's share "
                   "of state deliveries over its latest three EIA-176 years. Heating Season = November-March. " + UNITS_NOTE + " "
                   f"Forecast months start where EIA's monthly data ends ({sd['month'].min():%b %Y}).")

        # ---------------- (1a') check against the companies' own Forecast and Supply Plans ----------------
        fsp = D["ma_fsp"]
        if fsp is not None:
            st.markdown(f"##### Check against each company's Forecast and Supply Plan (DPU File Room), {HS}, Normal Year")
            win_all = sd[sd["month"].dt.month.isin([11, 12, 1, 2, 3])].groupby("company")["normal"].sum() * 1000  # Dth
            chk = fsp.copy()
            chk["app"] = chk["company"].map(win_all)
            chk["diff"] = chk["app"] / chk["fsp_heating_season_2026_27_dth"] - 1
            chk["Company"] = chk["company"].map(MA_SHORT).fillna(chk["company"])
            chk["Source"] = chk["docket"] + ", " + chk["table"] + " (filed " + chk["filed"].astype(str) + ")"
            view = chk.set_index("Company")[["Source", "measure", "includes_capacity_exempt", "fsp_heating_season_2026_27_dth",
                                             "app", "diff"]]
            view.columns = ["F&SP source", "F&SP measure", "Incl. capacity-exempt", "F&SP (Dth)",
                            "This app: customer deliveries (Dth)", "App vs. F&SP"]
            st.dataframe(view.style.format({"F&SP (Dth)": "{:,.0f}", "This app: customer deliveries (Dth)": "{:,.0f}",
                                            "App vs. F&SP": "{:+.1%}"}), width="stretch")
            st.caption(
                "The F&SPs report city-gate sendout or planning load for firm customers, including company use and "
                "unaccounted-for gas; planning load also leaves out capacity-exempt transportation. This app's figures "
                "are burner-tip customer deliveries from EIA-176, including all transportation customers and, where a "
                "utility reports them there, interruptible/non-firm volumes, without losses. So a few percent either way "
                "is definitional. Berkshire's large gap is not: about 46% of its EIA-176 deliveries are industrial, much "
                "of it non-firm, which its F&SP excludes, and a flat industrial load also makes its true Heating Season "
                "share smaller than the statewide shape used here. Forecasts were filed between 2023 and 2026, so they "
                "rest on different base years. Unitil (Fitchburg) and the municipal utilities are not shown.")

        # ---------------- (1a'') demand by customer type, from the F&SPs ----------------
        seg = D["ma_seg"]
        if seg is not None:
            st.markdown("### Demand by customer type: the companies' Forecast and Supply Plans")
            ct = st.selectbox("Customer type", [CTYPE_ALL] + CTYPES, key="ma_ctype",
                              help="Customer classes as the companies file them in DPU Tables G-1 to G-5")
            rows = fsp_rows(seg, None, ct)
            st.plotly_chart(fsp_mix_chart(rows, f"{ct}: Heating Season 2026/27 (Nov–Mar), Normal Year, by company"),
                            width="stretch")
            with st.expander("Filed figures by company and customer type"):
                st.dataframe(fsp_class_table(rows).style.format(FSP_FMT, na_rep="–"), width="stretch",
                             hide_index=True)
            st.caption((CTYPE_HELP[ct] + ". " if ct in CTYPE_HELP else "") + FSP_NOTE + " Berkshire's negative "
                       "Heating Season company use and unaccounted-for gas is as filed. Unitil (Fitchburg) and the "
                       "municipal utilities are not shown.")

        # ---------------- (1b) price forecast by company ----------------
        st.markdown("### Price forecast by company: what makes up the price per therm")
        pf = pf.copy()
        pf["name"] = pf["company"].map(MA_SHORT).fillna(pf["company"])
        p_order = [o for o in order if o in set(pf["name"])] + sorted(set(pf["name"]) - set(order))
        # one row per company and season: averages over the season's months in the horizon
        ss = (pf.groupby(["name", "season"], as_index=False)
              .agg(month0=("month", "min"), month1=("month", "max"), hh=("henry_hub_therm", "mean"),
                   gaf=("gaf_therm", "mean"), lo=("gaf_lo90", "mean"), hi=("gaf_hi90", "mean"),
                   ldaf=("ldaf_therm", "mean"), src=("source", "first")))
        ss["total"] = ss["gaf"] + ss["ldaf"]
        seasons = ss.drop_duplicates("season").sort_values("month0")
        def _slabel(r_):
            kind, yr = r_["season"].split("-")
            yr = int(yr)
            tag = "filed" if r_["src"] != "forecast" else "forecast"
            return (f"Peak Period {yr}/{str(yr + 1)[-2:]} (Nov–Apr, {tag})" if kind == "peak"
                    else f"Off-Peak Period {yr} (May–Oct, {tag})")
        seasons["label"] = seasons.apply(_slabel, axis=1)
        lab_of = dict(zip(seasons["season"], seasons["label"]))
        ss["label"] = ss["season"].map(lab_of)

        per = st.radio("Season", seasons["label"].tolist(), horizontal=True, key="ma_season")
        sel = ss[ss["label"] == per].copy()
        # GAF split into wholesale gas and the rest; if a GAF is below Henry Hub (summer credits), the grey part is
        # the whole GAF so the bar still ends at the total
        sel["hh_part"] = sel[["hh", "gaf"]].min(axis=1)
        sel["above_hh"] = (sel["gaf"] - sel["hh"]).clip(lower=0)
        sel = sel.sort_values("total")
        is_fc = sel["src"].eq("forecast").any()
        fig = go.Figure()
        fig.add_trace(go.Bar(y=sel["name"], x=sel["hh_part"], orientation="h", name="Wholesale gas (Henry Hub)",
                             marker=dict(color=NEUTRAL), customdata=sel["hh"],
                             hovertemplate="%{y}: $%{x:.3f}/therm (Henry Hub $%{customdata:.3f})<extra>Wholesale gas</extra>"))
        fig.add_trace(go.Bar(y=sel["name"], x=sel["above_hh"], orientation="h",
                             name="Rest of GAF: pipeline, storage, New England premium, reconciliation",
                             marker=dict(color=SERIES[0]),
                             hovertemplate="%{y}: $%{x:+.3f}/therm<extra>GAF minus Henry Hub</extra>"))
        fig.add_trace(go.Bar(y=sel["name"], x=sel["ldaf"], orientation="h", name="LDAF: distribution programs",
                             marker=dict(color=SERIES[1]),
                             hovertemplate="%{y}: $%{x:.3f}/therm<extra>LDAF</extra>"))
        fig.add_trace(go.Scatter(
            y=sel["name"], x=sel["total"], mode="markers+text", name="Total (GAF + LDAF)",
            marker=dict(color=INK, size=9, symbol="line-ns-open", line=dict(width=2)),
            text=[f"  ${t:.2f}" for t in sel["total"]], textposition="middle right",
            textfont=dict(color=INK, size=12),
            error_x=dict(type="data", symmetric=False, array=(sel["hi"] - sel["gaf"]).fillna(0),
                         arrayminus=(sel["gaf"] - sel["lo"]).fillna(0), color=INK_2, thickness=1.2, width=5)
            if is_fc else None,
            hovertemplate="%{y}: $%{x:.3f}/therm<extra>Total</extra>"))
        fig.update_layout(barmode="relative", hovermode="closest", bargap=0.35)
        fig = style(fig, f"Residential heating price per therm, {per}", "", 70 + 46 * len(sel) + 90)
        fig.update_xaxes(title="$/therm", showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=INK_2,
                         range=[0, float((sel["hi"].fillna(sel["gaf"]) + sel["ldaf"]).max()) * 1.18])
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Each bar adds up to the per-therm charge a residential heating customer pays on top of base distribution "
            "rates. Grey is the national wholesale price of the gas itself (Henry Hub, the season's NYMEX futures "
            "average for forecast seasons); blue is everything else recovered through the GAF: interstate pipeline "
            "and storage capacity, the New England price premium in winter, and reconciliation of past over- or "
            "under-collection; orange is the LDAF (energy efficiency, pipe replacement and other programs, held at "
            "today's value). Where a GAF is below Henry Hub (Off-Peak Period credits), grey shows the whole GAF and there is no "
            "blue. " + ("For forecast seasons the whisker is the 90% range of the GAF forecast."
                                  if is_fc else "Filed values from DPU."))

        # this season vs. the next ones, one row per company
        st.markdown("##### How each company's price moves over the next three seasons")
        wide = ss.pivot_table(index="name", columns="label", values="total").reindex(columns=seasons["label"])
        wide = wide.reindex(wide.iloc[:, 0].sort_values().index)
        fig = go.Figure()
        for nm_ in wide.index:
            fig.add_trace(go.Scatter(x=wide.loc[nm_].values, y=[nm_] * wide.shape[1], mode="lines",
                                     line=dict(color=GRID, width=3), showlegend=False, hoverinfo="skip"))
        marks = [("circle", INK), ("circle-open", SERIES[0]), ("diamond", SERIES[1])]
        for j, col_ in enumerate(wide.columns):
            sym, colr = marks[j % len(marks)]
            fig.add_trace(go.Scatter(x=wide[col_], y=wide.index, mode="markers", name=col_,
                                     marker=dict(symbol=sym, size=12, color=colr, line=dict(width=2, color=colr)),
                                     hovertemplate="%{y}: $%{x:.2f}/therm<extra>" + col_ + "</extra>"))
        fig.update_layout(hovermode="closest")
        fig = style(fig, "Total GAF + LDAF by season", "", 70 + 42 * len(wide) + 90)
        fig.update_xaxes(title="$/therm", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")
        first_lab, *rest = list(wide.columns)
        if rest:
            chg = (wide[rest[-1]] - wide[first_lab]).dropna()
            st.caption(f"Off-Peak Period prices drop because pipeline and storage costs are recovered mostly in the Peak Period. "
                       f"From {first_lab.split(' (')[0]} to {rest[-1].split(' (')[0]}, the total changes by "
                       f"{chg.min():+.2f} to {chg.max():+.2f} $/therm across companies, driven by the NYMEX futures "
                       "for that Peak Period.")

        # forecast accuracy, against two simple benchmarks
        if gf is not None and "holdout_mae_last_year" in gf:
            st.markdown("##### How accurate is the GAF forecast?")
            acc = gf.assign(name=gf["company"].map(MA_SHORT).fillna(gf["company"])).set_index("name")
            acc = acc.sort_values("holdout_mae")
            fig = go.Figure()
            for nm_ in acc.index:
                xs = acc.loc[nm_, ["holdout_mae", "holdout_mae_hh_spread", "holdout_mae_last_year"]].to_numpy() * 100
                fig.add_trace(go.Scatter(x=[xs.min(), xs.max()], y=[nm_, nm_], mode="lines",
                                         line=dict(color=GRID, width=3), showlegend=False, hoverinfo="skip"))
            for col_, lab_, sym, colr in (("holdout_mae", "This model", "circle", SERIES[0]),
                                          ("holdout_mae_hh_spread", "Henry Hub + usual spread", "diamond-open", INK_2),
                                          ("holdout_mae_last_year", "Same season last year", "x-thin-open", SERIES[1])):
                fig.add_trace(go.Scatter(x=acc[col_] * 100, y=acc.index, mode="markers", name=lab_,
                                         marker=dict(symbol=sym, size=12 if sym != "circle" else 13, color=colr,
                                                     line=dict(width=2, color=colr)),
                                         hovertemplate="%{y}: %{x:.1f}¢/therm<extra>" + lab_ + "</extra>"))
            fig.update_layout(hovermode="closest")
            fig = style(fig, "Average miss on the last four seasons (smaller is better)", "", 70 + 40 * len(acc) + 90)
            fig.update_xaxes(title="¢ per therm", showgrid=True, gridcolor=GRID, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, width="stretch")
            beat_ly = int((acc["holdout_mae"] < acc["holdout_mae_last_year"]).sum())
            beat_sp = int((acc["holdout_mae"] < acc["holdout_mae_hh_spread"]).sum())
            m_, sp_, ly_ = (acc[c].mean() * 100 for c in ("holdout_mae", "holdout_mae_hh_spread", "holdout_mae_last_year"))
            st.caption(
                f"Tested on the {acc['holdout_seasons'].iloc[0].replace('offpeak-', 'Off-Peak Period ').replace('peak-', 'Peak Period ')} GAFs, "
                f"with the model refit without them. Average miss: this model {m_:.1f}¢, Henry Hub + the company's usual "
                f"seasonal spread {sp_:.1f}¢, same season last year {ly_:.1f}¢ "
                f"(about {m_ / acc['holdout_avg_gaf'].mean():.0f}% of an average GAF). The model beats last year's GAF for "
                f"{beat_ly} of {len(acc)} companies. It also beats the Henry Hub + spread rule for {beat_sp} of {len(acc)}, "
                f"but by only {sp_ - m_:.1f}¢ on average, so it is about as good as a fixed seasonal markup over Henry "
                "Hub. Most of the error is the 2025/26 Peak Period GAF, which for most companies came in above the "
                "forecast: winter New England premiums and reconciliations of past under-collection are not in the "
                "model. Four seasons is a small test.")
            gfit = acc[["b_hh", "a_peak", "a_offpeak", "r2", "seasons"]].copy()
            gfit.columns = ["GAF per $1 of Henry Hub", "Peak adder $/therm", "Off-peak adder $/therm", "R² (in sample)",
                            "Seasons fitted"]
            with st.expander("How the GAF forecast is made"):
                st.markdown(
                    "Months covered by a GAF the DPU has approved use the filed value (it stays in force to the end "
                    "of its season unless revised). Later seasons come from a per-company regression of each "
                    "season's average residential-heating GAF on that season's average Henry Hub price, with "
                    "separate peak (Nov-Apr) and off-peak (May-Oct) adders, fitted on seasons since 2015 and driven "
                    "by today's NYMEX futures. The 90% range comes from the regression's residuals.")
                st.dataframe(gfit.style.format({"GAF per $1 of Henry Hub": "{:.2f}", "Peak adder $/therm": "{:+.3f}",
                                                "Off-peak adder $/therm": "{:+.3f}", "R² (in sample)": "{:.2f}"}),
                             width="stretch")
        st.caption("Residential heating rates (R-3 and equivalents), DPU filings. Base distribution rates and customer "
                   "charges (set in rate cases) are not included. Municipal utilities do not file GAFs with the DPU. "
                   "Colonial Gas is National Grid's other Massachusetts division: it has its own GAF and LDAF, while "
                   "EIA reports its volumes within Boston Gas.")

        # ---------------- (2) supply and demand by company ----------------
        st.markdown("### Supply and demand by company")
        if ca is not None:
            hist = ca[(ca["state"] == "MA") & (ca["year"] >= 2011)].copy()   # 2010 filings lack the supply items
            # Mcf x (Btu/cf / 1000) = Dth; each year's own reported heat content, else the company average
            k_h = (hist["heat_content_btu_cf"].where(hist["heat_content_btu_cf"].between(950, 1150))
                   .fillna(hist["company"].map(HC)).fillna(hc_ma) / 1000)
            hcols = ["citygate_sales_volume", "citygate_transport_volume", "lng_withdrawals", "ldc_volume_mcf"]
            hist[hcols] = hist[hcols].mul(k_h, axis=0)
            hist["name"] = hist["company"].map(MA_SHORT).fillna(hist["company"])
            fc_year = sd.groupby("name")[["normal", "supply_normal", "supply_normal_sales", "supply_normal_choice",
                                          "supply_normal_lng"]].sum()
            fc_lab = f"Next 12 mo ({sd['month'].min():%b %y}-{sd['month'].max():%b %y})"
            names_sd = [o for o in order if o in set(hist["name"])]
            ncol = 2
            from plotly.subplots import make_subplots
            nrow = -(-len(names_sd) // ncol)
            fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=names_sd, vertical_spacing=0.06,
                                horizontal_spacing=0.07)
            for i, n in enumerate(names_sd):
                r_, c_ = i // ncol + 1, i % ncol + 1
                h = hist[hist["name"] == n].sort_values("year")
                x = [str(y) for y in h["year"]] + [fc_lab]
                f = fc_year.loc[n] if n in fc_year.index else None
                parts = [("citygate_sales_volume", "supply_normal_sales", "Supply: bought for sales customers", SERIES[0]),
                         ("citygate_transport_volume", "supply_normal_choice", "Supply: delivered for choice customers", SERIES[2]),
                         ("lng_withdrawals", "supply_normal_lng", "Supply: LNG", SERIES[3])]
                for hc, fcol, lab, colr in parts:
                    y = list(h[hc].fillna(0) / 1e6) + ([f[fcol] / 1000] if f is not None else [None])
                    fig.add_trace(go.Bar(x=x, y=y, name=lab, marker=dict(color=colr,
                                         opacity=[1.0] * len(h) + [0.45]), legendgroup=lab, showlegend=(i == 0),
                                         hovertemplate=lab + ": %{y:,.2f} MMDth<extra></extra>"), row=r_, col=c_)
                yd = list(h["ldc_volume_mcf"] / 1e6) + ([f["normal"] / 1000] if f is not None else [None])
                fig.add_trace(go.Scatter(x=x, y=yd, name="Demand: customer deliveries", mode="lines+markers",
                                         line=dict(color=INK, width=2), marker=dict(size=6),
                                         legendgroup="dem", showlegend=(i == 0),
                                         hovertemplate="Deliveries: %{y:,.2f} MMDth<extra></extra>"), row=r_, col=c_)
            fig.update_layout(barmode="stack", hovermode="closest")
            fig.update_annotations(font=dict(size=13, color=INK))
            fig.update_xaxes(type="category", tickangle=-45, tickfont=dict(size=9))
            fig = style(fig, "Annual supply vs. customer deliveries by company (EIA-176), MMDth, with the "
                             "12-month forecast (faded bar)", "", 260 * nrow + 120)
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(title="")
            st.plotly_chart(fig, width="stretch")
            st.caption("Bars = gas each utility received (bought at the citygate for its own sales customers, "
                       "delivered for customers who buy from marketers, and LNG from storage); line = deliveries "
                       "to residential, commercial and industrial customers. Supply exceeds deliveries by "
                       "losses, company use and gas carried for others (e.g. power plants on NSTAR's system). "
                       "The last bar is the forecast: demand under normal weather and the supply needed at the "
                       f"company's {int(hist['year'].max()) - 2}-{int(hist['year'].max())} supply/delivery ratio and mix.")

        pick = st.selectbox("Monthly supply and demand for", order, key="ma_pick_sd")
        g = sd[sd["name"] == pick].sort_values("month")
        fig = go.Figure()
        for fcol, lab, colr in (("supply_normal_sales", "Supply: bought for sales customers", SERIES[0]),
                                ("supply_normal_choice", "Supply: delivered for choice customers", SERIES[2]),
                                ("supply_normal_lng", "Supply: LNG", SERIES[3])):
            fig.add_trace(go.Bar(x=g["month"], y=g[fcol] / 1000, name=lab, marker=dict(color=colr),
                                 hovertemplate=lab + ": %{y:,.2f} MMDth<extra></extra>"))
        if "lo90" in g:
            fig.add_trace(go.Scatter(x=list(g["month"]) + list(g["month"][::-1]),
                                     y=list(g["hi90"] / 1000) + list(g["lo90"][::-1] / 1000), fill="toself",
                                     fillcolor="rgba(20,20,20,0.08)", line=dict(width=0), name="Demand 90% range",
                                     hoverinfo="skip"))
        for s_, dash in (("cold", "dash"), ("normal", "solid"), ("warm", "dot")):
            fig.add_trace(go.Scatter(x=g["month"], y=g[s_] / 1000, name=f"Demand, {s_} weather",
                                     line=dict(color=SCENARIO_COLORS[s_] if s_ != "normal" else INK, dash=dash,
                                               width=2.5 if s_ == "normal" else 1.8)))
        fig.update_layout(barmode="stack")
        st.plotly_chart(style(fig, f"{pick}: monthly supply needed vs. demand, next 12 months", "MMDth per month", 440),
                        width="stretch")

# ------------------------------------------------------------------ MA tariffs
with tab_t:
    tf, hh = D["tariff"], D["hh_therm"]
    if tf is None:
        st.info("Run `python -m src.tariffs` to download the DPU GAF/LDAF files.")
    else:
        cats = [c for c in ["Residential heating", "Residential non-heating", "Small C&I",
                            "Medium C&I", "Large C&I"] if c in set(tf["category"])]
        cat = st.selectbox("Rate category", cats)
        t = tf[tf["category"] == cat]
        latest_m = t["month"].max()
        cur = t[t["month"] == latest_m].dropna(subset=["gaf_therm"]).sort_values("total_therm")
        hh_now = hh["henry_hub_therm"].dropna()
        st.markdown(f"**Rates in effect {latest_m:%B %Y}** · {cat} · $/therm")
        rev = pd.to_datetime(cur["effective"]).max()
        season = "Peak/winter" if rev.month in (11, 12, 1, 2, 3, 4) else "Off-peak/summer"
        st.caption(f"Latest DPU revision: effective {rev:%B %-d, %Y} ({season} season). Checked against the "
                   "[DPU rates page](https://www.mass.gov/info-details/information-on-gas-supply-and-delivery-charges) "
                   "twice each weekday; new revisions appear here automatically.")
        tbl = cur.set_index("company")[["gaf_therm", "ldaf_therm", "total_therm"]]
        tbl.columns = ["GAF (supply)", "LDAF (delivery adjustments)", "GAF + LDAF"]
        st.dataframe(tbl.style.format("{:.4f}"), width="stretch")
        if len(hh_now):
            st.caption(f"Henry Hub, {hh_now.index[-1]:%B %Y} average: ${hh_now.iloc[-1]:.3f}/therm. "
                       "GAF and LDAF are per-therm adjustments only; customer charges and base "
                       "distribution rates (set in each company's rate case) are billed on top.")

        companies = sorted(cur["company"])
        co = st.selectbox("Company", companies,
                          index=companies.index("National Grid – Boston Gas")
                          if "National Grid – Boston Gas" in companies else 0)
        months = st.slider("Months shown", 12, 120, 48, step=12)
        tc = t[t["company"] == co].set_index("month").iloc[-months:]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=tc.index, y=tc["gaf_therm"], name="GAF (supply)",
                             marker=dict(color=SERIES[0])))
        fig.add_trace(go.Bar(x=tc.index, y=tc["ldaf_therm"], name="LDAF (delivery adjustments)",
                             marker=dict(color=SERIES[1])))
        h = hh["henry_hub_therm"].reindex(tc.index)
        fig.add_trace(go.Scatter(x=h.index, y=h, name="Henry Hub (wholesale)",
                                 line=dict(color=INK, width=2)))
        fig.update_layout(barmode="relative", bargap=0.15)
        st.plotly_chart(style(fig, f"{co}: price per therm by component · {cat}", "$/therm", 440),
                        width="stretch")
        st.caption("Bars stack GAF and LDAF in force each month (a negative LDAF is a credit). "
                   "The line is the wholesale Henry Hub price for comparison.")

        recent = t[t["month"] > latest_m - pd.DateOffset(years=months // 12)]
        active = recent.groupby("company")["gaf_therm"].count()
        active = active[active > 0].index
        fig = go.Figure()
        for i, c in enumerate(sorted(active)):
            d = recent[recent["company"] == c]
            fig.add_trace(go.Scatter(x=d["month"], y=d["gaf_therm"], name=c, line_shape="hv",
                                     line=dict(color=SERIES[i % len(SERIES)], width=1.8)))
        h = hh["henry_hub_therm"].loc[recent["month"].min():]
        fig.add_trace(go.Scatter(x=h.index, y=h, name="Henry Hub", line=dict(color=NEUTRAL, width=2,
                                                                                  dash="dot")))
        st.plotly_chart(style(fig, f"GAF by company vs. Henry Hub · {cat}", "$/therm", 460),
                        width="stretch")
        prem = (recent.groupby("company")["gaf_therm"].mean()
                - hh["henry_hub_therm"].loc[recent["month"].min():].mean())
        st.caption(f"Average GAF premium over Henry Hub in this window: "
                   f"{prem.min():.2f}–{prem.max():.2f} $/therm across companies. The premium covers "
                   "pipeline capacity into New England, storage, LNG peaking supply and prior-period "
                   "reconciliations. Source: Massachusetts DPU.")

with tab_p:
    lat = D["latest"]
    if D["po"] is not None:
        st.subheader("Where the Henry Hub price is headed")
        ahead = st.radio("Look ahead", ["Next 12 months", "Next 24 months"], horizontal=True, key="po_ahead")
        st.plotly_chart(price_outlook_chart(D["po"], 12 if ahead.startswith("Next 12") else 24), width="stretch")
        po = D["po"]
        fa = f", as of {pd.Timestamp(po['futures_as_of']):%b %-d}" if po["futures_as_of"] else ""
        st.caption(f"**Black:** Henry Hub spot price, actual weekly average. It stops at {po['last_date']:%b %-d, %Y}, "
                   f"the latest published week; after that only forecasts exist. **Blue dashed:** the {po['model']} "
                   f"model's forecast of the spot price 1 and 4 weeks ahead, with the range that held "
                   f"{po['level']:.0%} of the time in its backtest. **Green:** NYMEX Henry Hub futures; the solid "
                   f"part is the front-month contract over the past year, the dotted part is today's price for "
                   f"each future delivery month{fa}, i.e. the market's forecast.")
        st.divider()
    st.subheader("Forecast track record")
    h_choice = st.radio("Horizon", ["1 week", "4 weeks"], horizontal=True, index=1)
    h = 1 if h_choice.startswith("1") else 4
    ps = D["ps1"] if h == 1 else D["ps4"]
    wf = D["wf1"] if h == 1 else D["wf4"]
    challengers = ps.drop(index=["Random walk", MARKET], errors="ignore")
    best_p = challengers["RMSE log-return"].idxmin()

    cur = lat[(lat["h"] == h) & (lat["model"] == best_p)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Henry Hub, week ending {cur['as_of']:%b %d, %Y}", f"${cur['price_now']:.2f}")
    c2.metric(f"{h}-week forecast · {best_p}", f"${cur['price_fcst']:.2f}",
              f"{(cur['price_fcst']/cur['price_now']-1)*100:+.1f}%")
    p_ = ps.at[best_p, "DM p-value"]
    rel = ps.at[best_p, "RMSE vs RW %"]
    if rel < 0 and p_ < 0.05:
        verdict = f"beats random walk (p={p_:.3f})"
    elif rel < 0:
        verdict = f"edge not significant (p={p_:.2f})"
    else:
        verdict = "random walk is better"
    c3.metric("RMSE vs. random walk (lower is better)", f"{rel:+.1f}%", verdict,
              delta_color="off")
    if MARKET in ps.index:
        vs_mkt = (ps.at[best_p, "RMSE log-return"] / ps.at[MARKET, "RMSE log-return"] - 1) * 100
        vm = D["vm1"] if h == 1 else D["vm4"]
        pm_ = float(vm.at[best_p, "DM p-value"]) if vm is not None and best_p in vm.index else float("nan")
        if np.isnan(pm_):
            mv = "beats the market" if vs_mkt < 0 else "market is better"
        elif pm_ < 0.05:
            mv = f"{'beats the market' if vs_mkt < 0 else 'market is better'} (p={pm_:.3f})"
        else:
            mv = f"difference not significant (p={pm_:.2f})"
        c4.metric("RMSE vs. NYMEX futures (lower is better)", f"{vs_mkt:+.1f}%", mv,
                  delta_color="off",
                  help="The futures market's forecast: the front-month NYMEX price at the end of each week, "
                       "scored on the same weeks as the models.")

    # Plot every forecast at the week it was FOR (made h weeks earlier), next to the price that week.
    shift = pd.Timedelta(weeks=h)
    g = wf[wf["model"] == best_p].set_index("date")
    rw = wf[wf["model"] == "Random walk"].set_index("date")
    mk = wf[wf["model"] == MARKET].set_index("date")
    view = st.radio("Period shown", ["Latest 12 months", "Full history (since 2020)"], horizontal=True,
                    key="fc_view")
    end = rw.index.max() + shift
    start = end - pd.DateOffset(months=12) if view.startswith("Latest") else rw.index.min() + shift
    win = lambda df: df[(df.index + shift >= start)]
    fig = go.Figure()
    recent = view.startswith("Latest")
    fig.add_trace(go.Scatter(x=win(rw).index + shift, y=win(rw)["price_actual"], name="Actual price (weekly avg.)",
                             mode="lines+markers" if recent else "lines",
                             line=dict(color=NEUTRAL, width=2 if recent else 1.5), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=win(g).index + shift, y=win(g)["price_fcst"],
                             name=f"{best_p} forecast, made {h} wk earlier",
                             mode="lines+markers" if recent else "lines",
                             line=dict(color=MODEL_COLORS.get(best_p, SERIES[0]), width=2 if recent else 1.5),
                             marker=dict(size=5)))
    if len(mk):
        fig.add_trace(go.Scatter(x=win(mk).index + shift, y=win(mk)["price_fcst"],
                                 name=f"NYMEX futures, {h} wk earlier (market)",
                                 line=dict(color=MODEL_COLORS.get(MARKET, INK_2), width=1.2, dash="dot"),
                                 visible="legendonly"))
    if recent:
        shown = add_events_detailed(fig, start, end)
        title = f"Henry Hub {h}-week-ahead forecasts vs. actual, {start:%b %Y}–{end:%b %Y}"
    else:
        shown = []
        add_events(fig, start)
        title = f"Henry Hub {h}-week-ahead forecasts vs. actual, since {start:%Y}"
    fig = style(fig, title, "$/MMBtu", 460 if recent else 400)
    if recent:
        fig.update_xaxes(dtick="M1", tickformat="%b<br>%Y", ticklabelmode="period",
                         showgrid=True, gridcolor=GRID, range=[start, end + pd.Timedelta(days=3)])
    fig.update_layout(margin=dict(t=70))
    st.plotly_chart(fig, width="stretch")
    note = (f"Each point is the week the forecast was for: the blue line is what the model predicted {h} "
            f"week{'s' if h > 1 else ''} earlier, the grey line is the Henry Hub spot price that week. "
            "Events are context only; they are not model inputs.")
    if shown:
        note += "  \n" + "  \n".join(f"**{lab}**: {config.EVENT_NOTES[lab]}" for lab in shown
                                         if lab in config.EVENT_NOTES)
    st.caption(note.replace("$", "\\$"))

    a, b = st.columns([1.2, 1])
    with a:
        st.subheader("Walk-forward scorecard")
        st.dataframe(ps.astype(float).map(lambda v: "–" if pd.isna(v) else f"{v:.3f}"), width="stretch")
        st.caption("Negative DM stat with p < 0.05 = statistically better than a random walk "
                   "(Diebold-Mariano, Newey-West variance, HLN correction). “NYMEX futures (market)” is the "
                   "front-month futures price used as a forecast: the bar a model has to clear to add value "
                   "over the market.")
    with b:
        imp = D["shap"].abs().mean().sort_values()
        fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h",
                               marker=dict(color=SERIES[0])))
        fig.update_layout(hovermode="closest")
        fig = style(fig, "What drives the 4-week model (mean |SHAP|)", "", 420)
        fig.update_xaxes(title="pts of 4-week % change", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")

    nx, strip, nm = D["nx_daily"], D["nx_strip"], D["nx_meta"]
    st.subheader("NYMEX Henry Hub futures (national benchmark)")
    st.markdown("Wholesale natural gas futures for delivery at **Henry Hub, Erath, Louisiana**, the U.S. "
                "pricing point. This is **not** a New England or utility price. Gas delivered into New England "
                "costs more (the Algonquin city-gate premium can reach several dollars per MMBtu on cold "
                "winter days), and each utility's GAF adds pipeline capacity, "
                "storage, LNG peaking and reconciliations on top. Use it as the market's view of the "
                "commodity cost; the Price per therm tab shows what each company actually charges.")
    if nx is None or strip is None:
        st.info("NYMEX futures appear after the next data refresh (Actions → “NYMEX daily update”).")
    else:
        asof = pd.Timestamp(nm.get("nymex_strip_as_of", strip["as_of"].max()))
        lag = len(pd.bdate_range(asof, pd.Timestamp.today().normalize())) - 1
        (st.warning if lag > 4 else st.caption)(
            f"Settlements as of {asof:%A, %B %d, %Y}" + (f" ({lag} business days old: the daily update may "
            "have failed; check the repository's Actions tab)" if lag > 4 else ", updated every weekday "
            "evening") + ". Source: CME NYMEX Henry Hub contracts via Yahoo Finance (daily close ≈ settlement).")
        a, b = st.columns([1.15, 1])
        with a:
            d2 = nx.loc[nx.index.max() - pd.DateOffset(years=2):]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d2.index, y=d2["henry_hub_spot"], name="Henry Hub spot (EIA)",
                                     line=dict(color=NEUTRAL, width=1.4), connectgaps=True))
            fig.add_trace(go.Scatter(x=d2.index, y=d2["nymex_front"], name="NYMEX front month",
                                     line=dict(color=SERIES[0], width=1.8)))
            st.plotly_chart(style(fig, "Henry Hub: front-month futures vs. spot, last 2 years", "$/MMBtu", 400),
                            width="stretch")
        with b:
            sx = strip.sort_values("contract")
            labels = pd.to_datetime(sx["contract"]).dt.strftime("%b '%y")    # "Nov '26", not a date
            fig = go.Figure()
            fig.add_trace(go.Bar(x=labels, y=sx["settle"], name=f"{asof:%b %d}",
                                 marker=dict(color=SERIES[0])))
            if sx["settle_prior"].notna().any():
                fig.add_trace(go.Scatter(x=labels, y=sx["settle_prior"], mode="lines+markers",
                                         name=f"{pd.Timestamp(sx['prior_as_of'].dropna().iloc[0]):%b %d}",
                                         line=dict(color=INK_2, width=1.5, dash="dot")))
            st.plotly_chart(style(fig, "Henry Hub futures price by delivery month", "$/MMBtu", 400),
                            width="stretch")
        prior = sx["prior_as_of"].dropna()
        prior = pd.Timestamp(prior.iloc[0]) if len(prior) else None
        change_col = (f"Change since {prior:%b %-d} ($/MMBtu)" if prior is not None
                      else "Change over the past week ($/MMBtu)")
        st.caption("Left: the nearest-to-expiry contract each day (it switches to the next month a day or "
                   "two before expiry, which can show as a step). Right: today's price for gas delivered in "
                   "each of the next 24 months, i.e. the market's price for locking in future supply"
                   + ("; the dotted line is the same prices a week earlier." if prior is not None else "."))
        tbl = pd.DataFrame({
            "Delivery month": pd.to_datetime(sx["contract"]).dt.strftime("%B %Y").values,
            "Henry Hub futures ($/MMBtu)": sx["settle"].values,
            "Henry Hub futures ($/therm)": sx["settle_therm"].values,
        }).set_index("Delivery month")
        fmt = {tbl.columns[0]: "{:.3f}", tbl.columns[1]: "{:.4f}"}
        if prior is not None:                    # week-on-week change, once a week of prices exists
            tbl[change_col] = sx["change"].values
            fmt[change_col] = "{:+.3f}"
        with st.expander("Henry Hub futures prices by delivery month (table)"):
            st.dataframe(tbl.style.format(fmt, na_rep=""), width="stretch")
            if prior is None:
                st.caption("A column with the change over the past week appears once a week of daily "
                           "prices has been collected.")
            st.caption("Delivery point: Henry Hub, Louisiana (national benchmark, not a New England or utility "
                       "price). 1 MMBtu = 10 therms. Prices are the daily close of each CME NYMEX Henry Hub "
                       "contract.")
            st.download_button("Download table (CSV)", tbl.to_csv().encode(),
                               file_name=f"henry_hub_futures_by_month_{asof:%Y%m%d}.csv")

    dfp = D["dfp"]
    s = dfp["storage_surplus_pct"].dropna().iloc[-260:]
    fig = go.Figure(go.Bar(x=s.index, y=s.values,
                           marker=dict(color=np.where(s.values >= 0, SERIES[0], SERIES[1]))))
    fig.update_layout(hovermode="closest")
    st.plotly_chart(style(fig, "Lower 48 storage vs. prior 5-year average (as known each week)", "%"),
                    width="stretch")

# ------------------------------------------------------------------ method
with tab_m:
    st.markdown(f"""
### Data
* **Demand:** EIA monthly Massachusetts gas deliveries (MMcf). The target is utility (LDC) load:
  residential + commercial + industrial. Power-plant burn is excluded because it follows electricity
  markets rather than heating weather.
* **Price:** EIA daily Henry Hub spot, averaged to weeks ending Friday.
* **NYMEX futures:** Henry Hub front-month and monthly contracts (CME NYMEX, via Yahoo Finance; EIA stopped
  publishing futures in April 2024). Updated every weekday after settlement; downloads are checked
  (plausible prices, expired contracts dropped, stale quotes rejected) and never overwrite good history.
  The front-month price is also scored as the market's forecast, the benchmark a model must beat.
* **Drivers:** EIA weekly working gas in storage (Lower 48), EIA monthly LNG exports.
* **Service territories:** gas company by city and town from MassGIS Public Utility Service Providers (January 2026;
  source: DPU, October 2025), on MassGIS municipal boundaries. Colonial Gas towns from DPU's National Grid town list.
* **Companies:** EIA Form 176 annual reports; each company's forecast splits the Massachusetts forecast by its share of
  deliveries.
* **MA price per therm:** GAF and LDAF by company and rate class from the Massachusetts DPU
  (current-rates page and historical workbook, 2008 onward). Ccf rates converted at 1.037 therms/Ccf.
* **Weather:** ERA5 daily max/min temperature via Open-Meteo. MA degree days weight Boston,
  Worcester and Springfield; the price model uses a five-city national proxy. HDD/CDD base 65°F.

### Demand models
Seasonal naive · HDD regression · SARIMAX (HDD/CDD exogenous) · Prophet (HDD/CDD regressors) ·
LightGBM · Hybrid (HDD regression + LightGBM on residuals). Expanding-window rolling-origin
backtest, 12-month horizon, run once with **normal weather** (15-year normals, realistic) and once with **actual
weather** (model skill only).

### Price models
Random walk · Ridge (momentum) · Ridge (fundamentals) · Ridge (all) · LightGBM. Target is the
log change in weekly average price 1 or 4 weeks ahead. Walk-forward, refit every 13 weeks.

### Leakage controls
* Storage lagged one week (published the Thursday after the report week).
* LNG exports used only after their ~2-month publication delay.
* Seasonal "normals" computed from prior years only.
* Models trained only on targets already realized at each refit date.
* These rules are covered by unit tests in `tests/`.

*Pipeline last run {m['run_at']}. Demand data through {m['demand_data_through']}; price data
through {m['price_data_through']}; NYMEX through {D['nx_meta'].get('nymex_front_through', 'n/a')}.*
""")
