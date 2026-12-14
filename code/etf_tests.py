"""
ECON4200 Group 4 - ETF verdict tests (v3)
=========================================
Put this file in the SAME folder as btc_ndx_model.py (v3) and run:
    python etf_tests.py --data ECON4200_G4_clean_data.xlsx                (~12 min, T8 is ~10 of them)
    python etf_tests.py --data ECON4200_G4_clean_data.xlsx --fast         (fewer simulations, ~3 min)
    python etf_tests.py --data ECON4200_G4_clean_data.xlsx --skip-sim     (everything except T8)
Outputs: ./output/etf_tests/  (CSV tables, PNG chart, etf_tests_summary.txt)

Why this file exists
--------------------
The jump tests in btc_ndx_model.py run on very sticky series (DCC correlation, rolling
spillover), so their p-values are too small. They stay in the model as DESCRIPTION.
The verdict on "did the ETF change the link?" comes from the tests below, which use
daily returns (not sticky) or bootstrap intervals, and are checked on artificial data.

  T1  VERDICT: return beta + return correlation, before vs after 11 Jan 2024
        - HEADLINE = +HIKE: 'before' = pre-ETF days outside the 2022-23 hiking cycle   (v3)
        - beyond the pre-trend: segmented regression ON BETA, run on returns             (v3)
        - calibration on fake data (false alarms + power, incl. the theory's +0.06)      (v3)
        - placebo-date scan: is 11 Jan 2024 special among ~230 fake dates?
        - stress vs calm days (VIX above / below its pre-ETF median)
  T2  DIRECTION: lag-only spillover + Granger, BEFORE (all / ex-hike) and AFTER, 18 versions each
  T3  CONNECTEDNESS: did standard (same-day) spillover rise? bootstrap 95% interval,
        and is the rise already there in 2024, before the 2025 macro shocks?
        (v3: residual block bootstrap through the fitted VAR; dummies where a sample skips days)
  T4  ETF vs ALL CRYPTO: Bitcoin-vs-Ether difference-in-differences on beta,
        plus a pre-trend test (was the gap already moving before 2024?) and chart.
        No hiking-cycle terms needed: the difference nets out what hit Bitcoin and Ether alike.
  T5  DIRECTION on RANGE-BASED volatility (daily high/low, Parkinson), not smoothed GARCH
  T6  DOSE-RESPONSE: ETF net flows (IBIT + FBTC); big-flow days defined within each quarter (v3)
  T7  WEEKLY: Friday-to-Friday data, so Bitcoin's weekend sits inside the week;
        spillover on weekly realised volatility (weekly GARCH has no ARCH effect)         (v3)
  T8  ROLLING SPILLOVER JUMPS: simulated p-values for btc_ndx_model.py Step 4           (v3)

Changes from v2 are marked "CHANGED (v3)".
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

import btc_ndx_model as jm

warnings.filterwarnings("ignore")
OUT = os.path.join("output", "etf_tests")
EV, PS = pd.Timestamp(jm.EVENT_DAY), pd.Timestamp(jm.POST_START)
CLEAN_ENDS = [("2024-05-22", "to 22 May 2024 (before ETH ETF approval)"),
              ("2024-07-22", "to 22 Jul 2024 (before ETH ETF trading)")]
RET_HAC = 5          # returns are not sticky -> short Newey-West correction
# CHANGED (v3): T1 specifications, headline first
BETA_SPECS = [("HEADLINE +HIKE", {"hike": True}),
              ("+HIKE, beyond pre-trend", {"hike": True, "trend": True}),
              ("+HIKE, beyond pre-trend, donut", {"hike": True, "trend": True, "donut": True}),
              ("robustness: baseline (v2)", {})]
# CHANGED (v3): weekly data. The week ending Fri 12 Jan 2024 holds pre days, the approval
# and the launch, so it is dropped; the first post week ends Fri 19 Jan 2024.
WK_EVENT, WK_POST, WK_HAC = pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-19"), 4
L = []               # summary lines


def say(*lines):
    for x in lines:
        print(x)
        L.append(str(x))


def post(index):
    return (index >= PS).astype(float)


def mbb_index(n, block, rng):
    """Moving-block bootstrap: row positions built from random blocks of consecutive days."""
    k = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block, 0) + 1, size=k)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def boot_p(diff_b):
    """Two-sided bootstrap p-value: how often the bootstrap difference lands on the other side of 0."""
    return float(min(1.0, 2 * min((diff_b <= 0).mean(), (diff_b >= 0).mean())))


def pre_ex_hike(d):
    """CHANGED (v3): mask function for 'before' = pre-ETF days outside the hiking cycle."""
    return lambda i: (i < PS) & (d["HIKE"].reindex(i).values == 0)


def sample_exog(d, idx, cols, lags):
    """CHANGED (v3): controls for one VAR sample, plus impulse dummies for the first `lags` rows
    after any jump over missing days. 'Before ex-hike' joins 15 Mar 2022 straight to 27 Jul 2023;
    without the dummies the VAR reads that 16-month jump in volatility as one huge joint shock,
    which inflates same-day spillover. Gaps of 5 rows or fewer (the dropped approval day) are ignored."""
    ex = None if cols is None else d.loc[idx, cols]
    pos = d.index.get_indexer(idx)
    starts = np.where(np.diff(pos) > 5)[0] + 1
    if len(starts):
        D = pd.DataFrame(0.0, index=idx, columns=[f"gap{k}_{j}" for k in range(len(starts)) for j in range(lags)])
        for k, s in enumerate(starts):
            for j in range(lags):
                if s + j < len(idx):
                    D.iloc[s + j, k * lags + j] = 1.0
        ex = D if ex is None else pd.concat([ex, D], axis=1)
    return ex


# =============================================================================
# T1 - return beta and correlation (THE VERDICT)
# =============================================================================
def beta_test(d, coin, end=None, controls=None, post_start=PS, hike=False, trend=False,
              donut=False, drop=(EV,), hac=RET_HAC, per_year=252.0):
    """
    coin_t = a + d*After + b*NDX_t + change*(NDX_t x After) [+ controls] + e,  Newey-West(hac).
    CHANGED (v3):
      hike=True  : + HIKE + NDX x HIKE, so 'beta before' is the pre-ETF beta OUTSIDE the
                   2022-23 hiking cycle (HEADLINE).
      trend=True : + t, (t-T0) x After, NDX x t, NDX x (t-T0) x After: the change is a jump in
                   beta BEYOND its pre-ETF trend (the segmented regression of Step 3, but on
                   returns, so the p-value is not inflated by a sticky series).
      donut=True : drops the approval process (15 Jun 2023 - 10 Jan 2024), when Bitcoin traded on
                   ETF news, so that stretch cannot bend the pre-trend.
      'detectable' = smallest change this test finds 80% of the time at 5% (2.8 x s.e.).
    """
    s = d.loc[:end] if end else d
    cols = [coin, "r_ndx"] + (controls or []) + (["HIKE"] if hike else [])
    df = s[cols].dropna()
    df = df[~df.index.isin(list(drop))]
    if donut:
        df = df[(df.index < pd.Timestamp(jm.FILING)) | (df.index > EV)]
    P = (df.index >= pd.Timestamp(post_start)).astype(float)
    x = df["r_ndx"]
    X = pd.DataFrame({"const": 1.0, "After": P, "beta": x, "beta_x_After": x * P}, index=df.index)
    if hike:
        X["HIKE"] = df["HIKE"]
        X["beta_x_HIKE"] = x * df["HIKE"]
    t0 = 0.0
    if trend:
        tpos = pd.Series(np.arange(len(s)) / per_year, index=s.index)
        t = tpos.loc[df.index].values
        t0 = tpos.iloc[min(s.index.searchsorted(pd.Timestamp(post_start)), len(s) - 1)]
        X["t"] = t
        X["t_x_After"] = (t - t0) * P
        X["beta_x_t"] = x * t
        X["beta_x_t_x_After"] = x * (t - t0) * P
    for c in controls or []:
        X[c] = df[c]
    m = sm.OLS(df[coin], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac})
    lo, hi = m.conf_int().loc["beta_x_After"]
    out = {"beta before": m.params["beta"] + (m.params["beta_x_t"] * t0 if trend else 0.0),
           "change after": m.params["beta_x_After"], "p": m.pvalues["beta_x_After"],
           "95% low": lo, "95% high": hi, "detectable (80% power)": 2.8 * m.bse["beta_x_After"],
           "N before": int((1 - P).sum()), "N after": int(P.sum())}
    if trend:
        out["slope change/yr"] = m.params["beta_x_t_x_After"]
        out["p(slope)"] = m.pvalues["beta_x_t_x_After"]
    return out


def corr_test(d, coin, end=None, B=1999, block=20, seed=1, hike=False, drop=(EV,), post_start=PS):
    """Return correlation before vs after; block-bootstrap interval for the change (Fisher z).
    CHANGED (v3): hike=True -> 'before' = pre-ETF days outside the hiking cycle (HEADLINE)."""
    s = (d.loc[:end] if end else d)
    s = s[[coin, "r_ndx"] + (["HIKE"] if hike else [])].dropna()
    s = s[~s.index.isin(list(drop))]
    pre_mask = s.index < pd.Timestamp(post_start)
    if hike:
        pre_mask = pre_mask & (s["HIKE"].values == 0)
    pre = s.loc[pre_mask, [coin, "r_ndx"]].values
    pos = s.loc[s.index >= pd.Timestamp(post_start), [coin, "r_ndx"]].values
    r = lambda a: np.corrcoef(a[:, 0], a[:, 1])[0, 1]
    rng = np.random.default_rng(seed)
    db = np.array([np.arctanh(r(pos[mbb_index(len(pos), block, rng)]))
                   - np.arctanh(r(pre[mbb_index(len(pre), block, rng)])) for _ in range(B)])
    vr = lambda a: a[:, 0].std() / a[:, 1].std()
    return {"corr before": r(pre), "corr after": r(pos), "p (change)": boot_p(db),
            "vol vs NDX before": vr(pre), "vol vs NDX after": vr(pos),
            "N before": len(pre), "N after": len(pos)}


def garch_path(rng, T, omega, a, b, nu):
    z = rng.standard_t(nu, T) / np.sqrt(nu / (nu - 2))
    s2, r = omega / (1 - a - b), np.empty(T)
    for t in range(T):
        if t > 0:
            s2 = omega + a * r[t - 1] ** 2 + b * s2
        r[t] = np.sqrt(s2) * z[t]
    return r


def calibrate_beta(d, n_sim, **spec):
    """Fake markets with volatility storms and fat tails. (a) beta always 0.9 -> false-alarm
    rate. (b) beta rises by +0.06 (CHANGED (v3): the theory's upper bound) or +0.25 on
    11 Jan 2024 -> power (share of runs that detect it). spec = the beta_test options."""
    idx, T = d.index, len(d)
    postm = np.asarray(idx >= PS)
    out = {}
    for scen, jump in [("nothing changes (want ~5%)", 0.0),
                       ("beta +0.06 planted (theory's size)", 0.06),
                       ("beta +0.25 planted", 0.25)]:
        hits = 0
        for k in range(n_sim):
            rng = np.random.default_rng(9000 + k)
            ndx = garch_path(rng, T, 0.04, 0.09, 0.89, 7)
            beta = 0.9 + jump * postm
            btc = beta * ndx + garch_path(rng, T, 0.26, 0.06, 0.92, 5)
            fake = pd.DataFrame({"c": btc, "r_ndx": ndx, "HIKE": d["HIKE"].values}, index=idx)
            hits += beta_test(fake, "c", **spec)["p"] < 0.05
        out[scen] = hits / n_sim
    return out


def placebo_scan(d, coin, **spec):
    """Run the beta test at a fake event date every 5 trading days, Jun 2021 - Dec 2025.
    Fake dates near 11 Jan 2024 share part of any real effect, so the scan is conservative."""
    idx = d.index
    fakes = idx[(idx >= "2021-06-01") & (idx <= "2025-12-31")][::5]
    rows = []
    for f in fakes:
        r = beta_test(d, coin, post_start=f, **spec)
        rows.append({"fake date": f.date(), "change": r["change after"], "p": r["p"]})
    tab = pd.DataFrame(rows)
    real = beta_test(d, coin, **spec)["change after"]
    return tab, (tab["p"] < 0.05).mean(), (tab["change"] >= real).mean()


def stress_calm(d, coin, hike=True):
    """Beta change on calm vs stress days. Stress = VIX above its PRE-ETF median (fixed threshold).
    CHANGED (v3): hike=True adds HIKE + NDX x HIKE, as in the headline beta test."""
    df = d[[coin, "r_ndx", "logVIX", "HIKE"]].dropna()
    df = df[df.index != EV]
    thr = df.loc[df.index < PS, "logVIX"].median()
    H = (df["logVIX"] > thr).astype(float)
    P = post(df.index)
    x = df["r_ndx"]
    X = pd.DataFrame({"const": 1.0, "After": P, "Stress": H, "After_x_Stress": P * H,
                      "beta": x, "beta_x_After": x * P, "beta_x_Stress": x * H,
                      "beta_x_After_x_Stress": x * P * H}, index=df.index)
    if hike:
        X["HIKE"] = df["HIKE"]
        X["beta_x_HIKE"] = x * df["HIKE"]
    m = sm.OLS(df[coin], X).fit(cov_type="HAC", cov_kwds={"maxlags": RET_HAC})
    t = m.t_test("beta_x_After + beta_x_After_x_Stress = 0")
    return [{"days": "calm", "beta before": m.params["beta"], "change after": m.params["beta_x_After"],
             "p": m.pvalues["beta_x_After"], "N after": int((P * (1 - H)).sum())},
            {"days": "stress", "beta before": m.params["beta"] + m.params["beta_x_Stress"],
             "change after": float(np.squeeze(t.effect)), "p": float(np.squeeze(t.pvalue)),
             "N after": int((P * H).sum())},
            {"days": "difference stress-calm", "beta before": np.nan,
             "change after": m.params["beta_x_After_x_Stress"], "p": m.pvalues["beta_x_After_x_Stress"],
             "N after": np.nan}]


# =============================================================================
# T2 / T5 - direction: lag-only spillover + Granger, before AND after
# =============================================================================
def direction_once(vol, exog, lags):
    c, e = vol.columns
    r = jm.dy_once(vol, exog, lags=lags)
    fit = VAR(vol, exog=exog).fit(lags)
    return {f"std {e}->{c}": r[f"{e}->{c}"], f"std {c}->{e}": r[f"{c}->{e}"],
            f"LAG {e}->{c}": r[f"LAG {e}->{c}"], f"LAG {c}->{e}": r[f"LAG {c}->{e}"],
            f"Granger p {e}->{c}": fit.test_causality(c, [e], kind="f").pvalue,
            f"Granger p {c}->{e}": fit.test_causality(e, [c], kind="f").pvalue}


CTRL_SETS = [("no controls", None), ("2Y + dollar (MAIN)", jm.DY_CTRL), ("VIX + 2Y + dollar", jm.DY_CTRL_VIX)]
PERIODS = ["BEFORE", "BEFORE ex-hike", "AFTER"]     # CHANGED (v3)


def direction_grid(vol_by_price, d):
    """CHANGED (v3): adds 'BEFORE ex-hike' (pre-ETF days outside the hiking cycle). The two
    pieces are joined with impulse dummies (sample_exog), so the jump between them is not a shock."""
    rows = []
    xh = pre_ex_hike(d)
    for plab, vol in vol_by_price.items():
        v = vol[vol.index != EV].dropna()
        for clab, cc in CTRL_SETS:
            for lags in (1, 2, 3):
                for per, m in [("BEFORE", v.index < PS), ("BEFORE ex-hike", xh(v.index)),
                               ("AFTER", v.index >= PS)]:
                    ex = sample_exog(d, v.index[m], cc, lags)           # CHANGED (v3)
                    r = direction_once(v[m].rename(columns={v.columns[0]: "BTC", v.columns[1]: "NDX"}), ex, lags)
                    rows.append({"bitcoin price": plab, "controls": clab, "VAR lags": lags, "period": per, **r})
    return pd.DataFrame(rows)


def summarise_direction(tab, tag):
    for per in PERIODS:
        t = tab[tab["period"] == per]
        g = (t[["Granger p NDX->BTC", "Granger p BTC->NDX"]] < 0.05).values.sum()
        say(f"  {tag} {per:<14}: Granger significant in {g} of {2 * len(t)} tests | "
            f"lag-only max {t[['LAG NDX->BTC', 'LAG BTC->NDX']].values.max():.2f}% | "
            f"standard NDX->BTC median {t['std NDX->BTC'].median():.2f}%, BTC->NDX median {t['std BTC->NDX'].median():.2f}%")
    for per in PERIODS:
        t = tab[tab["period"] == per]
        g_in = (t["Granger p NDX->BTC"] < 0.05).sum()
        g_out = (t["Granger p BTC->NDX"] < 0.05).sum()
        say(f"  {tag} {per:<14}: Granger significant NDX->BTC in {g_in}/{len(t)}, BTC->NDX in {g_out}/{len(t)}")
    t = tab[tab["period"] == "AFTER"]
    bigger = (t["std BTC->NDX"] > t["std NDX->BTC"]).sum()
    say(f"  {tag} AFTER: standard measure says BTC->NDX bigger in {bigger} of {len(t)} versions "
        f"(standard spillover includes same-day co-movement, so it is NOT a direction measure)")


# =============================================================================
# T3 - did connectedness (standard, same-day-inclusive spillover) rise? bootstrap
# =============================================================================
def _var_boot(y, ex, fit, block, rng):
    """CHANGED (v3): one recursive-design bootstrap sample of a fitted VAR. Moving blocks of its
    residuals are fed back through the fitted VAR from the real starting values, so the fake
    series keeps the VAR's dynamics and has no artificial level jumps where blocks meet
    (resampling blocks of the persistent volatility series itself creates such jumps)."""
    p, (C, A) = fit.k_ar, (fit.coefs_exog, fit.coefs)
    U = np.asarray(fit.resid)[mbb_index(len(fit.resid), block, rng)]
    Y = np.asarray(y, dtype=float)
    X = np.ones((len(Y), 1)) if ex is None else np.column_stack([np.ones(len(Y)), np.asarray(ex, dtype=float)])
    Yb = Y.copy()
    for t in range(p, len(Y)):
        v = C @ X[t] + U[t - p]
        for i in range(p):
            v = v + A[i] @ Yb[t - i - 1]
        Yb[t] = v
    return pd.DataFrame(Yb, index=y.index, columns=y.columns)


def boot_dy_change(vol, exog_cols, d, pre_mask, post_mask, B, block=50, lags=jm.DY_LAGS, seed=3):
    """Change in static spillover, after minus before, with a bootstrap 95% interval.
    CHANGED (v3): recursive-design (residual) moving-block bootstrap, see _var_boot; impulse
    dummies where a sample jumps over missing days (sample_exog)."""
    v = vol[vol.index != EV].dropna()
    keys = ["NDX->BTC", "BTC->NDX", "TOTAL", "LAG NDX->BTC", "LAG BTC->NDX"]

    def est(vv, ee):
        r = jm.dy_once(vv, ee, lags=lags)
        return np.array([r[k] for k in keys])

    vv = v.rename(columns={v.columns[0]: "BTC", v.columns[1]: "NDX"})
    pm, qm = pre_mask(vv.index), post_mask(vv.index)
    a, b = vv[pm], vv[qm]
    ea, eb = sample_exog(d, a.index, exog_cols, lags), sample_exog(d, b.index, exog_cols, lags)
    e_pre, e_post = est(a, ea), est(b, eb)
    fa, fb = VAR(a, exog=ea).fit(lags), VAR(b, exog=eb).fit(lags)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        try:
            diffs.append(est(_var_boot(b, eb, fb, block, rng), eb) - est(_var_boot(a, ea, fa, block, rng), ea))
        except Exception:
            continue
    diffs = np.array(diffs)
    rows = []
    for j, k in enumerate(keys):
        rows.append({"spillover (%)": k, "before": e_pre[j], "after": e_post[j], "change": e_post[j] - e_pre[j],
                     "95% low": np.percentile(diffs[:, j], 2.5), "95% high": np.percentile(diffs[:, j], 97.5),
                     "p": boot_p(diffs[:, j]), "N before": len(a), "N after": len(b)})
    return pd.DataFrame(rows)


# =============================================================================
# T4 - Bitcoin vs Ether difference-in-differences on beta + pre-trend
# =============================================================================
def did_beta(d, btc_col, end):
    s = d.loc[:end]
    parts = []
    for isb, col in [(1.0, btc_col), (0.0, "r_eth")]:
        df = pd.DataFrame({"y": s[col], "x": s["r_ndx"], "B": isb, "day": np.arange(len(s))}, index=s.index).dropna()
        parts.append(df[df.index != EV])
    D = pd.concat(parts)
    P, Bt, x = post(D.index), D["B"].values, D["x"].values
    X = pd.DataFrame({"const": 1.0, "After": P, "BTC": Bt, "After_x_BTC": P * Bt, "beta": x,
                      "beta_x_After": x * P, "beta_x_BTC": x * Bt, "beta_x_After_x_BTC": x * P * Bt}, index=D.index)
    m = sm.OLS(D["y"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": D["day"].values})
    i = list(X.columns).index("beta_x_After_x_BTC")
    j = list(X.columns).index("beta_x_After")
    lo, hi = m.conf_int()[i]
    return {"Ether beta change (all-crypto part)": m.params[j], "p (Ether)": m.pvalues[j],
            "extra change for Bitcoin (ETF part)": m.params[i], "p": m.pvalues[i], "95% low": lo, "95% high": hi}


def pretrend(d, btc_col):
    """Before 2024 only: was Bitcoin's beta drifting away from Ether's? (gap trend per year)"""
    s = d.loc[:jm.EVENT_DAY]
    s = s[s.index < EV]
    yrs = np.arange(len(s)) / 252.0
    parts = []
    for isb, col in [(1.0, btc_col), (0.0, "r_eth")]:
        parts.append(pd.DataFrame({"y": s[col].values, "x": s["r_ndx"].values, "B": isb, "t": yrs,
                                   "day": np.arange(len(s))}, index=s.index).dropna())
    D = pd.concat(parts)
    x, Bt, t = D["x"].values, D["B"].values, D["t"].values
    X = pd.DataFrame({"const": 1.0, "BTC": Bt, "t": t, "BTC_x_t": Bt * t, "beta": x, "beta_x_BTC": x * Bt,
                      "beta_x_t": x * t, "beta_x_BTC_x_t": x * Bt * t})
    m = sm.OLS(D["y"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": D["day"].values})
    i = list(X.columns).index("beta_x_BTC_x_t")
    return m.params[i], m.pvalues[i]


def rolling_beta(y, x, w=126):
    return y.rolling(w).cov(x) / x.rolling(w).var()


# =============================================================================
# T5 - range-based (Parkinson) volatility
# =============================================================================
def parkinson_logvol(hi, lo):
    """Parkinson (1980) daily volatility from the high-low range, in % per day, logged."""
    rng = np.log(hi / lo).clip(lower=1e-6)
    return np.log(100 * np.sqrt(rng ** 2 / (4 * np.log(2))))


# =============================================================================
# T6 - ETF net flows
# =============================================================================
def etf_flows(px):
    """Net flow (USD m) = AUM_t - AUM_{t-1} x (price_t / price_{t-1}): change in fund size not
    explained by the price move. IBIT + FBTC. First trading day has no flow (no AUM_{t-1}).
    (Checked in v3: from Apr 2024 on, AUM / same-day price gives smooth share counts, so
    Bloomberg's AUM is same-day, not lagged.)"""
    f = 0
    for tk in ["ibit", "fbtc"]:
        f = f + (px[f"{tk}_aum"] - px[f"{tk}_aum"].shift(1) * px[tk] / px[tk].shift(1))
    aum = px["ibit_aum"] + px["fbtc_aum"]
    return f, aum


def flow_test(d, px, coin="r_brrny"):
    flow, aum = etf_flows(px)
    df = pd.DataFrame({"y": d[coin], "x": d["r_ndx"], "flow": flow.reindex(d.index),
                       "aum_lag": aum.shift(1).reindex(d.index)}).dropna()
    df = df[df.index >= PS]
    rel = (df["flow"].abs() / df["aum_lag"])                      # flow size relative to fund size
    # CHANGED (v3): 'big' = top third WITHIN each calendar quarter. With one cut-off for the whole
    # period, 94% of 2024 Q1 days were 'big' (the funds were small, so every flow was large
    # relative to fund size) and only 11% of late-2026 days: 'big-flow day' mostly meant 'early'.
    q = pd.PeriodIndex(df.index, freq="Q")
    big = (rel > rel.groupby(q).transform(lambda s: s.quantile(2 / 3))).astype(float)
    big_pooled = (rel > rel.quantile(2 / 3)).astype(float)
    x = df["x"]
    t = pd.Series(np.arange(len(df)) / 252.0, index=df.index)
    # Confound: big flows happen on turbulent days, and beta is higher on turbulent days anyway.
    # Controls: stress days (VIX), big-Nasdaq-move days and (v3) a drift in beta over time.
    thr = d.loc[d.index < PS, "logVIX"].median()
    stress = (d["logVIX"].reindex(df.index) > thr).astype(float)
    bigmove = (x.abs() > x.abs().quantile(2 / 3)).astype(float)

    def fit(bigvar, controls):
        X = pd.DataFrame({"const": 1.0, "Big": bigvar, "beta": x, "beta_x_Big": x * bigvar})
        if controls:
            X = X.assign(Stress=stress, beta_x_Stress=x * stress, BigMove=bigmove,
                         beta_x_BigMove=x * bigmove, t=t, beta_x_t=x * t)
        ok = X.notna().all(axis=1)
        m = sm.OLS(df["y"][ok], X[ok]).fit(cov_type="HAC", cov_kwds={"maxlags": RET_HAC})
        return m.params["beta_x_Big"], m.pvalues["beta_x_Big"], int(m.nobs)

    rows = []
    for lab, bv, ctl in [("(a) beta on big-flow days minus other days", big, False),
                         ("(b) same, controlling stress, big-Nasdaq-move days and time drift", big, True),
                         ("(c) YESTERDAY's big flow, with (b) controls", big.shift(1), True),
                         ("v2 definition, one cut-off for all days: (a)", big_pooled, False),
                         ("v2 definition, one cut-off for all days: (b)", big_pooled, True)]:
        e, p, n = fit(bv, ctl)
        rows.append({"test": lab, "estimate": e, "p": p, "N": n})
    # ownership level, WITH a time-trend interaction so it is not just "later = higher"
    la = np.log(df["aum_lag"])
    X2 = pd.DataFrame({"const": 1.0, "logAUM": la, "t": t, "beta": x,
                       "beta_x_logAUM": x * la, "beta_x_t": x * t})
    m2 = sm.OLS(df["y"], X2).fit(cov_type="HAC", cov_kwds={"maxlags": RET_HAC})
    rows += [{"test": "beta per 1-unit log fund size (trend-controlled)", "estimate": m2.params["beta_x_logAUM"],
              "p": m2.pvalues["beta_x_logAUM"], "N": int(m2.nobs)},
             {"test": "correlation: log fund size vs time (collinearity check)",
              "estimate": float(np.corrcoef(la, t)[0, 1]), "p": np.nan, "N": int(m2.nobs)}]
    return pd.DataFrame(rows)


# =============================================================================
# T7 - weekly data (CHANGED (v3): new)
# =============================================================================
def weekly_frame(px):
    """Friday-to-Friday data (last Nasdaq trading day of each week). Bitcoin's weekend moves sit
    inside the week, so there is no 3-day Monday return (daily Monday BTC variance = 2.4x)."""
    w = px[["brrny", "btc", "eth", "ndx", "vix", "ust2y", "dxy"]].resample("W-FRI").last().dropna()
    out = pd.DataFrame(index=w.index)
    for c in ["brrny", "btc", "eth", "ndx", "dxy"]:
        out[f"r_{c}"] = 100 * np.log(w[c]).diff()
    out["d_ust2y"] = w["ust2y"].diff()
    out["logVIX"] = np.log(w["vix"])
    out["HIKE"] = ((out.index >= jm.HIKE_START) & (out.index <= jm.HIKE_END)).astype(float)
    return out.dropna()


def weekly_tests(wk, d, B):
    """Beta, correlation and static spillover + Granger on weekly data.
    Weekly GARCH/DCC are fitted only as a diagnostic: at weekly frequency Bitcoin shows no ARCH
    effect (alpha ~ 0) and the DCC adds nothing over a constant correlation, so weekly volatility
    = REALISED volatility, sqrt(sum of the week's squared daily % returns) (as in Diebold-Yilmaz)."""
    tb = pd.DataFrame([{"spec": lab, **beta_test(wk, "r_brrny", post_start=WK_POST, drop=(WK_EVENT,),
                                                 hac=WK_HAC, per_year=52.0, **kw)}
                       for lab, kw in BETA_SPECS])
    tc = pd.DataFrame([{"spec": lab, **corr_test(wk, "r_brrny", B=B, block=8, hike=kw.get("hike", False),
                                                 drop=(WK_EVENT,), post_start=WK_POST)}
                       for lab, kw in BETA_SPECS if not kw.get("trend")])
    _, zc, gc = jm.fit_garch(wk["r_brrny"], "BRRNY weekly")
    _, ze, ge = jm.fit_garch(wk["r_ndx"], "NDX weekly")
    _, dcc = jm.fit_dcc(zc, ze)
    rv = np.sqrt((d[["r_brrny", "r_ndx"]] ** 2).resample("W-FRI").sum()).reindex(wk.index)
    vol = np.log(rv).rename(columns={"r_brrny": "BTC", "r_ndx": "NDX"})
    v = vol[vol.index != WK_EVENT].dropna()
    xh = (v.index < WK_EVENT) & (wk.loc[v.index, "HIKE"].values == 0)
    dirs = pd.DataFrame([{"period": per, "N": int(m_.sum()),
                          **direction_once(v[m_], sample_exog(wk, v.index[m_], jm.DY_CTRL, 1), lags=1)}
                         for per, m_ in [("BEFORE", v.index < WK_EVENT), ("BEFORE ex-hike", xh),
                                         ("AFTER", v.index >= WK_POST)]])
    return tb, tc, pd.DataFrame([gc, ge]), dcc, dirs


# =============================================================================
# T8 - simulated p-values for the rolling-spillover jumps (CHANGED (v3): new)
# =============================================================================
def _sim_garch(e, g):
    """GARCH(1,1) path with fitted parameters g (dict from jm.fit_garch) and unit-variance shocks e."""
    r = np.empty(len(e))
    s2 = g["omega"] / max(1.0 - g["alpha"] - g["beta"], 1e-6)
    for t in range(len(e)):
        if t:
            s2 = g["omega"] + g["alpha"] * (r[t - 1] - g["mu"]) ** 2 + g["beta"] * s2
        r[t] = g["mu"] + np.sqrt(s2) * e[t]
    return r


def sim_rolling_dy(d, n_sim, seed=11):
    """
    The Newey-West p-values of the rolling-spillover jumps (btc_ndx_model.py Step 4) are far too
    small: a 200-day window leaves about 3 independent windows on each side.
    Fake data: two GARCH(1,1)-t series with the fitted BRRNY and NDX parameters, a CONSTANT
    correlation equal to the sample correlation of the standardised residuals, and NO effect of
    one market's past on the other. Nothing changes on 11 Jan 2024. The whole Step 4 pipeline
    (GARCH fit -> rolling DY -> jump test, headline and baseline) runs on each fake sample.
    simulated p = how often fake jumps are at least as far out as the real one (two-sided,
    equal tails). 'HAC false alarms' = how often Newey-West says p < 0.05 on fake data.
    """
    names = ["NDX->BTC", "BTC->NDX", "TOTAL", "LAG NDX->BTC", "LAG BTC->NDX", "LAG TOTAL"]

    def stats(vol):
        dyr = jm.rolling_dy(vol, d[jm.DY_CTRL])
        out = {}
        for spec, _, c_dy in jm.SPECS:
            for nm in names:
                m = jm.jump_test(dyr[nm], None if c_dy is None else d[c_dy], jm.DY_WINDOW,
                                 window=jm.DY_WINDOW)
                out[(spec, nm)] = (m.params["POST"], m.pvalues["POST"], m.jump_date)
        return out

    sc, zc, gc = jm.fit_garch(d["r_brrny"], "BTC")
    se, ze, ge = jm.fit_garch(d["r_ndx"], "NDX")
    obs = stats(pd.DataFrame({"BTC": np.log(sc), "NDX": np.log(se)}))
    rho0 = float(np.corrcoef(zc, ze)[0, 1])
    nu = float((gc["nu"] + ge["nu"]) / 2)
    C = np.linalg.cholesky(np.array([[1.0, rho0], [rho0, 1.0]]))
    T, burn = len(d), 500
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_sim):
        Z = rng.standard_normal((T + burn, 2)) @ C.T                      # correlated normals
        e = Z / np.sqrt(rng.chisquare(nu, size=(T + burn, 1)) / nu) * np.sqrt((nu - 2) / nu)  # bivariate t, var 1
        try:
            vb = jm.fit_garch(pd.Series(_sim_garch(e[:, 0], gc)[burn:], index=d.index), "BTC")[0]
            vn = jm.fit_garch(pd.Series(_sim_garch(e[:, 1], ge)[burn:], index=d.index), "NDX")[0]
            sims.append(stats(pd.DataFrame({"BTC": np.log(vb), "NDX": np.log(vn)})))
        except Exception:
            continue
    rows = []
    for key, (b_obs, p_hac, jd) in obs.items():
        nb = np.array([s[key][0] for s in sims])
        npv = np.array([s[key][1] for s in sims])
        n = len(nb)
        p_sim = min(1.0, 2 * min((1 + (nb >= b_obs).sum()) / (n + 1), (1 + (nb <= b_obs).sum()) / (n + 1)))
        rows.append({"spec": key[0], "spillover": key[1], "jump (real)": b_obs, "jump at": str(jd.date()),
                     "Newey-West p (real)": p_hac, "simulated p": p_sim,
                     "fake jumps 2.5%": np.percentile(nb, 2.5), "fake jumps 97.5%": np.percentile(nb, 97.5),
                     "HAC false alarms": (npv < 0.05).mean(), "N sims": n})
    return pd.DataFrame(rows), rho0, nu


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fast", action="store_true", help="fewer simulations / bootstrap draws")
    ap.add_argument("--skip-sim", action="store_true", help="skip T8 (rolling-spillover simulation)")
    a = ap.parse_args()
    n_sim, B_corr, B_dy, n_dy_sim = (50, 499, 99, 40) if a.fast else (200, 1999, 499, 200)
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250)

    d = jm.load_clean(a.data)
    px = pd.read_excel(a.data, sheet_name="Prices_aligned", parse_dates=["date"]).set_index("date").sort_index()
    xh = pre_ex_hike(d)
    say(f"Sample {d.index[0].date()} to {d.index[-1].date()}: {(d.index < EV).sum()} days before "
        f"({int(((d.index < EV) & (d['HIKE'].values == 0)).sum())} outside the hiking cycle), "
        f"{(d.index >= PS).sum()} after (10 Jan 2024 dropped)",
        "HEADLINE = +HIKE: 'before' is net of the Fed hiking cycle "
        f"({jm.HIKE_START} to {jm.HIKE_END}); baseline = robustness.", "")

    # ---------------- T1
    say("=" * 78, "T1  VERDICT - return beta and correlation, before vs after 11 Jan 2024", "=" * 78)
    cal = pd.DataFrame([{"spec": lab, "fake market": scen, "share significant": rate}
                        for lab, kw in BETA_SPECS for scen, rate in calibrate_beta(d, n_sim, **kw).items()])
    say(f"Calibration ({n_sim} fake markets each):", cal.round(3).to_string(index=False), "")
    assets = [("Bitcoin 4pm NY (MAIN)", "r_brrny", None, None),
              ("Bitcoin 4pm NY + 2Y & dollar", "r_brrny", None, ["d_ust2y", "r_dxy"]),
              ("Bitcoin XBTUSD", "r_btc", None, None),
              ("Ether, full sample (own ETF May 2024)", "r_eth", None, None),
              ("Bitcoin 4pm NY, same window to 22 May 2024", "r_brrny", "2024-05-22", None),   # CHANGED (v3)
              ("Ether, clean window to 22 May 2024", "r_eth", "2024-05-22", None)]
    t1 = pd.DataFrame([{"asset": alab, "spec": slab, **beta_test(d, c, e, ctl, **kw)}
                       for alab, c, e, ctl in assets for slab, kw in BETA_SPECS])
    t1c = pd.DataFrame([{"asset": alab, "spec": slab, **corr_test(d, c, e, B=B_corr, hike=kw.get("hike", False))}
                        for alab, c, e, ctl in assets if ctl is None
                        for slab, kw in BETA_SPECS if not kw.get("trend")])
    say("Beta (Newey-West 5 lags):", t1.round(3).to_string(index=False), "",
        f"Correlation (block bootstrap, {B_corr} draws, 20-day blocks):", t1c.round(3).to_string(index=False), "")
    scans = []
    for slab, kw in [BETA_SPECS[0], BETA_SPECS[-1]]:                    # headline and baseline
        scan, share_sig, share_bigger = placebo_scan(d, "r_brrny", **kw)
        scan.insert(0, "spec", slab)
        scans.append(scan)
        say(f"Placebo-date scan, {slab} ({len(scan)} fake dates): {share_sig:.1%} significant; "
            f"{share_bigger:.1%} of fake dates show a beta change >= the real one.")
    sc = pd.DataFrame(stress_calm(d, "r_brrny", hike=True))
    say("", "Stress vs calm days (stress = VIX above its pre-ETF median; +HIKE):", sc.round(3).to_string(index=False), "")
    t1.to_csv(f"{OUT}/T1_beta.csv", index=False); t1c.to_csv(f"{OUT}/T1_correlation.csv", index=False)
    cal.to_csv(f"{OUT}/T1_calibration.csv", index=False)
    pd.concat(scans).to_csv(f"{OUT}/T1_placebo_scan.csv", index=False); sc.to_csv(f"{OUT}/T1_stress_calm.csv", index=False)

    # ---------------- GARCH volatility for T2/T3
    sig = {}
    for c in ["r_brrny", "r_btc", "r_ndx"]:
        sig[c] = jm.fit_garch(d[c], c)[0]
    vol_g = {"4pm NY": pd.DataFrame({"BTC": np.log(sig["r_brrny"]), "NDX": np.log(sig["r_ndx"])}),
             "XBTUSD": pd.DataFrame({"BTC": np.log(sig["r_btc"]), "NDX": np.log(sig["r_ndx"])})}

    # ---------------- T2
    say("=" * 78, "T2  DIRECTION - lag-only spillover + Granger, GARCH volatility, before AND after", "=" * 78)
    t2 = direction_grid(vol_g, d)
    summarise_direction(t2, "GARCH vol")
    t2.to_csv(f"{OUT}/T2_direction_grid_garch.csv", index=False)
    say("")

    # ---------------- T3
    say("=" * 78, f"T3  CONNECTEDNESS - did standard spillover rise? (residual block bootstrap, {B_dy} draws, "
                  f"50-day blocks)", "=" * 78)
    pre_all = lambda i: i < PS
    windows = [("all after (11 Jan 2024 on)", lambda i: i >= PS),
               ("2024 only (before 2025 shocks)", lambda i: (i >= PS) & (i <= "2024-12-31")),
               ("2025 on", lambda i: i >= "2025-01-01")]
    t3 = []
    # CHANGED (v3): headline 'before' = pre-ETF days outside the hiking cycle
    for wlab, pm in windows:
        tb = boot_dy_change(vol_g["4pm NY"], jm.DY_CTRL, d, xh, pm, B_dy)
        tb.insert(0, "after window", wlab); tb.insert(0, "spec", "HEADLINE +HIKE (before ex-hike)")
        t3.append(tb)
    for lab, cols, pre, blk in [("robustness: baseline (all before)", jm.DY_CTRL, pre_all, 50),
                                ("robustness: VIX control", jm.DY_CTRL_VIX, xh, 50),
                                ("robustness: 100-day blocks", jm.DY_CTRL, xh, 100)]:
        tb = boot_dy_change(vol_g["4pm NY"], cols, d, pre, windows[0][1], B_dy, block=blk)
        tb.insert(0, "after window", windows[0][0]); tb.insert(0, "spec", lab)
        t3.append(tb)
    t3 = pd.concat(t3)
    say("Main Bitcoin series, GARCH volatility, VAR(2), 10-day horizon:", t3.round(3).to_string(index=False), "")
    t3.to_csv(f"{OUT}/T3_connectedness_bootstrap.csv", index=False)

    # ---------------- T4
    say("=" * 78, "T4  ETF vs ALL CRYPTO - Bitcoin vs Ether difference-in-differences on beta", "=" * 78)
    t4 = []
    for btc_col, plab in [("r_btc", "XBTUSD"), ("r_brrny", "4pm NY")]:
        for end, wlab in CLEAN_ENDS:
            t4.append({"bitcoin price": plab, "window": wlab, **did_beta(d, btc_col, end)})
    t4 = pd.DataFrame(t4)
    say("Clustered by day:", t4.round(3).to_string(index=False), "")
    for btc_col, plab in [("r_btc", "XBTUSD"), ("r_brrny", "4pm NY")]:
        g, p = pretrend(d, btc_col)
        say(f"Pre-trend check ({plab}): before 2024, Bitcoin-minus-Ether beta gap moved {g:+.3f} per year (p={p:.3f})")
    t4.to_csv(f"{OUT}/T4_did_beta.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = d.loc[:"2024-07-22"]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(rolling_beta(s["r_brrny"], s["r_ndx"]), lw=1.2, label="Bitcoin (4pm NY)")
        ax.plot(rolling_beta(s["r_eth"], s["r_ndx"]), lw=1.2, label="Ether")
        ax.axvline(EV, color="red", ls="--", lw=1, label="BTC ETF approval")
        ax.axvline(pd.Timestamp("2024-05-23"), color="grey", ls=":", lw=1, label="ETH ETF approval")
        ax.axvspan(pd.Timestamp(jm.HIKE_START), pd.Timestamp(jm.HIKE_END), color="grey", alpha=0.12,
                   label="Fed hiking cycle")                               # CHANGED (v3)
        ax.set_title("Rolling 6-month (126-day) beta to the Nasdaq-100"); ax.legend()
        fig.tight_layout(); fig.savefig(f"{OUT}/T4_rolling_beta_pretrend.png", dpi=140); plt.close(fig)
    except Exception as e:
        say(f"(chart skipped: {e})")
    say("")

    # ---------------- T5
    say("=" * 78, "T5  DIRECTION on RANGE-BASED volatility (daily high-low, Parkinson 1980)", "=" * 78)
    vol_p = pd.DataFrame({"BTC": parkinson_logvol(px["btc_hi"], px["btc_lo"]),
                          "NDX": parkinson_logvol(px["ndx_hi"], px["ndx_lo"])}).reindex(d.index)
    t5 = direction_grid({"XBTUSD range": vol_p}, d)
    summarise_direction(t5, "Range vol")
    # Timing check: Ether's high/low also covers 24h. If 'coin yesterday -> Nasdaq today' also
    # appears for Ether, it is the 24h-vs-session timing (news after the 4pm close), not the ETF.
    vol_pe = pd.DataFrame({"BTC": parkinson_logvol(px["eth_hi"], px["eth_lo"]),
                           "NDX": parkinson_logvol(px["ndx_hi"], px["ndx_lo"])}).reindex(d.index)
    t5e = direction_grid({"ETH range": vol_pe}, d)
    say("  Timing check with ETHER (same 24h range; in the 'BTC' columns below read 'ETH'):")
    summarise_direction(t5e, "  Ether range")
    t5e.to_csv(f"{OUT}/T5_direction_grid_range_ETHER_timing_check.csv", index=False)
    t5b = boot_dy_change(vol_p, jm.DY_CTRL, d, xh, windows[0][1], B_dy)     # CHANGED (v3): before ex-hike
    say("Range-based connectedness change (bootstrap, before ex-hike):", t5b.round(3).to_string(index=False),
        "Note: Bitcoin's high/low covers 24h, the Nasdaq's only the trading session.", "")
    t5.to_csv(f"{OUT}/T5_direction_grid_range.csv", index=False)
    t5b.to_csv(f"{OUT}/T5_connectedness_range_bootstrap.csv", index=False)

    # ---------------- T6
    say("=" * 78, "T6  DOSE-RESPONSE - ETF net flows (IBIT + FBTC), after period only", "=" * 78)
    t6 = flow_test(d, px)
    say(t6.round(3).to_string(index=False),
        "Big-flow days = top third of |flow| / fund size WITHIN each calendar quarter (v3).",
        "Limit: no GBTC data, so outflows from the converted Grayscale fund are not netted out.", "")
    t6.to_csv(f"{OUT}/T6_flows.csv", index=False)

    # ---------------- T7  CHANGED (v3)
    say("=" * 78, "T7  WEEKLY - Friday-to-Friday returns (no 3-day Monday returns)", "=" * 78)
    wk = weekly_frame(px)
    tb, tc, wg, wdcc, wdir = weekly_tests(wk, d, B_corr)
    say(f"{len(wk)} weeks: {(wk.index < WK_EVENT).sum()} before "
        f"({int(((wk.index < WK_EVENT) & (wk['HIKE'].values == 0)).sum())} outside the hiking cycle), "
        f"{(wk.index >= WK_POST).sum()} after (week ending 12 Jan 2024 dropped)",
        "Weekly beta (Newey-West 4 lags):", tb.round(3).to_string(index=False), "",
        "Weekly correlation (block bootstrap, 8-week blocks):", tc.round(3).to_string(index=False), "",
        "Diagnostic only - weekly GARCH(1,1)-t:", wg.round(4).to_string(index=False),
        "Diagnostic only - weekly DCC: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in wdcc.items()),
        "  -> weekly volatility below = realised volatility from daily returns, not GARCH.", "",
        "Weekly static spillover (%) + Granger p, VAR(1) on log realised volatility:",
        wdir.round(3).to_string(index=False), "")
    tb.to_csv(f"{OUT}/T7_weekly_beta.csv", index=False); tc.to_csv(f"{OUT}/T7_weekly_correlation.csv", index=False)
    wg.to_csv(f"{OUT}/T7_weekly_garch_diagnostic.csv", index=False)
    wdir.to_csv(f"{OUT}/T7_weekly_direction.csv", index=False)

    # ---------------- T8  CHANGED (v3)
    if not a.skip_sim:
        say("=" * 78, f"T8  ROLLING SPILLOVER JUMPS - simulated p-values ({n_dy_sim} fake samples)", "=" * 78)
        t8, rho0, nu = sim_rolling_dy(d, n_dy_sim)
        say(f"Fake data: GARCH(1,1)-t with fitted parameters, constant correlation {rho0:.3f}, t({nu:.1f}) shocks,",
            "no lagged effects, nothing changes on 11 Jan 2024. Jump measured at the first clean 200-day window.",
            t8.round(3).to_string(index=False), "")
        t8.to_csv(f"{OUT}/T8_rolling_dy_simulated_p.csv", index=False)

    open(f"{OUT}/etf_tests_summary.txt", "w", encoding="utf-8").write("\n".join(L))   # CHANGED (v3): utf-8
    say(f"Saved to {OUT}/")


if __name__ == "__main__":
    main()
