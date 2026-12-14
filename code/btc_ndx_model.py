"""
ECON4200 Group 4 — Spot Bitcoin ETF approval and crypto–equity risk transmission
==============================================================================
Reads ECON4200_G4_clean_data.xlsx (sheets 'Prices_aligned' and 'Returns').

Pipeline (proposal slide 19):
    STEP 0  Load clean data                        -> load_clean()
    STEP 1  Volatility: GARCH(1,1) per asset       -> fit_garch()
    STEP 2  Daily link: DCC-GARCH correlation      -> fit_dcc()      (fallback: 60-day rolling)
    STEP 3  Jump test: segmented regression        -> segmented_regression(), jump_test()
    STEP 4  Direction: rolling Diebold–Yilmaz      -> rolling_dy(), static_dy()  (+ Granger)
            + Step 3 jump test on each direction
    STEP 5  Placebo: Ether, sample to 22 May 2024  -> placebo_test()
    (v2) The automatic A / B / C outcome labels are REMOVED. The jump tests (Steps 3-4)
         are DESCRIPTIVE ONLY: on series this sticky their p-values over-reject
         (~14% false alarms on pure noise, 45% of fake event dates on our data).
         The ETF verdict comes from etf_tests.py (return-based tests with honest p-values).
    (v3) HEADLINE specification = +HIKE (Fed hiking-cycle dummy, 16 Mar 2022 - 26 Jul 2023);
         the baseline without it is a robustness check. Reason (theory section): the hikes
         raised the common discount-rate link, so the before-period benchmark must net it out.
         Fixes:
           (1) jumps on ROLLING series are measured at the first window made only of post-ETF
               days, not extrapolated back to 11 Jan 2024 with the slope change;
           (2) the 60-day rolling correlation drops windows that mix pre and post days, as the
               rolling DY already did;
           (3) controls of rolling series are averaged over the same window (HIKE becomes the
               share of the window inside the hiking cycle);
           (4) the no-news placebo date (10 Jan 2023) uses pre-ETF data only;
           (5) the multi-phase launch knot sits on 11 Jan 2024 (was 10 Jan).
         Simulated (honest) p-values for the rolling-DY jumps: etf_tests.py T8.
    ROBUST  (--robust) XBTUSD, QQQ, NDXE, DY window 150/250, DY with VIX, earlier event dates

Run:
    python btc_ndx_model.py --data ECON4200_G4_clean_data.xlsx
    python btc_ndx_model.py --data ECON4200_G4_clean_data.xlsx --robust
Outputs: ./output/  (CSV tables, PNG charts, summary.txt)

Conventions taken from the clean file's INFO sheet:
  * Main Bitcoin series = BRRNY (4pm New York fixing, same moment as the Nasdaq close).
  * Pre-ETF = up to 9 Jan 2024, post-ETF = from 11 Jan 2024. The approval day itself
    (10 Jan 2024) stays in the GARCH/DCC estimation (they need an unbroken series)
    but is dropped from every jump test.
  * Ether placebo uses dates up to 22 May 2024 (ETH ETF approval 23 May 2024).
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from arch import arch_model

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
EVENT_DAY = "2024-01-10"          # SEC approval (dropped from jump tests)
POST_START = "2024-01-11"         # first ETF trading day = first POST observation
PLACEBO_END = "2024-05-22"        # last day before ETH ETF approval
DY_WINDOW = 200                   # rolling Diebold–Yilmaz window (trading days)
DY_HORIZON = 10                   # forecast horizon H
DY_LAGS = 2                       # VAR lag order (AIC/BIC choice is printed; etf_tests.py T2 runs 1-3)
ROLL_CORR_WINDOW = 60             # Step 2 fallback
RHO_HAC_LAGS = 60                 # Newey–West lags for jump tests on rho (very persistent)
HIKE_START, HIKE_END = "2022-03-16", "2023-07-26"   # Fed hiking cycle: first to last hike
OUT = "output"
# CHANGED (v2): main spillover controls EXCLUDE VIX. VIX is itself expected stock-market
# volatility, so controlling for it in a model OF stock-market volatility removes part of
# what we measure (and flips the direction verdict). The VIX version is kept as robustness.
DY_CTRL = ["d_ust2y", "r_dxy"]
DY_CTRL_VIX = ["logVIX", "d_ust2y", "r_dxy"]
JUMP_NOTE = "DESCRIPTIVE ONLY - p-values over-reject on sticky series; verdict in etf_tests.py"
# CHANGED (v3): the headline specification is fixed here, once, for every jump test.
#   (label, controls for correlation tests, controls for spillover tests)
SPECS = [("HEADLINE +HIKE", ["logVIX", "HIKE"], ["HIKE"]),
         ("robustness: baseline", ["logVIX"], None)]
INTIME_PLACEBO = ("2023-01-10", "2024-01-09")   # CHANGED (v3): (fake date, last day used) = pre-ETF only


# ----------------------------------------------------------------------------
# STEP 0 — Load the group's clean file
# ----------------------------------------------------------------------------
def load_clean(path):
    """
    Returns one DataFrame on Nasdaq trading days with:
      returns (% log): r_brrny (MAIN BTC), r_btc (XBTUSD), r_eth, r_ndx, r_qqq, r_ndxe
      controls: logVIX (log VIX level, from Prices_aligned), d_ust2y (pp), r_dxy (%), HIKE (0/1)
    """
    ret = pd.read_excel(path, sheet_name="Returns", parse_dates=["date"]).set_index("date")
    px = pd.read_excel(path, sheet_name="Prices_aligned", parse_dates=["date"]).set_index("date")
    df = ret.join(np.log(px["vix"]).rename("logVIX"))
    df["HIKE"] = ((df.index >= HIKE_START) & (df.index <= HIKE_END)).astype(float)
    return df.sort_index().dropna(subset=["r_brrny", "r_ndx", "logVIX", "d_ust2y", "r_dxy"])


def post_dummy(index):
    return (index >= pd.Timestamp(POST_START)).astype(float)


def drop_event_day(s):
    return s[s.index != pd.Timestamp(EVENT_DAY)]


# ----------------------------------------------------------------------------
# STEP 1 — GARCH(1,1), Student-t
# ----------------------------------------------------------------------------
def fit_garch(ret, name):
    """
    r_t = mu + e_t,  sigma2_t = omega + alpha*e2_{t-1} + beta*sigma2_{t-1},  t-distributed errors.
    Output: sigma_t (conditional vol, % per day), z_t = e_t / sigma_t, diagnostics.
    Ljung–Box on z^2 and ARCH-LM with p > 0.05 => GARCH has absorbed the volatility clustering.
    """
    res = arch_model(ret, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    z = res.std_resid
    diag = {
        "asset": name,
        "mu": res.params["mu"], "omega": res.params["omega"],
        "alpha": res.params["alpha[1]"], "beta": res.params["beta[1]"],
        "nu": res.params["nu"],
        "alpha+beta": res.params["alpha[1]"] + res.params["beta[1]"],
        "p(alpha)": res.pvalues["alpha[1]"], "p(beta)": res.pvalues["beta[1]"],
        "LB(10) z^2 p": acorr_ljungbox(z ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0],
        "ARCH-LM(10) p": het_arch(z, nlags=10)[1],
        "loglik": res.loglikelihood,
    }
    return res.conditional_volatility, z, diag


# ----------------------------------------------------------------------------
# STEP 2 — DCC(1,1), two-step (Engle 2002)
# ----------------------------------------------------------------------------
def _dcc_filter(params, Z, Qbar):
    a, b = params
    T, k = Z.shape
    Q = Qbar.copy()
    R = np.empty((T, k, k))
    for t in range(T):
        if t > 0:
            zt = Z[t - 1][:, None]
            Q = (1 - a - b) * Qbar + a * (zt @ zt.T) + b * Q
        d = 1 / np.sqrt(np.diag(Q))
        R[t] = Q * np.outer(d, d)
    return R


def _dcc_negll(params, Z, Qbar):
    a, b = params
    if a < 0 or b < 0 or a + b >= 0.999:
        return 1e10
    R = _dcc_filter(params, Z, Qbar)
    r = R[:, 0, 1]
    det = 1 - r ** 2
    quad = (Z[:, 0] ** 2 - 2 * r * Z[:, 0] * Z[:, 1] + Z[:, 1] ** 2) / det
    return 0.5 * np.sum(np.log(det) + quad)


def fit_dcc(z1, z2):
    """
    Q_t = (1-a-b)Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1};  rho_t = Q12 / sqrt(Q11 Q22).
    a = reaction to yesterday's joint surprise, b = persistence of the correlation.
    """
    Z = np.column_stack([z1.values, z2.values])
    Qbar = np.cov(Z.T)
    best = None
    for x0 in [(0.03, 0.95), (0.05, 0.90), (0.01, 0.98), (0.10, 0.80)]:
        opt = minimize(_dcc_negll, x0, args=(Z, Qbar), method="Nelder-Mead",
                       options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 4000})
        if best is None or opt.fun < best.fun:
            best = opt
    R = _dcc_filter(best.x, Z, Qbar)
    rho = pd.Series(R[:, 0, 1], index=z1.index, name="rho_dcc")
    converged = bool(best.success and best.x[0] > 1e-4 and best.x.sum() < 0.999)
    # LR test vs constant correlation (a = b = 0). Not chi-square(2): b is not identified when
    # a = 0, so report the statistic only.
    ll_const = _dcc_negll((0.0, 0.0), Z, Qbar)
    lr = 2 * (ll_const - best.fun)
    return rho, {"a": best.x[0], "b": best.x[1], "a+b": best.x.sum(),
                 "converged": converged, "LR vs constant corr": lr}


def rolling_corr(r1, r2, window=ROLL_CORR_WINDOW):
    return r1.rolling(window).corr(r2).rename(f"rho_roll{window}")


# ----------------------------------------------------------------------------
# STEP 3 — Segmented regression
# ----------------------------------------------------------------------------
def segmented_regression(y, controls=None, hac_lags=None, fisher=False, exclude=None,
                         post_start=POST_START, jump_at=None, per_year=252.0):
    """
    y_t = b0 + b1*trend + b2*POST + b3*(trend - T0)*POST [+ controls] + e_t,  Newey–West HAC.
      b1 = pre-existing trend per year; b2 = LEVEL JUMP at T0; b3 = slope change per year.
    T0 = post_start, or jump_at when given (v3: first clean window of a rolling series).
    The approval day (10 Jan 2024) is dropped. fisher=True applies arctanh (for correlations).
    exclude=(start, end) or a list of them drops rolling windows that mix pre and post data.
    per_year = observations per year (252 daily, 52 weekly).
    """
    y = y.dropna()
    if fisher:
        y = np.arctanh(y.clip(-0.999, 0.999))
    # Trend = position in the FULL series (years), fixed BEFORE any rows are dropped, so
    # excluded windows leave a real time gap instead of being squeezed out.
    tpos = pd.Series(np.arange(len(y)) / per_year, index=y.index)
    # CHANGED (v3): the jump is measured at jump_at when given; POST still starts at post_start.
    k0 = min(y.index.searchsorted(pd.Timestamp(jump_at if jump_at is not None else post_start)),
             len(y) - 1)
    t0, t0_date = tpos.iloc[k0], y.index[k0]
    y = drop_event_day(y)
    if exclude is not None:
        for (a_, b_) in (exclude if isinstance(exclude[0], (tuple, list)) else [exclude]):
            y = y[(y.index < pd.Timestamp(a_)) | (y.index > pd.Timestamp(b_))]
    post = (y.index >= pd.Timestamp(post_start)).astype(float)
    if post.sum() < 30 or (1 - post).sum() < 30:
        return None
    t = tpos.loc[y.index].values
    X = pd.DataFrame({"const": 1.0, "trend": t, "POST": post,
                      "trend_x_POST": (t - t0) * post}, index=y.index)
    if controls is not None:
        X = X.join(controls.reindex(y.index)).dropna()
        y = y.loc[X.index]
    if hac_lags is None:
        hac_lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    res.jump_date = t0_date                                              # CHANGED (v3)
    return res


def jump_test(y, controls=None, hac_lags=None, fisher=False, window=None,
              post_start=POST_START, donut_from=None, end=None):
    """
    CHANGED (v3): one entry point for every jump test, so rolling series are treated alike.
      window=None : point-in-time series (DCC rho). Jump measured at post_start.
      window=k    : series built from k-day rolling windows, dated at the window's last day.
                    Windows mixing pre- and post-event days are dropped, controls are averaged
                    over the same k days, and the jump is measured at the first clean window.
      donut_from  : also drop everything from this date to the event (approval-process donut);
                    for a rolling series, every window that still contains such days.
      end         : last date used (Ether placebo, in-time placebo).
    """
    y = y.dropna()
    if window is not None and controls is not None:
        controls = controls.rolling(window, min_periods=window).mean()
    if end is not None:
        y = y.loc[:pd.Timestamp(end)]
    idx = y.index
    i0 = idx.searchsorted(pd.Timestamp(post_start))
    if i0 >= len(idx):
        return None
    excl, jump_at = [], None
    if window is not None:
        last_mixed = idx[min(i0 + window - 2, len(idx) - 1)]
        jump_at = idx[min(i0 + window - 1, len(idx) - 1)]
        excl.append((pd.Timestamp(donut_from) if donut_from else idx[i0], last_mixed))
    elif donut_from is not None:
        excl.append((pd.Timestamp(donut_from), pd.Timestamp(EVENT_DAY)))
    return segmented_regression(y, controls, hac_lags, fisher, exclude=excl or None,
                                post_start=post_start, jump_at=jump_at)


def seg_summary(model, label, spec=""):
    if model is None:
        return {"spec": spec, "series": label + " [n/a: too few points]"}
    p, pv = model.params, model.pvalues
    return {"spec": spec, "series": label,
            "b1 pre-trend/yr": p["trend"], "p(b1)": pv["trend"],
            "b2 JUMP": p["POST"], "p(b2)": pv["POST"],
            "jump at": str(model.jump_date.date()),                     # CHANGED (v3)
            "b3 slope chg/yr": p["trend_x_POST"], "p(b3)": pv["trend_x_POST"],
            "N": int(model.nobs), "R2": model.rsquared}


# ----------------------------------------------------------------------------
# STEP 4 — Diebold–Yilmaz (2012), generalised FEVD
# ----------------------------------------------------------------------------
def _gfevd(var_res, H, lag_only=False):
    """
    lag_only=False: standard generalised FEVD (Diebold–Yilmaz 2012). Same-day correlation of
                    the two shocks is counted in BOTH directions.
    lag_only=True : off-diagonal of the shock covariance set to 0, so a market can only gain
                    a share of the other's forecast-error variance through the VAR's LAG
                    coefficients, i.e. shocks that arrive in one market and show up in the
                    other on LATER days. Same-day co-movement is removed by construction.
    """
    k = var_res.neqs
    Sigma = np.asarray(var_res.sigma_u)
    if lag_only:
        Sigma = np.diag(np.diag(Sigma))
    A = var_res.ma_rep(H - 1)
    num, den = np.zeros((k, k)), np.zeros(k)
    for h in range(H):
        num += (A[h] @ Sigma) ** 2
        den += np.diag(A[h] @ Sigma @ A[h].T)
    theta = (num / np.diag(Sigma)[None, :]) / den[:, None]
    return theta / theta.sum(axis=1, keepdims=True)


def dy_once(vol, exog=None, lags=DY_LAGS, H=DY_HORIZON):
    """vol columns [crypto, equity] = log GARCH volatility. Returns spillovers in %."""
    res = VAR(vol, exog=exog).fit(lags)
    th = _gfevd(res, H) * 100
    tl = _gfevd(res, H, lag_only=True) * 100
    c, e = vol.columns
    return {f"{e}->{c}": th[0, 1], f"{c}->{e}": th[1, 0],
            "TOTAL": (th[0, 1] + th[1, 0]) / 2, "NET crypto": th[1, 0] - th[0, 1],
            f"LAG {e}->{c}": tl[0, 1], f"LAG {c}->{e}": tl[1, 0],
            "LAG TOTAL": (tl[0, 1] + tl[1, 0]) / 2}


def rolling_dy(vol, exog=None, window=DY_WINDOW):
    """Each value dated at the LAST day of its window."""
    out, idx = {}, vol.index
    for end in range(window, len(idx) + 1):
        sl = slice(end - window, end)
        try:
            out[idx[end - 1]] = dy_once(vol.iloc[sl], None if exog is None else exog.iloc[sl])
        except Exception:
            pass
    return pd.DataFrame(out).T


def static_dy(vol, exog, post_start=POST_START):
    """Pre vs post subsample DY + Granger causality (lagged effects only) in each."""
    v = drop_event_day(vol)
    ex = exog.loc[v.index]
    pre = v.index < pd.Timestamp(post_start)
    c, e = v.columns
    rows = {}
    for lab, m in [("PRE", pre), ("POST", ~pre)]:
        row = dy_once(v[m], ex[m])
        fit = VAR(v[m], exog=ex[m]).fit(DY_LAGS)
        row[f"Granger p {e}->{c}"] = fit.test_causality(c, [e], kind="f").pvalue
        row[f"Granger p {c}->{e}"] = fit.test_causality(e, [c], kind="f").pvalue
        row["N"] = int(m.sum())
        rows[lab] = row
    sel = VAR(v, exog=ex).select_order(8).selected_orders
    return pd.DataFrame(rows).T, sel


# ----------------------------------------------------------------------------
# DECIDE - REMOVED in v2 (classify_outcome turned unreliable jump-test p-values into
# A / B / B' / C labels; those labels must not be presented as findings).
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# One pair
# ----------------------------------------------------------------------------
def run_pair(d, crypto, equity, tag, dy_window=DY_WINDOW, save=True, plots=True, dy_ctrl=DY_CTRL):
    ctrl = d[dy_ctrl]                                   # CHANGED (v2): no VIX by default
    cn, en = crypto.replace("r_", "").upper(), equity.replace("r_", "").upper()

    sig_c, z_c, dg_c = fit_garch(d[crypto], cn)
    sig_e, z_e, dg_e = fit_garch(d[equity], en)
    garch = pd.DataFrame([dg_c, dg_e])

    rho, dcc = fit_dcc(z_c, z_e)
    rho_roll = rolling_corr(d[crypto], d[equity])
    rho_used = rho if dcc["converged"] else rho_roll
    rho_win = None if dcc["converged"] else ROLL_CORR_WINDOW          # CHANGED (v3)
    rho_lab = "DCC rho (Fisher z)" if dcc["converged"] else "rolling rho (DCC fallback)"

    vol = pd.DataFrame({cn: np.log(sig_c), en: np.log(sig_e)})
    dyr = rolling_dy(vol, ctrl, window=dy_window)

    # CHANGED (v3): headline (+HIKE) rows first, baseline second. Every rolling series goes
    # through jump_test, which drops mixed windows and measures the jump at the first clean one.
    dy_names = [f"{en}->{cn}", f"{cn}->{en}", "TOTAL",
                f"LAG {en}->{cn}", f"LAG {cn}->{en}", "LAG TOTAL"]
    rows = []
    for spec, c_rho, c_dy in SPECS:
        rows.append(seg_summary(jump_test(rho_used, d[c_rho], RHO_HAC_LAGS, fisher=True,
                                          window=rho_win), rho_lab, spec))
        rows.append(seg_summary(jump_test(rho_roll, d[c_rho], RHO_HAC_LAGS, fisher=True,
                                          window=ROLL_CORR_WINDOW),
                                "60-day rolling rho (Fisher z)", spec))
        for nm in dy_names:
            rows.append(seg_summary(jump_test(dyr[nm], None if c_dy is None else d[c_dy],
                                              dy_window, window=dy_window), f"DY {nm}", spec))
    seg = pd.DataFrame(rows)
    seg.insert(2, "note", JUMP_NOTE)
    dys, lagsel = static_dy(vol, ctrl)

    # descriptive: mean rho pre / post
    ps = pd.Timestamp(POST_START)
    r_ = drop_event_day(rho_used)
    pre_m = r_[r_.index < ps].mean(); post_m = r_[r_.index >= ps].mean()

    if save:
        os.makedirs(OUT, exist_ok=True)
        garch.to_csv(f"{OUT}/{tag}_step1_garch.csv", index=False)
        pd.DataFrame({"rho_dcc": rho, "rho_roll60": rho_roll, f"sigma_{cn}": sig_c,
                      f"sigma_{en}": sig_e}).to_csv(f"{OUT}/{tag}_step2_series.csv")
        seg.to_csv(f"{OUT}/{tag}_step3_4_jump_tests.csv", index=False)
        dyr.to_csv(f"{OUT}/{tag}_step4_rolling_dy.csv")
        dys.to_csv(f"{OUT}/{tag}_step4_static_dy.csv")
    if plots:
        _plots(tag, cn, en, rho, rho_roll, sig_c, sig_e, dyr, dy_window)

    return {"tag": tag, "garch": garch, "dcc": dcc, "seg": seg, "dys": dys, "lagsel": lagsel,
            "rho": rho_used, "rho_win": rho_win, "vol": vol, "dyr": dyr,
            "rho_pre": pre_m, "rho_post": post_m}


def _plots(tag, cn, en, rho, rho_roll, sig_c, sig_e, dyr, w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ev = pd.Timestamp(EVENT_DAY)
    fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(sig_c, lw=0.8, label=f"{cn} σ_t"); ax[0].plot(sig_e, lw=0.8, label=f"{en} σ_t")
    ax[0].set_title("Step 1 — GARCH(1,1) conditional volatility (% per day)"); ax[0].legend()
    ax[1].plot(rho_roll, lw=0.7, alpha=0.55, label="60-day rolling ρ")
    ax[1].plot(rho, lw=1.2, label="DCC ρ_t")
    ax[1].set_title(f"Step 2 — {cn}–{en} dynamic conditional correlation"); ax[1].legend()
    for col in [f"{en}->{cn}", f"{cn}->{en}", "TOTAL"]:
        ax[2].plot(dyr[col], lw=0.9, label=col)
    ax[2].set_title(f"Step 4 — Rolling Diebold–Yilmaz spillover (%), {w}-day window, dated at window end")
    ax[2].legend()
    for a in ax:
        a.axvline(ev, color="red", ls="--", lw=1)
        a.axvspan(pd.Timestamp(HIKE_START), pd.Timestamp(HIKE_END), color="grey", alpha=0.12)  # CHANGED (v3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{tag}_charts.png", dpi=140); plt.close(fig)


# ----------------------------------------------------------------------------
# STEP 5 — Ether placebo
# ----------------------------------------------------------------------------
def placebo_test(d, res_btc, res_eth, label_btc):
    """
    Full-sample DCC paths, cut at 22 May 2024: post window 11 Jan – 22 May 2024
    (~90 trading days) has Bitcoin treated, Ether not.
    DIFF = Fisher-z(BTC) − Fisher-z(ETH): its jump nets out anything that hit all crypto.
    CHANGED (v3): headline (+HIKE) and baseline; a rolling-correlation fallback is handled by
    jump_test. The rolling DY cannot be placebo-tested: 92 post days < one 200-day window.
    """
    zb = np.arctanh(res_btc["rho"].clip(-0.999, 0.999))
    ze = np.arctanh(res_eth["rho"].clip(-0.999, 0.999))
    wb, we = res_btc["rho_win"], res_eth["rho_win"]
    wd = max([w for w in (wb, we) if w is not None], default=None)
    rows = []
    for spec, c_rho, _ in SPECS:
        ctrl = d[c_rho]
        rows += [seg_summary(jump_test(zb, ctrl, RHO_HAC_LAGS, window=wb, end=PLACEBO_END),
                             f"{label_btc} rho (Fisher z)", spec),
                 seg_summary(jump_test(ze, ctrl, RHO_HAC_LAGS, window=we, end=PLACEBO_END),
                             "ETH rho (Fisher z)", spec),
                 seg_summary(jump_test((zb - ze).dropna(), ctrl, RHO_HAC_LAGS, window=wd,
                                       end=PLACEBO_END), f"DIFF {label_btc} − ETH (DiD jump)", spec)]
    tab = pd.DataFrame(rows)
    tab.insert(2, "note", JUMP_NOTE)
    ex = d.loc[:PLACEBO_END, DY_CTRL]                   # CHANGED (v2)
    dyb, _ = static_dy(res_btc["vol"].loc[:PLACEBO_END], ex)
    dye, _ = static_dy(res_eth["vol"].loc[:PLACEBO_END], ex)
    return tab, dyb, dye


# ----------------------------------------------------------------------------
# APPROVAL PROCESS — treat filing -> ruling -> launch as the event, not one day
# ----------------------------------------------------------------------------
FILING = "2023-06-15"     # BlackRock files for IBIT; other issuers follow
RULING = "2023-08-29"     # D.C. Circuit rules for Grayscale; SEC does not appeal
PHASES = [("filing", FILING), ("ruling", RULING), ("launch", POST_START)]


def multiphase_regression(y, controls=None, hac_lags=RHO_HAC_LAGS, fisher=True):
    """
    y_t = b0 + b1*trend + SUM_k [ L_k * D_k + S_k * (trend - T_k) * D_k ] + controls + e_t
    D_k = 1 from phase date k onwards (filing, ruling, launch).
      L_k = level shift at that stage, S_k = extra slope from that stage on (per year).
    Joint Wald tests: all six process terms = 0; the three levels = 0; the three slopes = 0.
    'Cumulative slope change' = S_filing + S_ruling + S_launch = how much faster the link
    rises after the whole process than before it began.
    """
    y = y.dropna()
    if fisher:
        y = np.arctanh(y.clip(-0.999, 0.999))
    tpos = pd.Series(np.arange(len(y)) / 252.0, index=y.index)
    y = drop_event_day(y)
    t = tpos.loc[y.index]
    X = pd.DataFrame({"const": 1.0, "trend": t.values}, index=y.index)
    for nm, dte in PHASES:
        tk = tpos.iloc[tpos.index.searchsorted(pd.Timestamp(dte))]    # CHANGED (v3): was off by one at launch
        D = (y.index >= pd.Timestamp(dte)).astype(float)
        X[f"L_{nm}"] = D
        X[f"S_{nm}"] = (t.values - tk) * D
    if controls is not None:
        X = X.join(controls.reindex(y.index)).dropna()
        y = y.loc[X.index]
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    Ls = [f"L_{n}" for n, _ in PHASES]; Ss = [f"S_{n}" for n, _ in PHASES]
    row = {}
    for c in Ls + Ss:
        row[c] = m.params[c]; row[f"p({c})"] = m.pvalues[c]
    row["Wald all p"] = float(m.wald_test(", ".join(f"{c} = 0" for c in Ls + Ss),
                                          scalar=True).pvalue)
    row["Wald levels p"] = float(m.wald_test(", ".join(f"{c} = 0" for c in Ls), scalar=True).pvalue)
    row["Wald slopes p"] = float(m.wald_test(", ".join(f"{c} = 0" for c in Ss), scalar=True).pvalue)
    cs = m.t_test(" + ".join(Ss) + " = 0")
    row["cum slope chg/yr"] = float(np.squeeze(cs.effect)); row["p(cum slope)"] = float(np.squeeze(cs.pvalue))
    row["R2"] = m.rsquared; row["N"] = int(m.nobs)
    return row


def three_period_dy(vol, exog):
    """Static DY (standard + lag-only) and Granger in: PRE (to 14 Jun 2023),
    PROCESS (15 Jun 2023 – 9 Jan 2024), POST (from 11 Jan 2024)."""
    v = drop_event_day(vol); ex = exog.loc[v.index]
    c, e = v.columns
    masks = [("PRE (to 14 Jun 2023)", v.index < pd.Timestamp(FILING)),
             ("PROCESS (15 Jun 2023 – 9 Jan 2024)",
              (v.index >= pd.Timestamp(FILING)) & (v.index < pd.Timestamp(POST_START))),
             ("POST (from 11 Jan 2024)", v.index >= pd.Timestamp(POST_START))]
    rows = {}
    for lab, m_ in masks:
        r = dy_once(v[m_], ex[m_])
        fit = VAR(v[m_], exog=ex[m_]).fit(DY_LAGS)
        r[f"Granger p {e}->{c}"] = fit.test_causality(c, [e], kind="f").pvalue
        r[f"Granger p {c}->{e}"] = fit.test_causality(e, [c], kind="f").pvalue
        r["N"] = int(m_.sum())
        rows[lab] = r
    return pd.DataFrame(rows).T


def approval_process_tests(d, res, dy_window=DY_WINDOW):
    """
    (1) DONUT: drop the whole process window (15 Jun 2023 – 10 Jan 2024) and compare the
        period before the filing with the period after the launch. Anticipation can no
        longer blur the break. For rolling DY, every window containing ANY process-window
        day is dropped too (windows ending 15 Jun 2023 up to launch + window − 1).
    (2) MULTI-PHASE: separate level / slope terms at filing, ruling and launch (DCC rho).
    (3) THREE-PERIOD static DY + Granger: pre / process / post.
    CHANGED (v3): headline (+HIKE) first; rolling series go through jump_test.
    """
    cn, en = res["vol"].columns
    dyr = res["dyr"]
    rows = []
    for spec, c_rho, c_dy in SPECS:
        rows.append(seg_summary(jump_test(res["rho"], d[c_rho], RHO_HAC_LAGS, fisher=True,
                                          window=res["rho_win"], donut_from=FILING),
                                "DONUT DCC rho (Fisher z)", spec))
        for nm in [f"{en}->{cn}", f"{cn}->{en}", "TOTAL",
                   f"LAG {en}->{cn}", f"LAG {cn}->{en}", "LAG TOTAL"]:
            rows.append(seg_summary(jump_test(dyr[nm], None if c_dy is None else d[c_dy],
                                              dy_window, window=dy_window, donut_from=FILING),
                                    f"DONUT DY {nm}", spec))
    donut = pd.DataFrame(rows)
    donut.insert(2, "note", JUMP_NOTE)                  # CHANGED (v2)
    mp = pd.DataFrame([{"spec": spec, **multiphase_regression(res["rho"], d[c_rho])}
                       for spec, c_rho, _ in SPECS])
    tp = three_period_dy(res["vol"], d[DY_CTRL])        # CHANGED (v2)
    donut.to_csv(f"{OUT}/process_donut_tests.csv", index=False)
    mp.to_csv(f"{OUT}/process_multiphase_rho.csv", index=False)
    tp.to_csv(f"{OUT}/process_three_period_dy.csv")
    return donut, mp, tp


# ----------------------------------------------------------------------------
# ROBUSTNESS
# ----------------------------------------------------------------------------
def robustness(d, main):
    rows = []
    for crypto, equity, w, lab in [("r_btc", "r_ndx", DY_WINDOW, "XBTUSD instead of BRRNY"),
                                   ("r_brrny", "r_qqq", DY_WINDOW, "QQQ instead of NDX"),
                                   ("r_brrny", "r_ndxe", DY_WINDOW, "Equal-weighted NDX"),
                                   ("r_brrny", "r_ndx", 150, "DY window 150"),
                                   ("r_brrny", "r_ndx", 250, "DY window 250"),
                                   ("r_brrny", "r_ndx", DY_WINDOW, "DY with VIX control")]:
        res = run_pair(d, crypto, equity, f"robust_{lab.replace(' ', '_')}", dy_window=w,
                       save=False, plots=False,
                       dy_ctrl=DY_CTRL_VIX if "VIX" in lab else DY_CTRL)   # CHANGED (v2)
        for _, r in res["seg"].iterrows():
            rows.append({"run": lab, **r.to_dict()})    # CHANGED (v3): 'run' (the row's own 'spec' is kept)
    rob = pd.DataFrame(rows)
    # event-date check on the main DCC path
    # CHANGED (v3): headline first; the no-news placebo date uses PRE-ETF data only, so its
    # 'after' segment no longer contains the real ETF period.
    ev_rows = []
    for spec, c_rho, _ in SPECS:
        for dte, lab, end in [(INTIME_PLACEBO[0], "placebo date (no news), pre-ETF data only",
                               INTIME_PLACEBO[1]),
                              ("2023-06-15", "BlackRock filing", None),
                              ("2023-08-29", "Grayscale ruling", None),
                              (POST_START, "actual ETF launch", None)]:
            m = jump_test(main["rho"], d[c_rho], RHO_HAC_LAGS, fisher=True, window=main["rho_win"],
                          post_start=dte, end=end)
            ev_rows.append({"event": f"{dte} {lab}", **seg_summary(m, "DCC rho", spec)})
    return rob, pd.DataFrame(ev_rows)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    d = load_clean(a.data)
    os.makedirs(OUT, exist_ok=True)

    ps = pd.Timestamp(POST_START)
    L = [f"Sample {d.index[0].date()} to {d.index[-1].date()}, N = {len(d)}; "
         f"pre N = {(d.index < pd.Timestamp(EVENT_DAY)).sum()}, post N = {(d.index >= ps).sum()} "
         f"(10 Jan 2024 dropped from jump tests)",
         f"HEADLINE specification = +HIKE (hiking-cycle dummy {HIKE_START} to {HIKE_END}); "
         f"baseline = robustness. Rolling series: jump measured at the first clean window.\n"]

    main_res = run_pair(d, "r_brrny", "r_ndx", "MAIN_BRRNY_NDX")
    eth_res = run_pair(d, "r_eth", "r_ndx", "ETH_NDX_full", plots=False)
    xbt_res = run_pair(d, "r_btc", "r_ndx", "XBT_NDX_full", save=False, plots=False)

    for res in [main_res, eth_res]:
        if res is eth_res:                                                # CHANGED (v3)
            L.append("NOTE: ETH_NDX_full includes Ether's own ETF period (from 23 May 2024): "
                     "context only, NOT placebo evidence (placebo = STEP 5).")
        L += [f"===== {res['tag']} =====",
              "STEP 1 GARCH(1,1)-t:", res["garch"].round(4).to_string(index=False),
              "STEP 2 DCC: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in res["dcc"].items()),
              f"  mean rho pre = {res['rho_pre']:.3f}, post = {res['rho_post']:.3f}",
              f"STEP 3/4 jump tests ({JUMP_NOTE}):", res["seg"].drop(columns="note").round(4).to_string(index=False),
              "STEP 4 static DY (%) + Granger p:", res["dys"].round(3).to_string(),
              f"VAR lag selection: {res['lagsel']}",
              "STEP 4 note: standard DY = overall connectedness (includes same-day co-movement);",
              "  only LAG-ONLY DY and Granger speak to direction. Spillover controls exclude VIX.\n"]

    donut, mp, tp = approval_process_tests(d, main_res)
    L += ["===== APPROVAL PROCESS: DONUT (drop 15 Jun 2023 – 10 Jan 2024) =====",
          donut.drop(columns="note").round(4).to_string(index=False),
          "===== APPROVAL PROCESS: MULTI-PHASE on DCC rho (filing / ruling / launch) =====",
          mp.round(4).T.to_string(),
          "===== APPROVAL PROCESS: three-period static DY (%) + Granger p =====",
          tp.round(3).to_string(), ""]

    # Placebo: main version (BRRNY vs ETH) and like-for-like timing (XBTUSD vs XETUSD)
    for btc_res, lab in [(main_res, "BRRNY"), (xbt_res, "XBTUSD")]:
        tab, dyb, dye = placebo_test(d, btc_res, eth_res, lab)
        tab.to_csv(f"{OUT}/step5_placebo_{lab}.csv", index=False)
        L += [f"===== STEP 5 PLACEBO ({lab} vs ETH, to {PLACEBO_END}) =====",
              tab.drop(columns="note").round(4).to_string(index=False),
              f"Static DY + Granger {lab}:", dyb.round(3).to_string(),
              "Static DY + Granger ETH:", dye.round(3).to_string(), ""]

    if a.robust:
        rob, ev = robustness(d, main_res)
        rob.to_csv(f"{OUT}/robustness_specs.csv", index=False)
        ev.to_csv(f"{OUT}/robustness_event_dates.csv", index=False)
        L += ["===== ROBUSTNESS: alternative specifications =====",
              rob.drop(columns="note").round(4).to_string(index=False),
              "===== ROBUSTNESS: event dates (DCC rho) =====",
              ev.round(4).to_string(index=False)]

    txt = "\n".join(L)
    open(f"{OUT}/summary.txt", "w", encoding="utf-8").write(txt)    # CHANGED (v3): utf-8 (Windows-safe)
    print(txt)


if __name__ == "__main__":
    main()
