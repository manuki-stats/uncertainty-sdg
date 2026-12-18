"""Diagnose-then-correct: does a bootstrap-estimated fit-variance factor repair
the width of a single-fit release? Exploratory analysis for the paper; reads
existing raw results only, runs no generator, writes nothing under results/raw.

For each replication and estimand the data holder is assumed to have, privately,
the K bootstrap fits of Step 4, and to publish only the scalar

    kappa4_hat = b_4 / u_bar_4        (between-file / mean within-file variance)

alongside a release from ONE fit (the Step-1 file, or the m Step-2 files).
Under an efficient plug-in fit kappa4 = 1 + r; the bootstrap ratio of the thesis
is rho_hat = (kappa4_hat - 1) / r.

Corrected releases evaluated (all against the cell's own target):

  single file, naive          T = u_1                       normal quantile (= Step 1)
  single file, T_s            T = (r + 1) u_1               normal (Raab et al.'s rule, m = 1)
  single file, corrected      T = max(kappa4_hat, 1) u_1    t with K - 1 df
                              [ = (r * rho_hat + 1) u_1: T_s with rho = 1 replaced by rho_hat ]
  single file, corrected k2   T = (kappa4_hat - 1 + kappa2_hat) u_1, floored at u_1,
                              t with K - 1 df; kappa2_hat = b_2 / u_bar_2 from the
                              same fit's m files (record noise not assumed = 1)
  m files, T_alt              T = r u_bar_2 + b_2 / m       (= Step 2, as in the thesis)
  m files, corrected          T = (kappa4_hat - 1) u_bar_2 + b_2 / m, floored at b_2 / m,
                              Satterthwaite df from the K - 1 and m - 1 df parts
  Step 4, T_alt               the bootstrap ensemble itself, for reference

kappa4_hat and the release come from the same confidential sample in each
replication, as they would in practice, so their dependence is included.

Usage (from the repository root, laptop or cluster, any environment with the
harness installed):

  python scripts/diag_correct.py                       # all population-target cells below
  python scripts/diag_correct.py --cells tvae acs_tvae # a subset

Output: results/summary/diag_correct.csv (one row per cell x estimand x release)
and results/summary/diag_correct_reps.csv.gz (per replication, for follow-ups).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ExperimentConfig                       # noqa: E402
from src.evaluation.metrics import wilson_interval            # noqa: E402
from src.results_io import read_cell, read_cell_files         # noqa: E402

CELLS = ["oracle_plugin", "synthpop_plugin", "tvae", "ctgan", "tabpfn",
         "acs_synthpop_plugin", "acs_tvae", "acs_ctgan", "acs_tabpfn"]
OUT = Path("results/summary")


def _interval(est, var, df, alpha):
    var = np.asarray(var, dtype=float)
    df = np.asarray(df, dtype=float)
    crit = np.where(np.isfinite(df), stats.t.ppf(1 - alpha / 2, np.where(np.isfinite(df), df, 1)),
                    stats.norm.ppf(1 - alpha / 2))
    half = crit * np.sqrt(var)
    return est - half, est + half


def per_rep(cfg: ExperimentConfig) -> pd.DataFrame:
    h = cfg.hash()
    files = read_cell_files(cfg.name, h)
    # targets from the result rows (population truth, or q_org for sample-target cells)
    res = read_cell(cfg.name, h)
    tgt = (res[res.step == 1].drop_duplicates(["rep", "estimand"])
           .set_index(["rep", "estimand"])["target_value"])

    def agg(step):
        g = files[files.step == step].groupby(["rep", "estimand"])
        return pd.DataFrame({"qbar": g.q.mean(), "b": g.q.var(ddof=1),
                             "ubar": g.u.mean(), "n": g.q.size()})

    s1 = files[files.step == 1].set_index(["rep", "estimand"])[["q", "u"]]
    s2, s4 = agg(2), agg(4)
    d = (s1.join(s2.add_suffix("_2"), how="inner").join(s4.add_suffix("_4"), how="inner")
         .join(tgt, how="inner").reset_index())
    d = d[(d.n_2 == cfg.m) & (d.n_4 == cfg.K)]            # complete replications only
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["q", "u", "b_2", "ubar_2", "b_4", "ubar_4"])

    r, m, K, a = cfg.r, cfg.m, cfg.K, cfg.alpha
    d["kappa2"] = d.b_2 / d.ubar_2
    d["kappa4"] = d.b_4 / d.ubar_4
    d["rho_hat"] = (d.kappa4 - 1) / r

    inf = np.full(len(d), np.inf)
    rel = {}
    rel["single_naive"] = (d.q, d.u, inf)
    rel["single_Ts"] = (d.q, (r + 1) * d.u, inf)
    rel["single_corrected"] = (d.q, np.maximum(d.kappa4, 1) * d.u, np.full(len(d), K - 1.0))
    rel["single_corrected_k2"] = (d.q, np.maximum(d.kappa4 - 1 + d.kappa2, 1) * d.u,
                                  np.full(len(d), K - 1.0))
    t2 = r * d.ubar_2 + d.b_2 / m
    df2 = np.where(d.b_2 > 0, (m - 1) * (1 + r * d.ubar_2 / (d.b_2 / m)) ** 2, np.inf)
    rel["m_Talt"] = (d.qbar_2, t2, df2)
    fit_part = np.maximum(d.kappa4 - 1, 0) * d.ubar_2
    tc = fit_part + d.b_2 / m
    # Satterthwaite: the fit part's noise is that of kappa4_hat * u_bar (chi2 with K - 1 df);
    # subtracting the record-noise constant removes none of it. b_2 is chi2 with m - 1 df.
    den = (d.kappa4 * d.ubar_2) ** 2 / (K - 1) + (d.b_2 / m) ** 2 / (m - 1)
    # df floored at 1 (my choice): near an efficient fit the Satterthwaite df collapses
    # towards 0, which is the rule's real weakness there, but t quantiles below 1 df are absurd.
    rel["m_corrected"] = (d.qbar_2, tc, np.maximum(np.where(den > 0, tc ** 2 / den, np.inf), 1.0))
    t4 = r * d.ubar_4 + d.b_4 / K
    df4 = np.where(d.b_4 > 0, (K - 1) * (1 + r * d.ubar_4 / (d.b_4 / K)) ** 2, np.inf)
    rel["step4_Talt"] = (d.qbar_4, t4, df4)

    out = []
    for name, (est, var, df) in rel.items():
        lo, hi = _interval(np.asarray(est), var, df, a)
        out.append(pd.DataFrame({
            "cell": cfg.name, "rep": d.rep.values, "estimand": d.estimand.values,
            "release": name, "estimate": np.asarray(est), "variance": np.asarray(var),
            "df": np.asarray(df, dtype=float), "target": d.target_value.values,
            "covered": (lo <= d.target_value.values) & (d.target_value.values <= hi),
            "width": hi - lo, "rho_hat": d.rho_hat.values, "kappa2": d.kappa2.values}))
    return pd.concat(out, ignore_index=True)


def summarise(reps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, est, release), g in reps.groupby(["cell", "estimand", "release"], sort=False):
        n, hits = len(g), int(g.covered.sum())
        lo, hi = wilson_interval(hits, n)
        err = g.estimate - g.target
        sd = err.std(ddof=1)
        rows.append({"cell": cell, "estimand": est, "release": release, "R": n,
                     "coverage": hits / n, "wilson_lo": lo, "wilson_hi": hi,
                     "var_ratio": g.variance.mean() / err.var(ddof=1),
                     "bias_sd": err.mean() / sd, "median_width": g.width.median(),
                     "median_df": g.df.median(),
                     "rho_hat_mean": g.rho_hat.mean(), "rho_hat_sd": g.rho_hat.std(ddof=1)})
    s = pd.DataFrame(rows)
    ref = s[s.release == "step4_Talt"].set_index(["cell", "estimand"])["median_width"]
    s["width_vs_step4"] = s.median_width / s.set_index(["cell", "estimand"]).index.map(ref)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=CELLS)
    args = ap.parse_args()
    reps = []
    for name in args.cells:
        cfg = ExperimentConfig.from_yaml(f"configs/{name}.yaml")
        if not {1, 2, 4} <= set(cfg.steps):
            print(f"{name}: needs Steps 1, 2 and 4, skipped")
            continue
        try:
            reps.append(per_rep(cfg))
            print(f"{name}: {reps[-1].rep.nunique()} replications")
        except FileNotFoundError as e:
            print(f"{name}: {e}, skipped")
    if not reps:
        sys.exit("no cells read")
    reps = pd.concat(reps, ignore_index=True)
    s = summarise(reps)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "diag_correct.csv", index=False)
    reps.to_csv(OUT / "diag_correct_reps.csv.gz", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(s[["cell", "estimand", "release", "R", "coverage", "wilson_lo", "wilson_hi",
                 "var_ratio", "bias_sd", "median_df", "width_vs_step4"]].to_string(index=False))


if __name__ == "__main__":
    main()