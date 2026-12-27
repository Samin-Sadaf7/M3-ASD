"""Figures and tables for the v2 (FedSS) experiments."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .report import SERIES, INK, INK2, MUTED, _save

LABELS = {
    "fedss_full": "FedSS (proposed)", "fedss_no_y": "FedSS - no prevalence term",
    "fedss_site_only": "FedSS - site centring only", "fedss_no_adjust": "FedSS - no adjustment",
    "fedss_no_unit": "FedSS - no normalisation", "fedss_screen": "FedSS - screening instead of JL",
    "nn_fedavg": "MLP FedAvg", "nn_fedavg_c": "MLP FedAvg-C (top-10%, 8-bit)",
    "nn_centralized": "MLP pooled (reference)", "nn_local": "MLP site-local",
    "nn_fedavg_adj": "MLP FedAvg on FedSS-adjusted inputs",
}


def label(m):
    base, _, mode = m.partition("|")
    return LABELS.get(base, base) + (f" [{mode}]" if mode else "")


def forest(summary, protocol, path=None, title=None):
    d = summary[summary.protocol == protocol].sort_values("auc_strat")
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(d) + 1.1))
    for i, (_, r) in enumerate(d.iterrows()):
        c = SERIES[1] if r["method"].startswith("fedss_full") else (SERIES[0] if r["method"].startswith("fedss") else INK2)
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=1.6)
        ax.plot(r.auc_strat, i, "o", color=c, ms=6, mec="white", mew=1.2)
        ax.text(r.ci_hi + 0.008, i, f"{r.auc_strat:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([label(m) for m in d["method"]])
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xlabel("Site-stratified ROC AUC (95% CI: site-cluster bootstrap)")
    ax.set_title(title or protocol, loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def dp_curves(summary, path=None):
    d = summary[summary.protocol == "in_fed_dp"].copy()
    if d.empty:
        return
    d["K"] = d.method.str.extract(r"_K(\d+)_").astype(int)
    d["eps"] = d.method.str.extract(r"_eps([\d.inf]+)$")[0].astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    xs = sorted(d.eps.unique(), key=lambda e: (np.isinf(e), e))
    pos = {e: i for i, e in enumerate(xs)}
    for c, (K, g) in zip(SERIES, d.groupby("K")):
        g = g.sort_values("eps", key=lambda s: s.map(pos))
        x = g.eps.map(pos)
        ax.fill_between(x, g.ci_lo, g.ci_hi, color=c, alpha=0.12, lw=0)
        ax.plot(x, g.auc_strat, color=c, marker="o", ms=5, lw=2, label=f"K = {K}")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(["no DP" if np.isinf(e) else f"{e:g}" for e in xs])
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xlabel("Privacy budget epsilon (delta = 1e-5), subject-level")
    ax.set_ylabel("Site-stratified AUC (in-federation)")
    ax.set_title("Privacy-utility: smaller projections survive stronger privacy", loc="left", color=INK)
    ax.legend(frameon=False)
    _save(fig, path)


def comm_vs_auc(summary, comm, path=None):
    s = summary[summary.protocol == "in_fed"].set_index("method")
    rows = []
    for _, r in comm.iterrows():
        if r["method"] in s.index:
            rows.append(dict(method=r["method"], MB=r["MB_up"], auc=s.loc[r["method"], "auc_strat"],
                             lo=s.loc[r["method"], "ci_lo"], hi=s.loc[r["method"], "ci_hi"],
                             rounds=int(r["rounds"])))
    d = pd.DataFrame(rows)
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for _, r in d.iterrows():
        c = SERIES[1] if r.method == "fedss_full" else (SERIES[0] if r.method.startswith("fedss") else INK2)
        ax.errorbar(r.MB, r.auc, yerr=[[r.auc - r.lo], [r.hi - r.auc]], fmt="o", color=c, ms=6, mec="white", capsize=2)
        ax.annotate(f"{label(r.method)} ({r.rounds} rnd)", (r.MB, r.auc), xytext=(5, 4),
                    textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log"); ax.set_xlabel("Total uplink, all sites (MB, log scale)")
    ax.set_ylabel("Site-stratified AUC (in-federation)")
    ax.set_title("Accuracy vs communication", loc="left", color=INK)
    _save(fig, path)


def onboarding_panel(summary, em, path=None):
    d = summary[(summary.protocol == "new_site") & summary.method.str.startswith("fedss_full|")]
    b = summary[summary.protocol == "new_site_batch"]
    d = pd.concat([d, b])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    names = [label(m) for m in d["method"]]
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["bacc"], 0.4, color=SERIES[0], label="balanced accuracy")
    if "ece" in d:
        ax.bar(x + 0.2, d["ece"].fillna(0), 0.4, color=SERIES[1], label="ECE (lower is better)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    ax.set_title("New-site onboarding: thresholds and calibration", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7); ax.grid(axis="x", visible=False)
    ax = axes[1]
    if not em.empty:
        ax.scatter(em.true_prev, em.em_prev, s=np.clip(em.n, 10, 120), color=SERIES[0], alpha=0.8, edgecolor="white")
        ax.plot([0.2, 0.75], [0.2, 0.75], color=INK2, ls="--", lw=1)
        ax.axhline(em.train_prev.mean(), color=MUTED, lw=1)
        mae = np.abs(em.true_prev - em.em_prev).mean()
        mae0 = np.abs(em.true_prev - em.train_prev).mean()
        ax.set_title(f"Prevalence at unseen sites: MAE {mae:.3f} (EM) vs {mae0:.3f} (training prior)",
                     loc="left", color=INK, fontsize=8)
        ax.set_xlabel("True ASD fraction at held-out site"); ax.set_ylabel("MAP-EM estimate (no labels)")
    _save(fig, path)


def k_sweep(summary, path=None):
    d = summary[summary.protocol == "in_fed_Ksweep"].copy()
    if d.empty:
        return
    d["K"] = d.method.str.extract(r"_K(\d+)_").astype(int)
    g = d.groupby("K")["auc_strat"].agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.fill_between(g.K, g["min"], g["max"], color=SERIES[0], alpha=0.15, lw=0, label="range over JL seeds")
    ax.plot(g.K, g["mean"], color=SERIES[0], marker="o", lw=2, label="mean over JL seeds")
    ax.set_xscale("log", base=2); ax.set_xlabel("Projection dimension K"); ax.set_ylabel("Site-stratified AUC")
    ax.set_title("Sensitivity to K and to the random projection", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def latex_table(summary, protocol, path, methods=None):
    d = summary[summary.protocol == protocol]
    if methods:
        d = d[d.method.isin(methods)]
    d = d.assign(Method=d.method.map(label),
                 AUC=d.apply(lambda r: f"{r.auc_strat:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1))
    cols = ["Method", "AUC", "bacc", "sens", "spec"] + (["ece"] if "ece" in d and d["ece"].notna().any() else [])
    t = d[cols].rename(columns={"bacc": "BAcc", "sens": "Sens", "spec": "Spec", "ece": "ECE"})
    with open(path, "w") as f:
        f.write(t.to_latex(index=False, float_format="%.3f"))
    return t
