"""Seeding, device selection and evaluation metrics."""
import os, random, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, brier_score_loss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref="auto"):
    import torch
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def ece_score(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "n": int(len(y)),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "bacc": np.nanmean([sens, spec]),
        "sens": sens,
        "spec": spec,
        "f1": f1_score(y, yhat, zero_division=0),
        "brier": brier_score_loss(y, p),
        "ece": ece_score(y, p),
    }


def bootstrap_ci(y, p, metric="auc", n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI over subjects."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(compute_metrics(y[i], p[i])[metric])
    if not vals:
        return (np.nan, np.nan)
    return (float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2))))


def summarize_predictions(pred_df, group_cols=("protocol", "model"), n_boot=1000):
    """pred_df columns: protocol, model, seed, subject, y, prob.
    Metrics are computed on pooled out-of-fold predictions per seed, then mean +- sd over seeds.
    The 95% CI is a subject-level bootstrap on seed-averaged probabilities."""
    rows = []
    for keys, g in pred_df.groupby(list(group_cols)):
        per_seed = [compute_metrics(gs["y"], gs["prob"]) for _, gs in g.groupby("seed")]
        ms = pd.DataFrame(per_seed)
        avg = g.groupby("subject").agg(y=("y", "first"), prob=("prob", "mean"))
        lo, hi = bootstrap_ci(avg["y"], avg["prob"], "auc", n=n_boot)
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        for c in ["auc", "bacc", "sens", "spec", "f1", "ece"]:
            row[c] = ms[c].mean()
            row[c + "_sd"] = ms[c].std(ddof=0)
        row["auc_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        row["n_subjects"] = avg.shape[0]
        row["n_seeds"] = len(per_seed)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(list(group_cols)).reset_index(drop=True)


def subgroup_table(pred_df, meta, group_col, models=None):
    """Metrics per subgroup (e.g. sex, age band) on seed-averaged predictions."""
    rows = []
    df = pred_df if models is None else pred_df[pred_df.model.isin(models)]
    for (proto, model), g in df.groupby(["protocol", "model"]):
        avg = g.groupby("subject").agg(y=("y", "first"), prob=("prob", "mean")).join(meta[[group_col]], how="left")
        for val, gg in avg.groupby(group_col):
            m = compute_metrics(gg["y"], gg["prob"])
            rows.append({"protocol": proto, "model": model, group_col: val, **m})
    return pd.DataFrame(rows)


class Timer:
    def __enter__(self):
        self.t = time.time(); return self
    def __exit__(self, *a):
        self.dt = time.time() - self.t


# ---------------------------------------------------------------- v2 evaluation (fixes)
def _mann_whitney_u(pos, neg):
    """Number of (pos > neg) pairs + 0.5 * ties, via ranks."""
    from scipy.stats import rankdata
    allv = np.concatenate([pos, neg])
    r = rankdata(allv)
    return r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2


def stratified_auc(y, s, strata):
    """AUC over pairs (ASD, control) taken only WITHIN the same stratum (e.g. site).
    Removes the shortcut of separating sites that differ in ASD prevalence. Equals the
    ordinary AUC when there is a single stratum."""
    y, s, strata = np.asarray(y), np.asarray(s, dtype=float), np.asarray(strata)
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        if len(pos) and len(neg):
            num += _mann_whitney_u(pos, neg)
            den += len(pos) * len(neg)
    return num / den if den else np.nan


def balanced_metrics(y, score, thr=0.0):
    y = np.asarray(y).astype(int); yhat = (np.asarray(score) > thr).astype(int)
    sens = (yhat[y == 1] == 1).mean() if (y == 1).any() else np.nan
    spec = (yhat[y == 0] == 0).mean() if (y == 0).any() else np.nan
    return dict(sens=sens, spec=spec, bacc=np.nanmean([sens, spec]))


def cluster_bootstrap(df, stat, cluster="site", n=2000, seed=0, alpha=0.05):
    """Resample whole clusters (sites) with replacement: the right uncertainty when the claim is
    about new sites. stat(df) -> float."""
    rng = np.random.default_rng(seed)
    groups = {g: d for g, d in df.groupby(cluster)}
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        parts = []
        for j, i in enumerate(pick):
            d = groups[keys[i]].copy()
            d[cluster] = f"{keys[i]}#{j}"       # duplicated sites stay separate strata
            parts.append(d)
        v = stat(pd.concat(parts, ignore_index=True))
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def strata_col(df):
    """Stratum = site within repeat (a subject can be tested in several repeats)."""
    return df["site"].astype(str) + "|" + df["rep"].astype(str)


def _site_U(d, score_col="score"):
    """Per site: sum over (site, repeat) strata of Mann-Whitney U and of positive x negative pairs."""
    st = strata_col(d)
    U, P = {}, {}
    for g, dd in d.groupby(st):
        pos, neg = dd.loc[dd.y == 1, score_col].values, dd.loc[dd.y == 0, score_col].values
        if len(pos) and len(neg):
            site = dd["site"].iloc[0]
            U[site] = U.get(site, 0.0) + _mann_whitney_u(pos, neg)
            P[site] = P.get(site, 0.0) + len(pos) * len(neg)
    keys = sorted(P)
    return np.array([U[k] for k in keys]), np.array([P[k] for k in keys]), keys


def _boot_ratio(U_list, P, n, seed, alpha=0.05):
    """Site-cluster bootstrap of sum(U)/sum(P) (or a difference of such ratios), fast."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(P), size=(n, len(P)))
    Ps = P[idx].sum(1)
    vals = [U[idx].sum(1) / Ps for U in U_list]
    v = vals[0] if len(vals) == 1 else vals[0] - vals[1]
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def summarize_v2(pred, n_boot=2000, seed=0):
    """pred columns: protocol, method, rep, subject, site, y, score [, prob, thr].
    Primary: site-stratified AUC (pairs only within the same site and repeat), CI from a
    site-cluster bootstrap (whole sites resampled)."""
    rows = []
    for (proto, meth), d in pred.groupby(["protocol", "method"]):
        U, P, _ = _site_U(d)
        point = U.sum() / P.sum()
        lo, hi = _boot_ratio([U], P, n_boot, seed)
        per_rep = [stratified_auc(g["y"], g["score"], strata_col(g)) for _, g in d.groupby("rep")]
        bm = balanced_metrics(d["y"], d["score"], d["thr"].iloc[0] if "thr" in d else 0.0)
        row = dict(protocol=proto, method=meth, auc_strat=point, ci_lo=lo, ci_hi=hi,
                   auc_strat_sd_reps=float(np.std(per_rep)) if len(per_rep) > 1 else np.nan,
                   auc_pooled=float(roc_auc_score(d["y"], d["score"])), **bm,
                   n_obs=len(d), n_sites=d["site"].nunique(), n_reps=d["rep"].nunique())
        if "prob" in d and d["prob"].notna().all():
            row["ece"] = ece_score(d["y"], d["prob"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["protocol", "auc_strat"], ascending=[True, False]).reset_index(drop=True)


def paired_delta(pred, a, b, protocol, n_boot=2000, seed=0):
    """Site-cluster bootstrap CI for stratified AUC(a) - stratified AUC(b) on the same subjects."""
    d = pred[(pred.protocol == protocol) & pred.method.isin([a, b])]
    wide = d.pivot_table(index=["rep", "subject", "site", "y"], columns="method", values="score").dropna().reset_index()
    Ua, Pa, ka = _site_U(wide, a)
    Ub, Pb, kb = _site_U(wide, b)
    assert ka == kb and np.allclose(Pa, Pb)
    lo, hi = _boot_ratio([Ua, Ub], Pa, n_boot, seed)
    return dict(protocol=protocol, a=a, b=b, delta=float(Ua.sum() / Pa.sum() - Ub.sum() / Pb.sum()),
                ci_lo=lo, ci_hi=hi, n=len(wide), n_sites=len(ka))
