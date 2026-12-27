"""v2 experiments: FedSS (one-shot sufficient-statistic FL) vs fixed neural FL baselines.

Evaluation fixes over v1:
  * primary metric = site-stratified AUC (pairs only within a site), CI from a site-cluster bootstrap;
  * repeated in-federation splits and ALL 20 leave-one-site-out folds;
  * every model selected the same way (validation loss inside the training sites), never on test;
  * the site-local baseline screens features with its own data only;
  * motion diagnostics (score-FD correlation within class, FD-stratified AUC).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

from .utils import set_seed, get_device, Timer, stratified_auc
from .data_abide import correlation_matrices, upper_tri
from .fedss import (FedSS, jl_matrix, unit_rows, public_covariates, sigma_for_eps, eps_from_sigma,
                    secure_sum, centralized_lda_check, design, D_SCALE)
from .federated import (federated_screening, local_screening, run_fl, run_centralized,
                        predict_sets, StudentMLP)
from .train import fit, predict


def site_splits(meta, test_frac, seed):
    tr, te = [], []
    for s, g in meta.reset_index(drop=True).groupby("site"):
        idx = g.index.values
        try:
            a, b = train_test_split(idx, test_size=test_frac, stratify=g["y"].values, random_state=seed)
        except ValueError:
            a, b = train_test_split(idx, test_size=test_frac, random_state=seed)
        tr.append(a); te.append(b)
    return np.concatenate(tr), np.concatenate(te)


class Recorder:
    def __init__(self, meta):
        self.rows, self.meta = [], meta

    def add(self, protocol, method, rep, idx, score, prob=None, thr=0.0, extra=None):
        for j, i in enumerate(idx):
            r = dict(protocol=protocol, method=method, rep=rep, subject=self.meta.index[i],
                     site=self.meta["site"].iloc[i], y=int(self.meta["y"].iloc[i]), score=float(score[j]),
                     prob=np.nan if prob is None else float(prob[j]), thr=thr,
                     fd=float(self.meta["mean_fd"].iloc[i]))
            if extra:
                r.update(extra)
            self.rows.append(r)

    def df(self):
        return pd.DataFrame(self.rows)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------ FedSS runs
FEDSS_VARIANTS = {
    # name: (proj, adjust, unit)
    "fedss_full":      ("jl", "full", True),       # proposed
    "fedss_no_y":      ("jl", "site_cov", True),   # site + covariates, prevalence-biased centres
    "fedss_site_only": ("jl", "site", True),       # plain site-mean centring
    "fedss_no_adjust": ("jl", "none", True),
    "fedss_no_unit":   ("jl", "full", False),
    "fedss_screen":    ("screen", "full", True),   # supervised screening instead of JL (not DP-able)
}


def _fit_fedss(name, Zpre, vec, y, sites, cov, tr, K, sigma=0.0, seed=0, rng_seed=0):
    """Zpre = R^T x for the public projection (computed once). Returns (model, input matrix)."""
    proj, adjust, unit = FEDSS_VARIANTS[name]
    if proj == "jl":
        m = FedSS(K=K, adjust=adjust, unit=unit, sigma=sigma, seed=seed, rng_seed=rng_seed, proj="pre")
        return m.fit(Zpre, y, sites, cov, tr), Zpre
    m = FedSS(K=K, adjust=adjust, unit=unit, sigma=sigma, seed=seed, rng_seed=rng_seed, proj="screen")
    return m.fit(vec, y, sites, cov, tr), vec


def run_v2(cfg, ts_list, meta, log=print):
    device = get_device(cfg.device)
    vec, _ = upper_tri(correlation_matrices(ts_list))
    vec = vec.astype(np.float32)
    y = meta["y"].values.astype(int)
    sites = meta["site"].values
    cov = public_covariates(meta)
    E = vec.shape[1]
    rec = Recorder(meta)
    checks, comm, em_rows, dp_rows, stab = [], [], [], [], []

    log("projecting connectomes (public Rademacher JL maps) ...")
    Zcache = {}
    for K in sorted(set([cfg.v2_K] + list(cfg.v2_K_sweep) + list(cfg.v2_dp_K))):
        for js in range(cfg.v2_jl_seeds if K in cfg.v2_K_sweep else 1):
            Zcache[(K, js)] = vec @ jl_matrix(E, K, seed=1000 + js)
    Z = Zcache[(cfg.v2_K, 0)]

    # ======================= protocol 1: in-federation, repeated splits =======================
    for rep in range(cfg.v2_repeats):
        tr, te = site_splits(meta, cfg.fl_test_frac, cfg.seed + rep)
        with Timer() as tm:
            for name in cfg.v2_fedss_variants:
                m, X = _fit_fedss(name, Z, vec, y, sites, cov, tr, cfg.v2_K)
                lb = m.logit_balanced(X[te], sites[te], cov[te])
                prior = np.array([m.site_prev[s] for s in sites[te]])
                rec.add("in_fed", name, rep, te, lb, _sigmoid(lb + np.log(prior / (1 - prior))))
                if rep == 0:
                    comm.append(dict(method=name, rounds=2 if m.Theta is not None else 1,
                                     MB_up=m.bytes_up / 1e6, **{k: v for k, v in m.edge_package(E).items()}))
                if name == "fedss_full":
                    Xadj = m._resid(Z, sites, cov).astype(np.float32)   # all sites are training sites here
                if name == "fedss_full" and rep == 0:
                    ck = centralized_lda_check(m, Z, y, sites, cov, tr)
                    checks.append(dict(check="federated == centralised (non-DP)", **ck))
                    q = m.quantized_copy()
                    lq = q.logit_balanced(X[te], sites[te], cov[te])
                    checks.append(dict(check="int8 edge weights", auc_fp32=stratified_auc(y[te], lb, sites[te]),
                                       auc_int8=stratified_auc(y[te], lq, sites[te])))
            for K in cfg.v2_K_sweep:
                for js in range(cfg.v2_jl_seeds):
                    m, X = _fit_fedss("fedss_full", Zcache[(K, js)], vec, y, sites, cov, tr, K)
                    lb = m.logit_balanced(X[te], sites[te], cov[te])
                    rec.add("in_fed_Ksweep", f"fedss_full_K{K}_jl{js}", rep, te, lb)
            # privacy grid: noise in the scatter grows with K, signal does not -> small K under DP
            for Kd in cfg.v2_dp_K:
                for eps in cfg.v2_eps:
                    sig = sigma_for_eps(eps, cfg.v2_delta)
                    for d in range(cfg.v2_dp_draws):
                        m, X = _fit_fedss("fedss_full", Zcache[(Kd, 0)], vec, y, sites, cov, tr, Kd,
                                          sigma=sig, rng_seed=100 * rep + d)
                        lb = m.logit_balanced(X[te], sites[te], cov[te])
                        rec.add("in_fed_dp", f"fedss_dp_K{Kd}_eps{eps}", rep * 100 + d, te, lb)
            if cfg.v2_neural and rep < cfg.v2_neural_repeats:
                _neural(cfg, device, rec, "in_fed", rep, vec, y, sites, meta, tr, te, comm if rep == 0 else None,
                        Xadj=Xadj if "fedss_full" in cfg.v2_fedss_variants else None)
        log(f"[in_fed] repeat {rep + 1}/{cfg.v2_repeats}  {tm.dt:.1f}s")

    # ======================= protocol 2: new-site onboarding (all LOSO folds) =======================
    site_list = list(pd.Series(sites).value_counts().index)        # FedSS: always all sites
    neural_sites = set(site_list[:cfg.fl_new_site_max]) if cfg.fl_new_site_max else set(site_list)
    for f, s_out in enumerate(site_list):
        with Timer() as tm:
            te = np.where(sites == s_out)[0]
            tr = np.where(sites != s_out)[0]
            rng = np.random.default_rng(cfg.seed + f)
            for name in cfg.v2_fedss_variants:
                m, X = _fit_fedss(name, Z, vec, y, sites, cov, tr, cfg.v2_K)
                modes = ["noadapt", "mean", "em"] if name == "fedss_full" else ["mean"]
                for mode in modes:
                    lb, pi_hat = m.onboard(X[te], cov[te], mode=mode)
                    rec.add("new_site", f"{name}|{mode}", 0, te, lb, _sigmoid(lb + np.log(pi_hat / (1 - pi_hat))))
                    if name == "fedss_full" and mode == "em":
                        em_rows.append(dict(site=s_out, n=len(te), true_prev=y[te].mean(), em_prev=pi_hat,
                                            train_prev=m.pi_train))
                if name == "fedss_full":
                    # deployment realism: the new site adapts on small unlabeled batches
                    for bsz in cfg.v2_em_batches:
                        perm = rng.permutation(te)
                        chunks = np.array_split(perm, max(1, int(np.ceil(len(perm) / bsz))))
                        sc = np.concatenate([m.onboard(X[c], cov[c], mode="em")[0] for c in chunks])
                        rec.add("new_site_batch", f"fedss_full|em_batch{bsz}", 0, np.concatenate(chunks), sc)
                    v = (jl_matrix(E, cfg.v2_K, seed=1000) @ m.w)          # edge-space direction (linearised)
                    stab.append(v)
            for eps in cfg.v2_eps:
                sig = sigma_for_eps(eps, cfg.v2_delta)
                m, X = _fit_fedss("fedss_full", Zcache[(cfg.v2_dp_K_main, 0)], vec, y, sites, cov, tr,
                                  cfg.v2_dp_K_main, sigma=sig, rng_seed=f)
                lb, _ = m.onboard(X[te], cov[te], mode="em")
                rec.add("new_site_dp", f"fedss_dp_K{cfg.v2_dp_K_main}_eps{eps}", 0, te, lb)
            if cfg.v2_neural and s_out in neural_sites:
                _neural(cfg, device, rec, "new_site", 0, vec, y, sites, meta, tr, te, None)
        log(f"[new_site] {f + 1}/{len(site_list)} held-out {s_out} (n={len(te)})  {tm.dt:.1f}s")

    # ======================= real-data self-checks =======================
    tr, te = site_splits(meta, cfg.fl_test_frac, cfg.seed)
    m, _ = _fit_fedss("fedss_full", Z, vec, y, sites, cov, tr, cfg.v2_K)
    Zu = unit_rows(Z[tr]); st = np.array([m.site_names.index(s) for s in sites[tr]])
    D = design(st, m.S, cov[tr], y[tr].astype(float)) / D_SCALE
    checks.append(dict(check="DP sensitivity bounds (must be <= 1)", max_norm_z=float(np.linalg.norm(Zu, axis=1).max()),
                       max_norm_d=float(np.linalg.norm(D, axis=1).max())))
    K = cfg.v2_K; iu = np.triu_indices(K)
    per_site = [(Zu[st == k].T @ Zu[st == k])[iu] for k in range(m.S)]
    plain = np.sum(per_site, 0)
    sec, masked = secure_sum(per_site)
    checks.append(dict(check="secure aggregation (masked sum == plain sum)",
                       max_abs_err=float(np.abs(sec - plain).max()),
                       corr_masked_upload_vs_true=float(np.corrcoef(masked[0].astype(np.float64)[:5000], per_site[0][:5000])[0, 1])))
    for eps in cfg.v2_eps:
        sig = sigma_for_eps(eps, cfg.v2_delta)
        dp_rows.append(dict(eps_target=eps, delta=cfg.v2_delta, sigma=sig,
                            eps_recomputed=eps_from_sigma(sig, cfg.v2_delta)))

    pred = rec.df()
    out = dict(pred=pred, checks=pd.DataFrame(checks), comm=pd.DataFrame(comm), em=pd.DataFrame(em_rows),
               dp=pd.DataFrame(dp_rows))
    if stab:
        out["stability"] = roi_stability(np.stack(stab), n_roi=ts_list[0].shape[1], top=cfg.v2_top_roi)
    out["motion"] = motion_diagnostics(pred)
    return out


# ------------------------------------------------------------------ fixed neural baselines
def _neural(cfg, device, rec, protocol, rep, vec, y, sites, meta, tr, te, comm, Xadj=None):
    age = meta["age"].values.astype(float); sex = meta["sex"].values.astype(np.float32)
    clients_idx = {c: tr[sites[tr] == c] for c in np.unique(sites[tr])}
    # each client keeps 15% of its training subjects for federated validation (model selection)
    fit_idx, val_idx = {}, {}
    for c, idx in clients_idx.items():
        try:
            a, b = train_test_split(idx, test_size=0.15, stratify=y[idx], random_state=cfg.seed + rep)
        except ValueError:
            a, b = idx, idx[:0]
        fit_idx[c], val_idx[c] = a, b
    sel, mu_e, sd_e, age_mu, age_sd, scr = federated_screening(vec, y, age, fit_idx, cfg.student_top_k)
    P = np.stack([np.nan_to_num((age - age_mu) / age_sd), sex], 1).astype(np.float32)
    X = ((vec[:, sel] - mu_e) / sd_e).astype(np.float32)
    mk = lambda: StudentMLP(X.shape[1] + 2, cfg.student_hidden, cfg.dropout)
    clients = {c: (X[i], P[i], y[i].astype(np.float32)) for c, i in fit_idx.items()}
    vals = {c: (X[i], P[i], y[i]) for c, i in val_idx.items() if len(i)}
    methods = list(cfg.v2_neural_methods) + (["nn_fedavg_adj"] if (Xadj is not None and protocol == "in_fed") else [])
    for method in methods:
        set_seed(cfg.seed + rep)
        if method == "nn_fedavg_adj":
            # ablation: same FedAvg MLP, but on the FedSS-adjusted (site/motion/age/sex-removed) features
            ca = {c: (Xadj[i], P[i], y[i].astype(np.float32)) for c, i in fit_idx.items()}
            va = {c: (Xadj[i], P[i], y[i]) for c, i in val_idx.items() if len(i)}
            mka = lambda: StudentMLP(Xadj.shape[1] + 2, cfg.student_hidden, cfg.dropout)
            res = run_fl(mka, ca, "fedavg", cfg, device, None, cfg.seed + rep, val_sets=va)
            p = predict(res["model"].to(device), Xadj[te], P[te], device)
            rec.add(protocol, method, rep, te, np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1)), p)
            continue
        if method == "nn_centralized":
            vi = np.concatenate(list(val_idx.values()))
            fi = np.concatenate(list(fit_idx.values()))
            net = fit(mk(), X[fi], P[fi], y[fi].astype(np.float32), cfg, device, X[vi], P[vi], y[vi],
                      epochs=cfg.fl_rounds * cfg.fl_local_epochs, seed=cfg.seed + rep, select="loss")
            p = predict(net, X[te], P[te], device)
        elif method == "nn_local":
            # truly local: own screening, own standardisation, own validation
            preds = {}
            models = {}
            for c, i in fit_idx.items():
                sl, mu_l, sd_l = local_screening(vec, y, np.concatenate([i, val_idx[c]]), cfg.student_top_k)
                Xl = ((vec[:, sl] - mu_l) / sd_l).astype(np.float32)
                vi = val_idx[c]
                net = fit(mk(), Xl[i], P[i], y[i].astype(np.float32), cfg, device,
                          Xl[vi] if len(vi) else None, P[vi] if len(vi) else None, y[vi] if len(vi) else None,
                          epochs=cfg.fl_rounds * cfg.fl_local_epochs, seed=cfg.seed + rep, select="loss")
                models[c] = (net, sl, mu_l, sd_l)
            if protocol == "in_fed":
                p = np.empty(len(te))
                for c in np.unique(sites[te]):
                    j = np.where(sites[te] == c)[0]
                    n, sl, mu, sd = models[c]
                    p[j] = predict(n, ((vec[te[j]][:, sl] - mu) / sd).astype(np.float32), P[te[j]], device)
            else:   # unseen site: ensemble of all site-local models
                p = np.mean([predict(n, ((vec[te][:, sl] - mu) / sd).astype(np.float32), P[te], device)
                             for n, sl, mu, sd in models.values()], 0)
        else:
            fl_method = {"nn_fedavg": "fedavg", "nn_fedavg_c": "fedavg_c", "nn_fedprox": "fedprox"}[method]
            res = run_fl(mk, clients, fl_method, cfg, device, None, cfg.seed + rep, val_sets=vals)
            p = predict(res["model"].to(device), X[te], P[te], device)
            if comm is not None:
                comm.append(dict(method=method, rounds=cfg.fl_rounds, MB_up=res["MB_up"] + scr / 1e6,
                                 MB_down=res["MB_down"], best_round=res["best_round"], n_params=res["n_params"]))
        rec.add(protocol, method, rep, te, np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1)), p)


# ------------------------------------------------------------------ diagnostics
def motion_diagnostics(pred):
    """Does the score track head motion? Within each class, Spearman(score, FD) after removing site
    differences (ranks within site); and AUC stratified by site x FD tercile."""
    rows = []
    base = pred[pred.protocol.isin(["in_fed", "new_site"])]
    for (proto, meth), d in base.groupby(["protocol", "method"]):
        d = d.copy()
        d["s_rank"] = d.groupby(["site", "rep"])["score"].rank(pct=True)
        d["fd_rank"] = d.groupby(["site", "rep"])["fd"].rank(pct=True)
        r_td = spearmanr(d.loc[d.y == 0, "s_rank"], d.loc[d.y == 0, "fd_rank"])[0]
        r_asd = spearmanr(d.loc[d.y == 1, "s_rank"], d.loc[d.y == 1, "fd_rank"])[0]
        d["fd_t"] = pd.qcut(d["fd"], 3, labels=False, duplicates="drop")
        a_fd = stratified_auc(d["y"], d["score"], d["site"] + "|" + d["rep"].astype(str) + "|" + d["fd_t"].astype(str))
        rows.append(dict(protocol=proto, method=meth, rho_score_fd_TD=r_td, rho_score_fd_ASD=r_asd,
                         auc_site_x_fd_stratified=a_fd))
    return pd.DataFrame(rows)


def roi_stability(V, n_roi=200, top=20):
    """V: (folds, E) linearised edge-space weights. ROI importance = sum |v| over incident edges.
    Returns mean pairwise Jaccard of the top-k ROI sets and the chance level k/(2R-k)."""
    iu = np.triu_indices(n_roi, k=1)
    tops = []
    imp_all = []
    for v in V:
        M = np.zeros((n_roi, n_roi)); M[iu] = np.abs(v); M = M + M.T
        imp = M.sum(1); imp_all.append(imp)
        tops.append(set(np.argsort(-imp)[:top]))
    J = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
    return dict(mean_jaccard=float(np.mean(J)), chance_jaccard=top / (2 * n_roi - top),
                mean_importance=pd.Series(np.mean(imp_all, 0)))
