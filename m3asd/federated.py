"""Federated, communication-aware training across the real ABIDE acquisition sites.

Each ABIDE site is one client: its subjects never leave it. The cloud server only sees model
updates (and, once, aggregate per-edge sums used for feature screening). Implemented:

  local_only   each site trains alone (no collaboration)
  centralized  all data pooled (privacy-violating upper reference)
  fedavg       McMahan et al., 2017
  fedprox      Li et al., 2020 (proximal term mu/2 ||w - w_global||^2)
  fedbn        Li et al., 2021 style: normalisation layers stay local to each client
  fedavg_c     FedAvg with top-k sparsified, 8-bit quantised uplink + error feedback
  dp_fedavg    client-level clipping + Gaussian noise at the server (McMahan et al., 2018).
               Only the noise multiplier is reported; epsilon needs a privacy accountant.

Every run records uplink/downlink bytes, so accuracy can be plotted against communication.
"""
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, LeaveOneGroupOut

from .utils import set_seed, get_device, Timer
from .data_abide import correlation_matrices, upper_tri
from .models import PPANet, StudentMLP
from .train import fit, predict


# ---------------------------------------------------------------- parameter helpers
def _float_keys(model):
    return [k for k, v in model.state_dict().items() if v.dtype.is_floating_point]


def sd_to_vec(sd, keys):
    return torch.cat([sd[k].detach().flatten().float() for k in keys])


def vec_to_sd(vec, template, keys):
    out, i = dict(template), 0
    for k in keys:
        n = template[k].numel()
        out[k] = vec[i:i + n].view_as(template[k]).to(template[k].dtype)
        i += n
    return out


def is_local_key(k):
    return "norm" in k


def compress(delta, frac, bits):
    """Top-k sparsification + symmetric uniform quantisation. Returns (dequantised delta, bytes on the wire)."""
    n = delta.numel()
    if frac >= 1.0 and bits >= 32:
        return delta, n * 4
    if frac < 1.0:
        k = max(1, int(n * frac))
        idx = torch.topk(delta.abs(), k).indices
        vals = delta[idx]
    else:
        k, idx, vals = n, None, delta
    if bits < 32:
        qmax = 2 ** (bits - 1) - 1
        scale = vals.abs().max().clamp_min(1e-12) / qmax
        vals = torch.round(vals / scale).clamp(-qmax, qmax) * scale
    if idx is None:
        out = vals
    else:
        out = torch.zeros_like(delta)
        out[idx] = vals
    nbytes = k * bits / 8 + (k * 4 if idx is not None else 0) + 8   # values + int32 indices + scale
    return out, nbytes


# ---------------------------------------------------------------- local training
def local_train(model, data, cfg, device, epochs, mu, rng):
    X, P, y = data
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.fl_lr, weight_decay=cfg.weight_decay)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6), device=device, dtype=torch.float32)
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for i in range(0, len(X), cfg.batch_size):
            b = idx[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            xb = torch.as_tensor(X[b], device=device)
            pb = None if P is None else torch.as_tensor(P[b], device=device)
            yb = torch.as_tensor(y[b], device=device, dtype=torch.float32)
            logit, _ = model(xb, pb)
            loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pw)
            if anchor is not None:
                loss = loss + mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def _model_for_client(res, client, device):
    m = copy.deepcopy(res["model"]).to(device)
    if client in res.get("local_norm", {}):
        sd = m.state_dict(); sd.update(res["local_norm"][client]); m.load_state_dict(sd)
    return m


def predict_sets(res, eval_sets, device, method):
    """Per-client predictions; FedBN clients use their own normalisation layers."""
    out = {}
    for c, (X, P, y) in eval_sets.items():
        m = _model_for_client(res, c, device) if method == "fedbn" else res["model"].to(device)
        out[c] = predict(m, X, P, device)
    return out


def run_fl(model_fn, clients, method, cfg, device, eval_sets=None, seed=0, dp_noise=0.0, val_sets=None):
    rng = np.random.default_rng(seed)
    set_seed(seed)
    gm = model_fn().to(device)
    keys = _float_keys(gm)
    gvec = sd_to_vec(gm.state_dict(), keys)
    n_params = gvec.numel()
    names = list(clients)
    resid = {c: torch.zeros_like(gvec) for c in names}
    mu = cfg.fl_mu if method == "fedprox" else 0.0
    frac, bits = (cfg.fl_topk, cfg.fl_qbits) if method == "fedavg_c" else (1.0, 32)
    dp = method == "dp_fedavg"
    res = dict(model=gm, local_norm={})
    up = down = 0.0
    curve = []
    best = dict(loss=np.inf, vec=None, norm=None, round=cfg.fl_rounds)
    for r in range(cfg.fl_rounds):
        sel = [c for c in names if rng.random() >= cfg.fl_dropout_prob] or [names[rng.integers(len(names))]]
        deltas, ws = [], []
        for c in sel:
            m = copy.deepcopy(gm)
            if method == "fedbn" and c in res["local_norm"]:
                sd = m.state_dict(); sd.update(res["local_norm"][c]); m.load_state_dict(sd)
            local_train(m, clients[c], cfg, device, cfg.fl_local_epochs, mu, rng)
            sd = m.state_dict()
            if method == "fedbn":
                res["local_norm"][c] = {k: sd[k].detach().clone() for k in keys if is_local_key(k)}
            d = sd_to_vec(sd, keys) - gvec
            if frac < 1.0 or bits < 32:
                d = d + resid[c]
                dc, nb = compress(d, frac, bits)
                resid[c] = d - dc
                d = dc
            else:
                nb = n_params * 4
            if dp:
                d = d * min(1.0, cfg.fl_dp_clip / (d.norm().item() + 1e-12))
            deltas.append(d); ws.append(len(clients[c][2])); up += nb
        down += len(sel) * n_params * 4
        D = torch.stack(deltas)
        if dp:
            agg = D.mean(0) + torch.randn_like(gvec) * dp_noise * cfg.fl_dp_clip / len(deltas)
        else:
            w = torch.tensor(ws, dtype=torch.float32, device=D.device)
            agg = (D * (w / w.sum())[:, None]).sum(0)
        gvec = gvec + agg
        gm.load_state_dict(vec_to_sd(gvec, gm.state_dict(), keys))
        if val_sets and ((r + 1) % cfg.fl_eval_every == 0 or r == cfg.fl_rounds - 1):
            # federated model selection: each client reports (sum of BCE, n) on its own validation split
            vp = predict_sets(res, val_sets, device, method)
            tot = sum(float(-(val_sets[c][2] * np.log(np.clip(vp[c], 1e-6, 1)) +
                              (1 - val_sets[c][2]) * np.log(np.clip(1 - vp[c], 1e-6, 1))).sum()) for c in vp)
            vloss = tot / sum(len(val_sets[c][2]) for c in vp)
            if vloss < best["loss"]:
                best.update(loss=vloss, vec=gvec.clone(), round=r + 1,
                            norm={c: {k: v.clone() for k, v in d.items()} for c, d in res["local_norm"].items()})
        if eval_sets and ((r + 1) % cfg.fl_eval_every == 0 or r == cfg.fl_rounds - 1):
            preds = predict_sets(res, eval_sets, device, method)
            yy = np.concatenate([eval_sets[c][2] for c in preds]); pp = np.concatenate(list(preds.values()))
            auc = roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan
            curve.append(dict(round=r + 1, MB_up=up / 1e6, MB_total=(up + down) / 1e6, auc=auc))
    if best["vec"] is not None:
        gm.load_state_dict(vec_to_sd(best["vec"], gm.state_dict(), keys))
        res["local_norm"] = best["norm"]
    res.update(curve=pd.DataFrame(curve), MB_up=up / 1e6, MB_down=down / 1e6, n_params=n_params,
               best_round=best["round"])
    return res


def run_local_only(model_fn, clients, cfg, device, seed=0):
    models = {}
    for c, (X, P, y) in clients.items():
        set_seed(seed)
        models[c] = fit(model_fn(), X, P, y.astype(np.float32), cfg, device,
                        epochs=min(cfg.fl_rounds * cfg.fl_local_epochs, cfg.epochs), seed=seed)
    return models


def run_centralized(model_fn, clients, cfg, device, seed=0):
    X = np.concatenate([v[0] for v in clients.values()])
    P = None if next(iter(clients.values()))[1] is None else np.concatenate([v[1] for v in clients.values()])
    y = np.concatenate([v[2] for v in clients.values()]).astype(np.float32)
    set_seed(seed)
    return fit(model_fn(), X, P, y, cfg, device, epochs=min(cfg.fl_rounds * cfg.fl_local_epochs, cfg.epochs), seed=seed)


# ---------------------------------------------------------------- federated feature screening
def federated_screening(vec, y, age, client_idx, k):
    """Each client uploads per-class sums / sums of squares of every edge (+ age moments).
    The server computes Welch t-statistics, global means/SDs, and picks the top-k edges.
    Pooling sums is exact, so this equals centralised screening without sharing subjects."""
    E = vec.shape[1]
    S = {c: np.zeros(E) for c in (0, 1)}; Q = {c: np.zeros(E) for c in (0, 1)}; N = {0: 0, 1: 0}
    a_s = a_q = a_n = 0.0
    for idx in client_idx.values():
        for c in (0, 1):
            m = idx[y[idx] == c]
            S[c] += vec[m].sum(0); Q[c] += (vec[m] ** 2).sum(0); N[c] += len(m)
        a = age[idx][~np.isnan(age[idx])]
        a_s += a.sum(); a_q += (a ** 2).sum(); a_n += len(a)
    mean = {c: S[c] / N[c] for c in (0, 1)}
    var = {c: Q[c] / N[c] - mean[c] ** 2 for c in (0, 1)}
    t = (mean[1] - mean[0]) / np.sqrt(var[1] / N[1] + var[0] / N[0] + 1e-8)
    sel = np.argsort(-np.abs(t))[:k]
    gmean = (S[0] + S[1]) / (N[0] + N[1])
    gsd = np.sqrt((Q[0] + Q[1]) / (N[0] + N[1]) - gmean ** 2) + 1e-6
    age_mu = a_s / a_n
    age_sd = np.sqrt(a_q / a_n - age_mu ** 2) + 1e-6
    upload_bytes = len(client_idx) * (4 * E * 4 + 3 * 4 + 2 * 4)
    return sel, gmean[sel], gsd[sel], age_mu, age_sd, upload_bytes


# ---------------------------------------------------------------- experiment driver
def _client_splits(meta, test_frac, seed):
    tr, te = [], []
    for s, g in meta.reset_index(drop=True).groupby("site"):
        idx = g.index.values
        try:
            a, b = train_test_split(idx, test_size=test_frac, stratify=g["y"].values, random_state=seed)
        except ValueError:
            a, b = train_test_split(idx, test_size=test_frac, random_state=seed)
        tr.append(a); te.append(b)
    return np.concatenate(tr), np.concatenate(te)


def run_fl_experiments(cfg, ts_list, meta, log=print):
    device = get_device(cfg.device)
    mats = correlation_matrices(ts_list)
    vec, _ = upper_tri(mats)
    y = meta["y"].values.astype(int)
    sites = meta["site"].values
    age = meta["age"].values.astype(float)
    sex = meta["sex"].values.astype(np.float32)
    R = mats.shape[1]
    rows, curves, comm = [], [], []
    artifacts = {}

    def add(protocol, seed, fold, model, idx, prob):
        for i, p in zip(idx, prob):
            rows.append((protocol, seed, fold, model, meta.index[i], int(y[i]), float(p)))

    for protocol in cfg.fl_protocols:
        archs = cfg.fl_archs_in if protocol == "in_fed" else cfg.fl_archs_new
        for s in range(cfg.n_seeds if protocol == "in_fed" else 1):
            seed = cfg.seed + s
            if protocol == "in_fed":
                folds = [_client_splits(meta, cfg.fl_test_frac, seed)]
            else:
                folds = list(LeaveOneGroupOut().split(y, y, groups=sites))
                if cfg.fl_new_site_max:
                    order = pd.Series(sites).value_counts().index[:cfg.fl_new_site_max]   # largest sites first
                    folds = [f for f in folds if sites[f[1][0]] in set(order)]
            for k, (tr, te) in enumerate(folds):
                with Timer() as tm:
                    client_idx = {c: tr[sites[tr] == c] for c in np.unique(sites[tr])}
                    sel, mu_e, sd_e, age_mu, age_sd, scr_bytes = federated_screening(vec, y, age, client_idx, cfg.student_top_k)
                    P = np.stack([np.nan_to_num((age - age_mu) / age_sd), sex], 1).astype(np.float32)
                    Xs = ((vec[:, sel] - mu_e) / sd_e).astype(np.float32)
                    test_groups = {c: te[sites[te] == c] for c in np.unique(sites[te])}
                    for arch in archs:
                        if arch == "student":
                            X, model_fn = Xs, (lambda: StudentMLP(Xs.shape[1] + 2, cfg.student_hidden, cfg.dropout))
                        else:
                            X, model_fn = mats, (lambda: PPANet(R, 2, 1, d=cfg.d_model, heads=cfg.n_heads,
                                                                layers=cfg.n_layers, n_prompts=cfg.n_prompts,
                                                                dropout=cfg.dropout, use_grl=False))
                        clients = {c: (X[i], P[i], y[i].astype(np.float32)) for c, i in client_idx.items()}
                        evals = {c: (X[i], P[i], y[i]) for c, i in test_groups.items()}
                        for method in cfg.fl_methods:
                            name = f"{arch}|{method}"
                            if method == "local_only":
                                models = run_local_only(model_fn, clients, cfg, device, seed)
                                for c, i in test_groups.items():
                                    if protocol == "in_fed" and c in models:
                                        prob = predict(models[c], X[i], P[i], device)
                                    else:   # unseen site: average of all local models
                                        prob = np.mean([predict(m, X[i], P[i], device) for m in models.values()], 0)
                                    add(protocol, s, k, name, i, prob)
                                continue
                            if method == "centralized":
                                m = run_centralized(model_fn, clients, cfg, device, seed)
                                add(protocol, s, k, name, te, predict(m, X[te], P[te], device))
                                if arch == "student":
                                    artifacts.setdefault(protocol + "|student|centralized", dict(model=m.cpu()))
                                continue
                            res = run_fl(model_fn, clients, method, cfg, device, evals, seed)
                            preds = predict_sets(res, evals, device, method)
                            for c, i in test_groups.items():
                                add(protocol, s, k, name, i, preds[c])
                            curves.append(res["curve"].assign(protocol=protocol, seed=s, fold=k, model=name))
                            comm.append(dict(protocol=protocol, seed=s, fold=k, model=name, params=res["n_params"],
                                             MB_up=res["MB_up"], MB_down=res["MB_down"],
                                             MB_screening=scr_bytes / 1e6 if arch == "student" else 0.0))
                            if arch == "student" and method == "fedavg" and protocol == "in_fed" and s == 0:
                                artifacts["student_fedavg"] = dict(model=res["model"].cpu(), sel=sel, mu=mu_e, sd=sd_e,
                                                                   X_te=Xs[te], P_te=P[te], y_te=y[te])
                            if arch == "ppa" and method == "fedavg" and protocol == "in_fed" and s == 0:
                                artifacts["ppa_fedavg"] = dict(model=res["model"].cpu(), evals=evals)
                log(f"[{protocol}] seed {s} fold {k + 1}/{len(folds)} "
                    f"{'held-out ' + sites[te][0] if protocol == 'new_site' else ''} {tm.dt:.1f}s")

    pred = pd.DataFrame(rows, columns=["protocol", "seed", "fold", "model", "subject", "y", "prob"])
    return dict(pred=pred, curves=pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
                comm=pd.DataFrame(comm), artifacts=artifacts)


def dp_sweep(cfg, ts_list, meta, log=print):
    """Privacy-utility trade-off for the edge student (in-federation split)."""
    device = get_device(cfg.device)
    vec, _ = upper_tri(correlation_matrices(ts_list))
    y = meta["y"].values.astype(int); sites = meta["site"].values
    age = meta["age"].values.astype(float); sex = meta["sex"].values.astype(np.float32)
    out = []
    for s in range(cfg.n_seeds):
        tr, te = _client_splits(meta, cfg.fl_test_frac, cfg.seed + s)
        client_idx = {c: tr[sites[tr] == c] for c in np.unique(sites[tr])}
        sel, mu_e, sd_e, age_mu, age_sd, _ = federated_screening(vec, y, age, client_idx, cfg.student_top_k)
        P = np.stack([np.nan_to_num((age - age_mu) / age_sd), sex], 1).astype(np.float32)
        X = ((vec[:, sel] - mu_e) / sd_e).astype(np.float32)
        clients = {c: (X[i], P[i], y[i].astype(np.float32)) for c, i in client_idx.items()}
        evals = {c: (X[i], P[i], y[i]) for c, i in {c: te[sites[te] == c] for c in np.unique(sites[te])}.items()}
        for z in cfg.fl_dp_noises:
            res = run_fl(lambda: StudentMLP(X.shape[1] + 2, cfg.student_hidden, cfg.dropout), clients,
                         "dp_fedavg", cfg, device, evals, cfg.seed + s, dp_noise=z)
            preds = predict_sets(res, evals, device, "dp_fedavg")
            yy = np.concatenate([evals[c][2] for c in preds]); pp = np.concatenate(list(preds.values()))
            out.append(dict(seed=s, noise_multiplier=z, clip=cfg.fl_dp_clip, auc=roc_auc_score(yy, pp)))
            log(f"[dp] seed {s} noise {z}: AUC {out[-1]['auc']:.3f}")
    return pd.DataFrame(out)


def explanation_consistency(model, evals, device):
    """Track-2 hook: does the federated model rely on the same ROIs at every site?
    Returns the per-site ROI importance matrix and mean pairwise Spearman correlation."""
    from scipy.stats import spearmanr
    from .experiments_abide import roi_importance
    imp = {c: roi_importance(model.to(device), X, P, device).mean(0) for c, (X, P, _) in evals.items() if len(X) >= 3}
    M = pd.DataFrame(imp)
    rho = M.corr(method="spearman").values
    off = rho[~np.eye(len(rho), dtype=bool)]
    return M, float(np.nanmean(off))


def per_site_metrics(pred, meta, protocol):
    from .utils import compute_metrics
    d = pred[pred.protocol == protocol].groupby(["model", "subject"]).agg(y=("y", "first"), prob=("prob", "mean"))
    d = d.reset_index().merge(meta[["site"]], left_on="subject", right_index=True)
    rows = []
    for (model, site), g in d.groupby(["model", "site"]):
        if g["y"].nunique() > 1:
            rows.append(dict(model=model, site=site, **compute_metrics(g["y"], g["prob"])))
    return pd.DataFrame(rows)


def local_screening(vec, y, idx, k):
    """Screening with ONE site's own data (for the truly site-local baseline)."""
    a, b = vec[idx][y[idx] == 1], vec[idx][y[idx] == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / max(len(a), 1) + b.var(0) / max(len(b), 1) + 1e-8)
    sel = np.argsort(-np.abs(t))[:k]
    mu, sd = vec[idx][:, sel].mean(0), vec[idx][:, sel].std(0) + 1e-6
    return sel, mu, sd
