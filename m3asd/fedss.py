"""FedSS: one-shot federated learning from sufficient statistics (the v2 method).

Pipeline for one training federation (all steps exact unless DP noise is switched on):

  0. Public, data-independent maps (no privacy cost, no communication):
       x (19,900 Fisher-z edges) --JL--> z = R^T x  (R ~ N(0, 1/K), shared seed),  z <- z/||z||
       covariates c = [age/65, sex, FD] clipped to [0,1] with public constants.
  1. Round 1  (federated least squares, ONE upload per site):
       design d = [onehot(site), c, y];  site k sends  A_k = sum d d^T ,  C_k = sum d z^T
       server: Theta = (sum A_k + lam I)^-1 sum C_k  ->  site intercepts alpha_s, covariate
       effects B, diagnosis effect gamma.  Because y is in the design, alpha_s is the
       prevalence-adjusted site centre (site mean minus gamma * site ASD fraction): a site's
       diagnostic mix no longer leaks into its centre, and motion/age/sex effects are
       estimated conditional on diagnosis.
       residual  r = (z - alpha_s - B^T c) / ||.||          (gamma*y is NOT removed)
  2. Round 2  (shrinkage LDA, ONE upload per site):  N_c, S_c = sum_{y=c} r,  Q = sum r r^T
       server: mu_c = S_c/N_c,  W = Q - sum_c N_c mu_c mu_c^T,  OAS shrinkage computed from
       W alone (closed form; no extra communication),  w = Sigma^-1 (mu_1 - mu_0).
  3. Onboarding a new site (no labels, no upload): joint EM over the unknown site intercept and
       the unknown ASD prevalence pi (Saerens et al. 2002 prior adjustment, coupled with
       alpha_new = mean(z - B^T c) - gamma * pi).
  4. Edge package: w, b, the site intercepts and B, plus the +-1 projection R, which is either
       regenerated from its public seed or shipped bit-packed (E*K bits). A non-private variant
       ('screen') replaces R by K federally screened edges, so the edge model is only K weights.

Differential privacy (subject-level, add/remove neighbours): ||z|| = ||r|| = 1 and ||d/sqrt(5)|| <= 1
give every released block L2-sensitivity 1. Each site adds Gaussian noise N(0, sigma^2/n_sites)
(distributed Gaussian; under secure aggregation the server sees only the sum, whose noise is
N(0, sigma^2)). Five blocks are released, so the run is rho = 5/(2 sigma^2)-zCDP, which gives
(eps, delta)-DP with eps = rho + 2 sqrt(rho ln(1/delta))  (Bun & Steinke, 2016).
"""
import numpy as np
import pandas as pd

N_BLOCKS = 5          # A, C (round 1); N, S, Q (round 2)
D_SCALE = np.sqrt(5)  # max ||d|| with d = [onehot, age, sex, fd, y], each entry in [0, 1]


# ------------------------------------------------------------------ public maps
def jl_matrix(E, K, seed=0):
    """Rademacher (Achlioptas, 2003) Johnson-Lindenstrauss projection, +-1/sqrt(K)."""
    rng = np.random.default_rng(seed)
    return ((rng.integers(0, 2, size=(E, K), dtype=np.int8) * 2 - 1) / np.sqrt(K)).astype(np.float32)


def unit_rows(z, eps=1e-12):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), eps)


def public_covariates(meta):
    """Fixed, data-independent scaling so the covariates cost no privacy budget."""
    age = np.clip(meta["age"].fillna(20).values, 5, 65) / 65.0
    sex = meta["sex"].values.astype(float)
    fd = np.clip(meta["mean_fd"].fillna(0.1).values, 0, 1.0)
    return np.stack([age, sex, fd], 1)


# ------------------------------------------------------------------ privacy accounting
def eps_from_sigma(sigma, delta, blocks=N_BLOCKS):
    if not np.isfinite(sigma) or sigma <= 0:
        return np.inf if sigma <= 0 else 0.0
    rho = blocks / (2 * sigma ** 2)
    return rho + 2 * np.sqrt(rho * np.log(1 / delta))


def sigma_for_eps(eps, delta, blocks=N_BLOCKS):
    """Inverse of eps(rho) = rho + 2 sqrt(rho L):  sqrt(rho) = sqrt(L + eps) - sqrt(L)."""
    if not np.isfinite(eps):
        return 0.0
    L = np.log(1 / delta)
    rho = (np.sqrt(L + eps) - np.sqrt(L)) ** 2
    return np.sqrt(blocks / (2 * rho))


# ------------------------------------------------------------------ secure aggregation (simulation)
def secure_sum(arrays, frac_bits=24, seed=0):
    """Pairwise-mask secure aggregation (Bonawitz et al., 2017), simulated in Z_{2^64} with
    fixed-point encoding. Each masked upload is uniformly random on its own; masks cancel in
    the sum. Returns (sum, masked_uploads). Assumes no dropout during the aggregation round."""
    n = len(arrays)
    shape = arrays[0].shape
    scale = float(2 ** frac_bits)
    enc = [np.round(a.astype(np.float64) * scale).astype(np.int64).view(np.uint64) for a in arrays]
    masked = [e.copy() for e in enc]
    for i in range(n):
        for j in range(i + 1, n):
            m = np.random.default_rng([seed, i, j]).integers(0, 2 ** 63, size=shape, dtype=np.uint64) * np.uint64(2)
            masked[i] = masked[i] + m          # uint64 arithmetic wraps mod 2^64
            masked[j] = masked[j] - m
    tot = np.zeros(shape, dtype=np.uint64)
    for m in masked:
        tot = tot + m
    return tot.view(np.int64).astype(np.float64) / scale, masked


# ------------------------------------------------------------------ helpers
def _sym_from_upper(u, K):
    M = np.zeros((K, K))
    iu = np.triu_indices(K)
    M[iu] = u
    return M + M.T - np.diag(np.diag(M))


def oas_shrinkage(S, n):
    """Oracle Approximating Shrinkage (Chen et al., 2010) in the form used by scikit-learn:
    needs only the covariance S and the sample size n."""
    p = S.shape[0]
    mu = np.trace(S) / p
    alpha = np.mean(S ** 2)
    num = alpha + mu ** 2
    den = (n + 1.0) * (alpha - mu ** 2 / p)
    shrink = 1.0 if den == 0 else min(num / den, 1.0)
    return (1 - shrink) * S + shrink * mu * np.eye(p), shrink


def _psd(M, floor_rel=1e-6):
    vals, vecs = np.linalg.eigh((M + M.T) / 2)
    vals = np.maximum(vals, floor_rel * max(vals.mean(), 1e-12))
    return (vecs * vals) @ vecs.T


def design(site_idx, n_sites, cov, y=None):
    D = np.zeros((len(site_idx), n_sites + 3 + (0 if y is None else 1)))
    D[np.arange(len(site_idx)), site_idx] = 1.0
    D[:, n_sites:n_sites + 3] = cov
    if y is not None:
        D[:, -1] = y
    return D


# ------------------------------------------------------------------ the federated estimator
class FedSS:
    """adjust: 'none' | 'site' (plain site-mean centring) | 'site_cov' (site + covariates, no y:
    prevalence-biased) | 'full' (site + covariates + y: prevalence-adjusted, the proposed one)."""

    def __init__(self, K=1000, adjust="full", unit=True, sigma=0.0, lam=1e-3, seed=0, rng_seed=0, proj="jl"):
        # proj: 'jl' (project inside), 'pre' (inputs are already R^T x for the public R), 'screen'
        if proj == "screen" and sigma > 0:
            raise ValueError("supervised screening is not differentially private; use proj='jl' with DP")
        self.K, self.adjust, self.unit, self.sigma, self.lam, self.proj = K, adjust, unit, sigma, lam, proj
        self.seed, self.rng = seed, np.random.default_rng(rng_seed)
        self.bytes_up = 0.0

    # ---------- feature map shared by train / test / new sites
    def embed(self, vec):
        if self.proj == "screen":
            z = (vec[:, self.sel] - self.sel_mu) / self.sel_sd
        elif self.proj == "pre":
            z = vec
        else:
            z = vec @ self.R
        return unit_rows(z) if self.unit else z

    def _noise(self, shape, n_sites):
        if self.sigma <= 0:
            return 0.0
        return self.rng.normal(0.0, self.sigma / np.sqrt(n_sites), size=shape)

    def fit(self, vec, y, sites, cov, train_idx, Rmat=None):
        """vec: (n, E) all subjects; train_idx: subjects available for training, grouped by site."""
        site_names = sorted(np.unique(sites[train_idx]))
        if self.proj == "screen":
            from .federated import federated_screening
            cidx = {s: train_idx[sites[train_idx] == s] for s in site_names}
            age = cov[:, 0] * 65.0
            self.sel, self.sel_mu, self.sel_sd, _, _, scr_bytes = federated_screening(vec, y, age, cidx, self.K)
            self.bytes_up += scr_bytes
        elif self.proj == "jl":
            self.R = Rmat if Rmat is not None else jl_matrix(vec.shape[1], self.K, self.seed)
        self.site_names = site_names
        S = len(site_names)
        sidx_map = {s: i for i, s in enumerate(site_names)}
        Z = self.embed(vec[train_idx])
        yt = y[train_idx].astype(float)
        st = np.array([sidx_map[s] for s in sites[train_idx]])
        ct = cov[train_idx]
        dp = self.sigma > 0
        # ---------------- round 1: federated least squares for the adjustment ----------------
        if self.adjust == "none":
            self.Theta = None
            Rres = Z
        else:
            use_cov = self.adjust in ("site_cov", "full")
            use_y = self.adjust == "full"
            D = design(st, S, ct, yt if use_y else None)
            if not use_cov:
                D = np.delete(D, np.s_[S:S + 3], axis=1)
            scale = D_SCALE if dp else 1.0
            Ds = D / scale
            p = Ds.shape[1]
            A = np.zeros((p, p)); C = np.zeros((p, Z.shape[1]))
            for k in range(S):
                m = st == k
                A += Ds[m].T @ Ds[m] + self._noise((p, p), S)
                C += Ds[m].T @ Z[m] + self._noise((p, Z.shape[1]), S)
                # each site sends its own nonzero block: (1 + n_cov + y)^2 + (1 + n_cov + y) K floats
                q = p - S + 1
                self.bytes_up += 4 * (q * q + q * Z.shape[1])
            A = (A + A.T) / 2
            Theta = np.linalg.solve(A + self.lam * np.eye(p), C) / scale   # coefficients for unscaled D
            self.Theta, self.use_cov, self.use_y, self.S = Theta, use_cov, use_y, S
            self.alpha = Theta[:S]
            self.B = Theta[S:S + 3] if use_cov else np.zeros((3, Z.shape[1]))
            self.gamma = Theta[-1] if use_y else np.zeros(Z.shape[1])
            Rres = Z - self.alpha[st] - ct @ self.B
        if self.unit:
            Rres = unit_rows(Rres)
        # ---------------- round 2: LDA sufficient statistics ----------------
        K = Rres.shape[1]
        N = np.zeros(2); Ssum = np.zeros((2, K)); iu = np.triu_indices(K); Qu = np.zeros(len(iu[0]))
        for k in range(S):
            m = st == k
            Rk, yk = Rres[m], yt[m]
            N += np.array([(yk == 0).sum(), (yk == 1).sum()]) + self._noise(2, S)
            Ssum += np.stack([Rk[yk == 0].sum(0), Rk[yk == 1].sum(0)]) + self._noise((2, K), S)
            Qu += (Rk.T @ Rk)[iu] + self._noise(len(iu[0]), S)
            self.bytes_up += 4 * (2 + 2 * K + len(iu[0]))
        N = np.maximum(N, 1.0)
        Q = _sym_from_upper(Qu, K)
        mu = Ssum / N[:, None]
        W = Q - N[0] * np.outer(mu[0], mu[0]) - N[1] * np.outer(mu[1], mu[1])
        n_tot = N.sum()
        Sig = W / n_tot
        if dp:
            Sig = _psd(Sig)
        Sig, self.shrink = oas_shrinkage(Sig, n_tot)
        self.w = np.linalg.solve(Sig, mu[1] - mu[0])
        self.b = -self.w @ (mu[0] + mu[1]) / 2
        self.mu, self.Sig, self.N = mu, Sig, N
        self.pi_train = N[1] / n_tot
        # per-site training prevalence (local knowledge, used only for that site's own posteriors)
        self.site_prev = {s: float(yt[st == i].mean()) for s, i in sidx_map.items()}
        return self

    # ---------- scoring
    def _resid(self, vec, sites, cov):
        Z = self.embed(vec)
        if self.Theta is None:
            out = Z
        else:
            idx = np.array([self.site_names.index(s) for s in sites])
            out = Z - self.alpha[idx] - cov @ self.B
        return unit_rows(out) if self.unit else out

    def logit_balanced(self, vec, sites, cov):
        """Prior-free score (equal priors). Use this for AUC and balanced decisions."""
        return self._resid(vec, sites, cov) @ self.w + self.b

    def onboard(self, vec, cov, mode="em", iters=100, tol=1e-6, prior_strength=20.0):
        """New site, unlabeled. mode: 'noadapt' (average of training intercepts), 'mean'
        (site mean, prevalence taken from training), 'em' (joint MAP-EM over intercept and prevalence).
        MAP-EM: Beta prior on the prevalence centred on the training prevalence with
        `prior_strength` pseudo-subjects, so a weak classifier or a small batch cannot push the
        estimate to an extreme (plain EM is prior_strength = 0).
        Note: a common shift of all subjects at a site changes within-site AUC only through the
        final normalisation; the main effect of onboarding is on calibration and thresholds."""
        Z = self.embed(vec)
        if self.Theta is None:
            base, gamma = Z, np.zeros(Z.shape[1])
            alpha_bar = np.zeros(Z.shape[1])
        else:
            base, gamma = Z - cov @ self.B, self.gamma
            alpha_bar = self.alpha.mean(0)
        pi = self.pi_train
        if mode == "noadapt" or self.Theta is None:
            r = base - (alpha_bar if self.Theta is not None else 0)
            r = unit_rows(r) if self.unit else r
            return r @ self.w + self.b, pi
        for _ in range(iters if mode == "em" else 1):
            alpha = base.mean(0) - gamma * pi
            r = base - alpha
            r = unit_rows(r) if self.unit else r
            lb = r @ self.w + self.b
            if mode != "em":
                return lb, pi
            post = 1 / (1 + np.exp(-(lb + np.log(pi / (1 - pi)))))
            a = prior_strength * self.pi_train
            pi_new = float(np.clip((post.sum() + a) / (len(post) + prior_strength), 0.02, 0.98))
            if abs(pi_new - pi) < tol:
                pi = pi_new
                break
            pi = pi_new
        return lb, pi

    # ---------- deployment
    def edge_package(self, E):
        """What ONE site's edge device needs: w, b, its own intercept alpha (K; a new site estimates
        it locally), B (3K) and gamma (K, needed for onboarding), plus the projection
        (bit-packed signs, or K indices + means + SDs for the screening variant)."""
        has_adj = self.Theta is not None
        n_par = self.K + 1 + (self.K + 3 * self.K + self.K if has_adj else 0)
        proj_bytes = (E * self.K) / 8 if self.proj in ("jl", "pre") else self.K * (4 + 8)
        return dict(n_params=n_par, fp32_bytes=4 * n_par + proj_bytes, int8_bytes=n_par + proj_bytes,
                    projection_bytes=proj_bytes)

    def quantized_copy(self, bits=8):
        """Symmetric per-tensor int8 quantisation of w, alpha and B (dequantised for scoring)."""
        import copy
        q = copy.deepcopy(self)
        def qz(a):
            s = np.abs(a).max() / (2 ** (bits - 1) - 1) + 1e-12
            return np.round(a / s) * s
        q.w = qz(self.w)
        if self.Theta is not None:
            q.alpha, q.B = qz(self.alpha), qz(self.B)
        return q


def centralized_lda_check(fed, vec, y, sites, cov, train_idx):
    """Exactness check: recompute the same estimator on pooled data (no federation) and
    compare with the federated one. Returns max abs differences (should be ~1e-10)."""
    Z = fed.embed(vec[train_idx])
    yt = y[train_idx].astype(float)
    st = np.array([fed.site_names.index(s) for s in sites[train_idx]])
    if fed.sigma > 0:
        raise ValueError("exactness check is only meaningful without DP noise")
    if fed.Theta is not None:
        D = design(st, fed.S, cov[train_idx], yt if fed.use_y else None)
        if not fed.use_cov:
            D = np.delete(D, np.s_[fed.S:fed.S + 3], axis=1)
        Theta = np.linalg.solve(D.T @ D + fed.lam * np.eye(D.shape[1]), D.T @ Z)
        Rr = Z - Theta[:fed.S][st] - (cov[train_idx] @ Theta[fed.S:fed.S + 3] if fed.use_cov else 0)
        d_theta = np.abs(Theta - fed.Theta).max()
    else:
        Rr, d_theta = Z, 0.0
    Rr = unit_rows(Rr) if fed.unit else Rr
    from sklearn.covariance import oas as sk_oas
    mu0, mu1 = Rr[yt == 0].mean(0), Rr[yt == 1].mean(0)
    Xc = np.where(yt[:, None] == 1, Rr - mu1, Rr - mu0)
    Sig, sh = sk_oas(Xc, assume_centered=True)
    w = np.linalg.solve(Sig, mu1 - mu0)
    return dict(max_abs_diff_theta=float(d_theta), max_abs_diff_w=float(np.abs(w - fed.w).max()),
                rel_diff_w=float(np.abs(w - fed.w).max() / np.abs(w).max()),
                shrinkage_fed=float(fed.shrink), shrinkage_sklearn=float(sh))
