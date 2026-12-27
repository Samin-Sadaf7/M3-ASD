"""Central configuration. Edit values here or override fields in the notebook."""
from dataclasses import dataclass, field, asdict
import json, os


@dataclass
class Config:
    # ---------------- paths ----------------
    data_dir: str = "/content/data"
    out_dir: str = "/content/results"
    seed: int = 42
    n_seeds: int = 3                     # repeats with different seeds (NN init + k-fold shuffles)
    device: str = "auto"                 # "auto" | "cuda" | "cpu"

    # ---------------- Track A: ABIDE I (rs-fMRI connectome + phenotype) ----------------
    abide_pipeline: str = "cpac"         # cpac | css | dparsf | niak
    abide_atlas: str = "rois_cc200"      # rois_cc200 | rois_aal | rois_ho | rois_cc400 ...
    abide_bandpass: bool = True
    abide_gsr: bool = False
    abide_quality_checked: bool = True
    abide_n_subjects: int | None = None  # None = all subjects passing QC
    min_timepoints: int = 50
    connectivity: str = "correlation"    # "correlation" (Fisher-z) | "tangent" (fit per training fold)
    use_fiq: bool = False                # FIQ is a known group-level confound; off by default
    site_norm: str = "none"              # "none" | "within_site_z" (unsupervised, transductive per site)
    protocols: tuple = ("kfold", "loso") # 10-fold stratified CV and leave-one-site-out
    n_folds: int = 10
    abide_variants: tuple = ("ppa_full", "ppa_no_prompt", "ppa_no_grl", "connectome_only")
    loso_variants: tuple = ("ppa_full", "connectome_only")
    lr_C_grid: tuple = (0.001, 0.01, 0.1)

    # ---------------- neural model (PPA-Net) ----------------
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    n_prompts: int = 4
    dropout: float = 0.3
    lr: float = 5e-4
    weight_decay: float = 1e-2
    epochs: int = 80
    batch_size: int = 64
    patience: int = 15
    val_frac: float = 0.15
    grl_lambda: float = 0.1

    # ---------------- distillation (teacher -> compact student) ----------------
    kd_alpha: float = 0.7
    kd_T: float = 2.0
    student_top_k: int = 1000
    student_hidden: int = 64

    # ---------------- Track B: eye-tracking (Cilia et al., 2022) ----------------
    et_url: str = "https://figshare.com/ndownloader/articles/20113592"
    et_kaggle_slug: str = "amirjdai/eye-tracking-autism"   # mirror; fallback only
    et_window: int = 180                 # 3 s at 60 Hz
    et_stride: int = 90
    et_max_windows: int = 150            # per participant per training epoch pool
    et_folds: int = 5
    et_repeats: int = 5
    et_epochs: int = 40

    # ---------------- federated / cloud-edge (main ICIICE contribution) ----------------
    fl_protocols: tuple = ("in_fed", "new_site")  # in-federation test split per site; unseen-site onboarding (LOSO)
    fl_methods: tuple = ("local_only", "centralized", "fedavg", "fedprox", "fedbn", "fedavg_c")
    fl_archs_in: tuple = ("student", "ppa")       # architectures for the in-federation protocol
    fl_archs_new: tuple = ("student",)            # architectures for unseen-site protocol (20 folds)
    fl_rounds: int = 60
    fl_local_epochs: int = 2
    fl_lr: float = 1e-3
    fl_mu: float = 0.01                  # FedProx proximal weight
    fl_topk: float = 0.1                 # fedavg_c: keep top 10% of update entries ...
    fl_qbits: int = 8                    # ... quantised to 8 bits, with error feedback
    fl_dropout_prob: float = 0.1         # chance a client misses a round (straggler / offline edge node)
    fl_eval_every: int = 5
    fl_test_frac: float = 0.2
    fl_new_site_max: int | None = None   # limit number of held-out sites (None = all)
    fl_dp_clip: float = 1.0
    fl_dp_noises: tuple = (0.0, 0.1, 0.3, 1.0)  # noise multipliers for the privacy-utility sweep

    # ---------------- v2: FedSS one-shot sufficient-statistic FL + fixed evaluation ----------------
    v2_K: int = 1000                     # JL dimension (fixed a priori; the sweep is a sensitivity analysis)
    v2_K_sweep: tuple = (250, 500, 2000)
    v2_jl_seeds: int = 3                 # projection-seed robustness in the K sweep
    v2_repeats: int = 5                  # repeated in-federation splits
    v2_fedss_variants: tuple = ("fedss_full", "fedss_no_y", "fedss_site_only", "fedss_no_adjust",
                                "fedss_no_unit", "fedss_screen")
    v2_eps: tuple = (float("inf"), 8.0, 4.0, 2.0, 1.0)   # subject-level (eps, delta)-DP targets
    v2_delta: float = 1e-5
    v2_dp_K: tuple = (16, 32, 64, 128)   # JL dimensions tried under DP
    v2_dp_K_main: int = 32               # used for the new-site DP runs (fixed a priori)
    v2_dp_draws: int = 3                 # noise draws per repeat
    v2_em_batches: tuple = (10, 20)      # unlabeled batch sizes for new-site onboarding
    v2_neural: bool = True
    v2_neural_repeats: int = 3
    v2_neural_methods: tuple = ("nn_fedavg", "nn_fedavg_c", "nn_centralized", "nn_local")
    v2_top_roi: int = 20
    v2_boot: int = 1000

    # ---------------- misc ----------------
    n_bootstrap: int = 1000
    quick: bool = False                  # fast smoke run

    def apply_quick(self):
        """Cheaper settings so the whole notebook finishes fast (for checking the pipeline)."""
        self.n_seeds = 1
        self.n_folds = 5
        self.epochs = 30
        self.patience = 8
        self.et_repeats = 1
        self.et_epochs = 15
        self.n_bootstrap = 200
        self.abide_variants = ("ppa_full", "connectome_only")
        self.loso_variants = ("ppa_full",)
        self.fl_rounds = 20
        self.fl_new_site_max = 5
        self.fl_dp_noises = (0.0, 0.3)
        self.v2_repeats = 2
        self.v2_jl_seeds = 1
        self.v2_K_sweep = (250, 500)
        self.v2_eps = (float("inf"), 4.0, 1.0)
        self.v2_dp_draws = 1
        self.v2_dp_K = (32, 64)
        self.v2_neural_repeats = 1
        self.v2_boot = 300
        return self

    def save(self, path=None):
        path = path or os.path.join(self.out_dir, "config.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=str)
        return path
