# fc_channels.py
# ------------------------------------------------------------
# Construcción de canales de conectividad (FC) para fMRI (ADHD-200 NYU)
# - Canales base (sobre el tensor tal cual llega): mean, |z| mean, std, p10, p90
# - Canales "uniformes" por familia:
#     * Fisher-z  : use_fisher + fisher_stats
#     * Pearson r : use_pearson + pearson_stats  (convierte si llega en z)
#     * Spearman  : use_spearman + spearman_stats (desde r/z por aproximación)
# - Agregados de grafo: difusión (heat kernel), espectral (U U^T),
#   clustering diag, entropía diag
# - DDT temporal: derivada entre ventanas con lags/stats/EMA
#
# Notas:
# - En build() se simetriza y se fuerza diag=0 por ventana antes de todo.
# - El helper _map_maybe_parallel permite n_jobs=0 (secuencial) sin romper joblib.
# - Para canales de grafo, se exige adj_mode en {'abs','pos'} (pesos ≥ 0).
# ------------------------------------------------------------

from typing import List, Tuple, Optional, Union, Sequence
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import expm, eigh
from scipy.sparse.csgraph import laplacian
import networkx as nx


class FcChannelBuilder:
    def __init__(
        self,
        # Canales base (sobre fcs tal cual llegan: z o r)
        use_mean: bool = False,
        use_abs: bool = False,
        use_std: bool = False,
        use_p10: bool = False,
        use_p90: bool = False,

        # Familias uniformes
        use_fisher: bool = False,                   # canales en Fisher-z (convierte si llega en r)
        fisher_stats: Sequence[str] = ("mean",),    # ('mean','std','p10','p90','absmean')

        use_pearson: bool = False,                  # canales en Pearson r (convierte si llega en z)
        pearson_stats: Sequence[str] = ("mean",),   # ('mean','std','p10','p90','absmean')

        use_spearman: bool = False,                 # canales en Spearman (aprox desde r/z)
        spearman_stats: Sequence[str] = ("mean",),  # ('mean','std')

        # Agregados
        use_diffusion: bool = False,
        use_spec: bool = False,
        use_clustering: bool = False,
        use_entropy: bool = False,

        # DDT temporal
        use_ddt: bool = False,
        ddt_lags: Optional[Sequence[int]] = None,       # p.ej., (1,) o (1,2)
        ddt_stats: Sequence[str] = ("l1mean", "std"),
        ddt_ema_beta: Optional[float] = 0.8,            # None para desactivar EMA
        ddt_clip: Optional[Tuple[float, float]] = (-3, 3),

        # Parámetros de grafo
        eig_k: int = 4,                                 # espectral: nº de autovectores
        t_list: Optional[Sequence[float]] = None,       # difusión: tiempos exp(-tL)
        adj_mode: str = "abs",                          # {'abs','pos','neg_abs','raw'}
        adj_zero_diag: bool = True,

        # Paralelismo y logs
        n_jobs: int = 1,                                # 0/1 => secuencial
        verbose: bool = False,
    ):
        # Base
        self.use_mean = bool(use_mean)
        self.use_abs = bool(use_abs)
        self.use_std = bool(use_std)
        self.use_p10 = bool(use_p10)
        self.use_p90 = bool(use_p90)

        # Familias
        self.use_fisher = bool(use_fisher)
        self.fisher_stats = tuple(fisher_stats)

        self.use_pearson = bool(use_pearson)
        self.pearson_stats = tuple(pearson_stats)

        self.use_spearman = bool(use_spearman)
        self.spearman_stats = tuple(spearman_stats)

        # Agregados
        self.use_diffusion = bool(use_diffusion)
        self.use_spec = bool(use_spec)
        self.use_clustering = bool(use_clustering)
        self.use_entropy = bool(use_entropy)

        # DDT
        self.use_ddt = bool(use_ddt)
        self.ddt_lags = list(ddt_lags) if ddt_lags is not None else [1]
        self.ddt_stats = tuple(ddt_stats)
        self.ddt_ema_beta = ddt_ema_beta
        self.ddt_clip = ddt_clip

        # Grafo
        self.eig_k = int(eig_k)
        self.t_list = list(t_list) if t_list is not None else [1.0]
        self.adj_mode = str(adj_mode)
        self.adj_zero_diag = bool(adj_zero_diag)

        # Otros
        self.n_jobs = int(n_jobs)
        self.verbose = bool(verbose)

    # ---------------- API principal ----------------
    def build(self, fcs: np.ndarray, return_names: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, List[str]]]:
        """
        fcs: (W, N, N) en Fisher-z o en r (consistente entre ventanas).
        Retorna: (C, N, N) float32 (concatenación de todos los canales activados).
        """
        if not isinstance(fcs, np.ndarray) or fcs.ndim != 3:
            raise ValueError("fcs debe ser np.ndarray con shape (W, N, N)")

        # Simetría y diagonal a cero por ventana (antes de todo)
        fcs = 0.5 * (fcs + np.transpose(fcs, (0, 2, 1)))
        W, N, _ = fcs.shape
        fcs[:, np.arange(N), np.arange(N)] = 0.0

        chans: List[np.ndarray] = []
        names: List[str] = []

        def _add(mat: np.ndarray, name: str):
            if mat.ndim == 2:
                mat = mat[None, ...]
            if self.verbose:
                print(f"[{name}] -> {mat.shape}")
            chans.append(mat.astype(np.float32, copy=False))
            names.append(name)

        # ---- Canales base (sobre fcs tal cual) ----
        if self.use_mean: _add(fcs.mean(axis=0), "mean")
        if self.use_abs:  _add(np.mean(np.abs(fcs), axis=0), "mean|z|")
        if self.use_std:  _add(fcs.std(axis=0), "std")
        if self.use_p10:  _add(np.percentile(fcs, 10, axis=0), "p10")
        if self.use_p90:  _add(np.percentile(fcs, 90, axis=0), "p90")

        # ---- Familias uniformes ----
        if self.use_fisher:
            fisher, fisher_names = self._fisher_channels(fcs, stats=self.fisher_stats)
            chans.append(fisher); names.extend(fisher_names)

        if self.use_pearson:
            pear, pear_names = self._pearson_channels(fcs, stats=self.pearson_stats)
            chans.append(pear); names.extend(pear_names)

        if self.use_spearman:
            spm, spm_names = self._spearman_channels(fcs, stats=self.spearman_stats)
            chans.append(spm); names.extend(spm_names)

        # ---- Agregados (grafo) ----
        if self.use_diffusion:
            diffs, names_diff = self._diffusion_channels(fcs)
            chans.append(diffs); names.extend(names_diff)

        if self.use_spec:
            spec, name_spec = self._laplacian_eig_channel(fcs, k=self.eig_k)
            chans.append(spec); names.append(name_spec)

        if self.use_clustering:
            clust, name_clust = self._clustering_channel(fcs)
            chans.append(clust); names.append(name_clust)

        if self.use_entropy:
            ent, name_ent = self._entropy_channel(fcs)
            chans.append(ent); names.append(name_ent)

        # ---- DDT temporal ----
        if self.use_ddt:
            ddt, names_ddt = self._ddt_channel(
                fcs,
                lags=tuple(self.ddt_lags),
                stats=self.ddt_stats,
                ema_beta=self.ddt_ema_beta,
                clip=self.ddt_clip,
                zero_diag=True,
            )
            chans.append(ddt)
            if isinstance(names_ddt, str) and "+" in names_ddt:
                names.extend(names_ddt.split("+"))
            else:
                names.append(names_ddt)

        if not chans:
            raise ValueError("No hay canales activados.")

        out = np.concatenate(chans, axis=0).astype(np.float32, copy=False)
        return (out, names) if return_names else out

    # ---------------- Helpers de paralelismo ----------------
    def _map_maybe_parallel(self, func, iterable):
        """Secuencial si n_jobs in {None,0,1}; si no, joblib.Parallel."""
        if self.n_jobs in (None, 0, 1):
            return [func(z) for z in iterable]
        else:
            return Parallel(n_jobs=self.n_jobs)(delayed(func)(z) for z in iterable)

    # ---------------- Helpers de adyacencia/grafo ----------------
    def _to_adj(self, z: np.ndarray) -> np.ndarray:
        if self.adj_mode == "abs":
            A = np.abs(z)
        elif self.adj_mode == "pos":
            A = np.clip(z, 0.0, None)
        elif self.adj_mode == "neg_abs":
            A = np.clip(-z, 0.0, None)
        elif self.adj_mode == "raw":
            A = z.copy()
        else:
            raise ValueError(f"adj_mode desconocido: {self.adj_mode}")
        A = 0.5 * (A + A.T)
        if self.adj_zero_diag:
            np.fill_diagonal(A, 0.0)
        return A

    def _check_adj_mode_nonnegative(self, where: str):
        if self.adj_mode not in {"abs", "pos"}:
            raise ValueError(
                f"{where} requiere adj_mode en {{'abs','pos'}} (pesos no negativos). "
                f"Actual: '{self.adj_mode}'."
            )

    # ---------------- Familias uniformes ----------------
    def _fisher_channels(self, fcs: np.ndarray, stats: Sequence[str] = ("mean",)):
        """
        Canales en Fisher-z. Si fcs viene en r, convierte a z con atanh(r).
        stats: 'mean', 'std', 'p10', 'p90', 'absmean'
        """
        # Detectar y convertir a z
        if np.nanmax(np.abs(fcs)) <= 1.0:  # parece r
            r = np.clip(fcs, -0.999999, 0.999999)
            z = np.arctanh(r)
        else:
            z = fcs.copy()

        W, N, _ = z.shape
        outs, names = [], []

        if "mean" in stats:
            m = z.mean(axis=0); m = 0.5 * (m + m.T); np.fill_diagonal(m, 0.0)
            outs.append(m[None, ...].astype(np.float32)); names.append("fisher_mean")

        if "std" in stats:
            s = z.std(axis=0); s = 0.5 * (s + s.T); np.fill_diagonal(s, 0.0)
            outs.append(s[None, ...].astype(np.float32)); names.append("fisher_std")

        if "p10" in stats:
            p10 = np.percentile(z, 10, axis=0); p10 = 0.5 * (p10 + p10.T); np.fill_diagonal(p10, 0.0)
            outs.append(p10[None, ...].astype(np.float32)); names.append("fisher_p10")

        if "p90" in stats:
            p90 = np.percentile(z, 90, axis=0); p90 = 0.5 * (p90 + p90.T); np.fill_diagonal(p90, 0.0)
            outs.append(p90[None, ...].astype(np.float32)); names.append("fisher_p90")

        if "absmean" in stats:
            am = np.mean(np.abs(z), axis=0); am = 0.5 * (am + am.T); np.fill_diagonal(am, 0.0)
            outs.append(am[None, ...].astype(np.float32)); names.append("fisher_absmean")

        if not outs:
            z0 = np.zeros((1, N, N), dtype=np.float32)
            return z0, ["fisher_empty"]

        return np.concatenate(outs, axis=0), names

    def _pearson_channels(self, fcs: np.ndarray, stats: Sequence[str] = ("mean",)):
        """
        Canales en Pearson r. Si fcs viene en z, convierte a r con tanh(z).
        stats: 'mean', 'std', 'p10', 'p90', 'absmean'
        """
        if np.nanmax(np.abs(fcs)) > 1.0:
            r = np.tanh(fcs)
        else:
            r = fcs.copy()
        r = np.clip(r, -0.999999, 0.999999)

        W, N, _ = r.shape
        outs, names = [], []

        if "mean" in stats:
            m = r.mean(axis=0); m = 0.5 * (m + m.T); np.fill_diagonal(m, 0.0)
            outs.append(m[None, ...].astype(np.float32)); names.append("pearson_mean")

        if "std" in stats:
            s = r.std(axis=0); s = 0.5 * (s + s.T); np.fill_diagonal(s, 0.0)
            outs.append(s[None, ...].astype(np.float32)); names.append("pearson_std")

        if "p10" in stats:
            p10 = np.percentile(r, 10, axis=0); p10 = 0.5 * (p10 + p10.T); np.fill_diagonal(p10, 0.0)
            outs.append(p10[None, ...].astype(np.float32)); names.append("pearson_p10")

        if "p90" in stats:
            p90 = np.percentile(r, 90, axis=0); p90 = 0.5 * (p90 + p90.T); np.fill_diagonal(p90, 0.0)
            outs.append(p90[None, ...].astype(np.float32)); names.append("pearson_p90")

        if "absmean" in stats:
            am = np.mean(np.abs(r), axis=0); am = 0.5 * (am + am.T); np.fill_diagonal(am, 0.0)
            outs.append(am[None, ...].astype(np.float32)); names.append("pearson_absmean")

        if not outs:
            z0 = np.zeros((1, N, N), dtype=np.float32)
            return z0, ["pearson_empty"]

        return np.concatenate(outs, axis=0), names

    def _spearman_channels(self, fcs: np.ndarray, stats: Sequence[str] = ("mean",)):
        """
        Canales en Spearman (aprox de cópula gaussiana):
          rho_s ≈ (6/pi) * arcsin(r/2)
        Acepta fcs en z o r (convierte a r si es necesario).
        stats: 'mean', 'std'
        """
        if np.nanmax(np.abs(fcs)) > 1.0:
            r = np.tanh(fcs)
        else:
            r = fcs.copy()
        r = np.clip(r, -0.999999, 0.999999)

        rho_s = (6.0 / np.pi) * np.arcsin(r * 0.5)   # (W,N,N)

        W, N, _ = rho_s.shape
        outs, names = [], []

        if "mean" in stats:
            m = rho_s.mean(axis=0); m = 0.5 * (m + m.T); np.fill_diagonal(m, 0.0)
            outs.append(m[None, ...].astype(np.float32)); names.append("spearman_mean")

        if "std" in stats:
            s = rho_s.std(axis=0); s = 0.5 * (s + s.T); np.fill_diagonal(s, 0.0)
            outs.append(s[None, ...].astype(np.float32)); names.append("spearman_std")

        if not outs:
            z0 = np.zeros((1, N, N), dtype=np.float32)
            return z0, ["spearman_empty"]

        return np.concatenate(outs, axis=0), names

    # ---------------- Agregados (grafo) ----------------
    def _diffusion_single(self, z: np.ndarray, t: float) -> np.ndarray:
        A = self._to_adj(z)
        L = laplacian(A, normed=True)
        return expm(-t * L)

    def _diffusion_channels(self, fcs: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        self._check_adj_mode_nonnegative("diffusion")
        mats, names = [], []
        for t in self.t_list:
            diffs = self._map_maybe_parallel(lambda z: self._diffusion_single(z, float(t)), fcs)
            mats.append(np.mean(diffs, axis=0, keepdims=True))
            names.append(f"diff_t={float(t):g}")
        return np.concatenate(mats, axis=0).astype(np.float32), names

    def _laplacian_eig_channel(self, fcs: np.ndarray, k: int = 4) -> Tuple[np.ndarray, str]:
        self._check_adj_mode_nonnegative("spec")
        def eig_spec(z):
            A = self._to_adj(z)
            L = laplacian(A, normed=True)
            try:
                _, eigvecs = eigh(L, subset_by_index=(0, min(k - 1, L.shape[0] - 1)))
                U = eigvecs[:, :k]
            except TypeError:
                _, eigvecs = eigh(L)
                U = eigvecs[:, :k]
            return (U @ U.T)
        ev_mats = self._map_maybe_parallel(eig_spec, fcs)
        out = np.mean(ev_mats, axis=0, keepdims=True).astype(np.float32)
        return out, f"spec_proj_k={k}"

    def _clustering_channel(self, fcs: np.ndarray) -> Tuple[np.ndarray, str]:
        self._check_adj_mode_nonnegative("clustering")
        def cluster_diag(z):
            A = self._to_adj(z)
            G = nx.from_numpy_array(A)
            cdict = nx.clustering(G, weight="weight")
            vec = np.array([cdict[i] for i in range(A.shape[0])], dtype=np.float64)
            return np.diag(vec)
        mats = self._map_maybe_parallel(cluster_diag, fcs)
        out = np.mean(mats, axis=0, keepdims=True).astype(np.float32)
        return out, "clustering_diag"

    def _entropy_channel(self, fcs: np.ndarray) -> Tuple[np.ndarray, str]:
        self._check_adj_mode_nonnegative("entropy")
        def entropy_diag(z):
            A = self._to_adj(z)
            row_sum = A.sum(axis=1, keepdims=True) + 1e-8
            P = A / row_sum
            ent = -(P * np.log(P + 1e-12)).sum(axis=1)  # entropía por nodo
            return np.diag(ent.astype(np.float64))
        mats = self._map_maybe_parallel(entropy_diag, fcs)
        out = np.mean(mats, axis=0, keepdims=True).astype(np.float32)
        return out, "entropy_diag"

    # ---------------- DDT temporal ----------------
    def _ddt_channel(
        self,
        fcs: np.ndarray,
        lags: Tuple[int, ...] = (1,),
        stats: Tuple[str, ...] = ("l1mean", "std"),
        ema_beta: Optional[float] = 0.8,
        clip: Optional[Tuple[float, float]] = (-3, 3),
        zero_diag: bool = True,
    ) -> Tuple[np.ndarray, str]:
        """
        DDT: Δ_t = FC[t+τ] - FC[t]
        stats: 'l1mean' (|Δ| con EMA opcional) y/o 'std'
        """
        W, N, _ = fcs.shape
        outs: List[np.ndarray] = []
        names: List[str] = []

        for tau in lags:
            tau = int(tau)
            if tau <= 0 or tau >= W:
                continue
            dF = fcs[tau:] - fcs[:-tau]  # (W-τ, N, N)

            if "l1mean" in stats:
                if ema_beta is not None:
                    x = np.abs(dF)
                    ema = np.zeros_like(x[0])
                    for t in range(x.shape[0]):
                        ema = ema_beta * ema + (1.0 - ema_beta) * x[t]
                    m = ema
                else:
                    m = np.abs(dF).mean(axis=0)
                m = 0.5 * (m + m.T)
                if zero_diag: np.fill_diagonal(m, 0.0)
                if clip is not None: m = np.clip(m, clip[0], clip[1])
                outs.append(m[None, ...].astype(np.float32))
                names.append(f"ddt_l1mean_tau={tau}")

            if "std" in stats:
                s = dF.std(axis=0)
                s = 0.5 * (s + s.T)
                if zero_diag: np.fill_diagonal(s, 0.0)
                if clip is not None: s = np.clip(s, clip[0], clip[1])
                outs.append(s[None, ...].astype(np.float32))
                names.append(f"ddt_std_tau={tau}")

        if not outs:
            return np.zeros((1, N, N), dtype=np.float32), "ddt_empty"

        X = np.concatenate(outs, axis=0)
        X = 0.5 * (X + np.transpose(X, (0, 2, 1)))
        if zero_diag:
            X[:, np.arange(N), np.arange(N)] = 0.0
        return X.astype(np.float32, copy=False), "+".join(names)


# ------------------- Wrapper de extracción por sujetos -------------------
def extract_channels(
    fcs_list: List[np.ndarray],
    labels: List[int],
    sites: List[int],
    chan_builder: FcChannelBuilder,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Extrae canales de conectividad por sujeto y apila en tensores.
    Retorna:
      X: (N, C, R, R), y: (N,), s: (N,), names: lista de nombres de canales
    """
    channels_per_subject: List[np.ndarray] = []
    names: Optional[List[str]] = None

    for fcs in fcs_list:
        chans, ch_names = chan_builder.build(fcs, return_names=True)  # (C, R, R)
        channels_per_subject.append(chans)
        if names is None:
            names = ch_names

    X = np.stack(channels_per_subject, axis=0).astype(np.float32)  # (N, C, R, R)
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(sites, dtype=np.int64)

    if verbose:
        print('X shape:', X.shape, '| y shape:', y.shape, '| sites shape:', s.shape)
        print('Channel Names:', names)

    return X, y, s, names if names is not None else []
