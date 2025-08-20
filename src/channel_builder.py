import numpy as np
from scipy.linalg import expm, eigh
from scipy.sparse.csgraph import laplacian
from scipy.stats import entropy
import networkx as nx
from joblib import Parallel, delayed
from typing import List, Tuple, Optional, Union



class FcChannelBuilder:
    def __init__(self,
                # Canales base
                 use_mean=True,
                 use_abs=True,
                 use_std=True,
                 use_p10 = True,
                 use_p90 = True,
                 # Canales agregados
                 use_diffusion=False,
                 use_spec=False,
                 use_clustering=False,
                 use_entropy=False,
                 use_ddt=False,
                 # Parámetros
                 eig_k=4,
                 ddt_scale=1.0,
                 t_list: Optional[List[float]] = None,
                 n_jobs: int = 0,
                 verbose: bool = False,
                 # Cómo construir la adyacencia a partir de z
                 adj_mode: str = "abs",    # {"abs","pos","neg_abs","raw"}
                 adj_zero_diag: bool = True):
        self.use_mean = use_mean
        self.use_abs = use_abs
        self.use_std = use_std
        self.use_p10 = use_p10
        self.use_p90 = use_p90

        self.use_diffusion = use_diffusion
        self.use_spec = use_spec
        self.use_clustering = use_clustering
        self.use_entropy = use_entropy
        self.use_ddt = use_ddt

        self.eig_k = int(eig_k)
        self.ddt_scale = float(ddt_scale)
        self.t_list = [1.0] if t_list is None else list(t_list)
        self.n_jobs = int(n_jobs)
        self.verbose = bool(verbose)

        self.adj_mode = adj_mode
        self.adj_zero_diag = bool(adj_zero_diag)

    def build(self, fcs: np.ndarray, return_names: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, List[str]]]:
        """
        fcs: (W, N, N) Fisher-z o r (consistente entre ventanas)
        -> retorna (C, N, N)
        """
        if not isinstance(fcs, np.ndarray) or fcs.ndim != 3:
            raise ValueError("fcs debe ser np.ndarray con shape (W, N, N)")

        # Simetría y diagonal a cero (mejor para grafos)
        fcs = 0.5 * (fcs + np.transpose(fcs, (0, 2, 1)))
        np.fill_diagonal(fcs.reshape(-1, fcs.shape[1]), 0.0)  # truco para poner diag=0 en todas las ventanas
        W, N, _ = fcs.shape

        chans: List[np.ndarray] = []
        names: List[str] = []

        def _add_channel(mat: np.ndarray, name: str):
            if mat.ndim == 2:
                mat = mat[None, ...]   # -> (1,N,N)
            if self.verbose:
                print(f"[{name}] shape:", mat.shape)
            chans.append(mat)
            names.append(name)

        # ---- Canales base (1,N,N) ----
        if self.use_mean:
            _add_channel(fcs.mean(axis=0), "mean")

        if self.use_abs:
            _add_channel(np.mean(np.abs(fcs), axis=0), "mean|z|")

        if self.use_std:
            _add_channel(fcs.std(axis=0), "std")

        if self.use_p10:
            _add_channel(np.percentile(fcs, 10, axis=0), "p10")

        if self.use_p90:
            _add_channel(np.percentile(fcs, 90, axis=0), "p90")


        # ---- Agregados (K,N,N) ----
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

        if self.use_ddt:
            ddt, name_ddt = self._ddt_channel(fcs)
            chans.append(ddt); names.append(name_ddt)

        if not chans:
            raise ValueError("No hay canales activados.")

        out = np.concatenate(chans, axis=0).astype(np.float32, copy=False)
        return (out, names) if return_names else out

    # --------- Helpers adyacencia/grafo ---------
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

    # ----------------- Canales -------------------
    def _diffusion_single(self, z: np.ndarray, t: float) -> np.ndarray:
        A = self._to_adj(z)
        L = laplacian(A, normed=True)
        return expm(-t * L)

    def _diffusion_channels(self, fcs: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        mats, names = [], []
        for t in self.t_list:
            diffs = Parallel(n_jobs=self.n_jobs)(
                delayed(self._diffusion_single)(z, t) for z in fcs
            )
            mats.append(np.mean(diffs, axis=0, keepdims=True))  # (1,N,N)
            names.append(f"diff_t={t:g}")
        return np.concatenate(mats, axis=0), names

    def _laplacian_eig_channel(self, fcs: np.ndarray, k: int = 4) -> Tuple[np.ndarray, str]:
        def eig_spec(z):
            A = self._to_adj(z)
            L = laplacian(A, normed=True)
            # Opción rápida si SciPy soporta subset_by_index:
            try:
                # menores autovectores (comunidad/conectividad)
                _, eigvecs = eigh(L, subset_by_index=(0, min(k-1, L.shape[0]-1)))
                U = eigvecs[:, :k]
            except TypeError:
                # fallback: cálculo completo
                _, eigvecs = eigh(L)
                U = eigvecs[:, :k]
            return (U @ U.T)

        ev_mats = Parallel(n_jobs=self.n_jobs)(
            delayed(eig_spec)(z) for z in fcs
        )
        return np.mean(ev_mats, axis=0, keepdims=True), f"spec_proj_k={k}"

    def _clustering_channel(self, fcs: np.ndarray) -> Tuple[np.ndarray, str]:
        def cluster_diag(z):
            A = self._to_adj(z)
            G = nx.from_numpy_array(A)
            cdict = nx.clustering(G, weight="weight")
            vec = np.array([cdict[i] for i in range(A.shape[0])], dtype=np.float64)
            return np.diag(vec)

        mats = Parallel(n_jobs=self.n_jobs)(
            delayed(cluster_diag)(z) for z in fcs
        )
        return np.mean(mats, axis=0, keepdims=True), "clustering_diag"

    def _entropy_channel(self, fcs: np.ndarray) -> Tuple[np.ndarray, str]:
        def entropy_diag(z):
            A = self._to_adj(z)
            row_sum = A.sum(axis=1, keepdims=True) + 1e-8
            P = A / row_sum                       # dist. de pesos por nodo (fila)
            ent = entropy(P, axis=1)              # 👈 explícito por filas
            return np.diag(ent)

        mats = Parallel(n_jobs=self.n_jobs)(
            delayed(entropy_diag)(z) for z in fcs
        )
        return np.mean(mats, axis=0, keepdims=True), "entropy_diag"

    def _ddt_channel(self, fcs: np.ndarray) -> Tuple[np.ndarray, str]:
        def ddt_transform(z):
            A = self._to_adj(z)
            L = laplacian(A, normed=True)
            return expm(-self.ddt_scale * L)

        mats = Parallel(n_jobs=self.n_jobs)(
            delayed(ddt_transform)(z) for z in fcs
        )
        return np.mean(mats, axis=0, keepdims=True), f"ddt_scale={self.ddt_scale:g}"



def extract_channels(fcs_list: List[np.ndarray],
                     labels: List[int],
                     sites: List[int],
                     chan_builder,
                     verbose: bool = False
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Extrae canales de conectividad por sujeto y apila en tensores.

    Parámetros
    ----------
    fcs_list : list of np.ndarray
        Lista de sujetos, cada uno con shape (W, R, R).
    labels : list of int
        Etiquetas de clase para cada sujeto.
    sites : list of int
        Código del sitio de cada sujeto.
    chan_builder : FcChannelBuilder
        Objeto configurado para generar canales.
    verbose : bool
        Si True, imprime formas y nombres de canales.

    Retorna
    -------
    X : np.ndarray
        Tensor (N, C, R, R).
    y : np.ndarray
        Etiquetas (N,).
    s : np.ndarray
        Códigos de sitio (N,).
    names : list of str
        Nombres de los canales construidos.
    """
    channels_per_subject = []
    names = None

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

    return X, y, s, names

