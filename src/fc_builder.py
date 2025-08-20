import numpy as np
from typing import Literal, Tuple, Iterable, List, Union, Any
from load_bold_data import load_multisite_data

class DynamicFcBuilder:
    """
    Construye conectividad funcional dinámica (dFC) a partir de series BOLD.

    Soporta:
      - Un sujeto: ts.shape == (R, T)
      - Un batch:  ts_batch como lista/tupla de arrays (R,T) o array (N, R, T)
    """

    def __init__(self,
                 win_len: int = 40,
                 step: int = 15,
                 norm: Literal["zscore","robust","demean","none"] = "zscore",
                 ddof: int = 0,
                 fisher: bool = True,
                 diag_zero: bool = True,
                 clip_eps: float = 1e-4,
                 eps_std: float = 1e-6,
                 handle_nans: Literal["none","impute"] = "none",
                 dtype = np.float32):
        self.win_len   = int(win_len)
        self.step      = int(step)
        self.norm      = norm
        self.ddof      = int(ddof)
        self.fisher    = bool(fisher)
        self.diag_zero = bool(diag_zero)
        self.clip_eps  = float(clip_eps)
        self.eps_std   = float(eps_std)
        self.handle_nans = handle_nans
        self.dtype     = dtype

    # -----------------------
    #       API PÚBLICA
    # -----------------------
    def sliding_windows(self, ts: np.ndarray) -> np.ndarray:
        """
        ts: (R, T) -> (W, R, L)
        """
        ts = np.asarray(ts, dtype=self.dtype)
        R, T = self._check_and_prepare_ts(ts)
        starts = np.arange(0, T - self.win_len + 1, self.step, dtype=np.int64)
        if starts.size == 0:
            raise ValueError(
                f"No se generan ventanas: T={T}, win_len={self.win_len}, step={self.step}."
            )
        windows = np.stack([ts[:, s:s+self.win_len] for s in starts], axis=0)  # (W, R, L)
        return windows.astype(self.dtype, copy=False)

    def ts_to_fc(self, windows: np.ndarray) -> np.ndarray:
        """
        windows: (W, R, L) -> (W, R, R) en r o z
        """
        windows = np.ascontiguousarray(windows, dtype=self.dtype)
        W, R, L = self._check_windows(windows)
        X = windows

        if self.handle_nans == "impute" and np.isnan(X).any():
            med = np.nanmedian(X, axis=2, keepdims=True)
            med = np.where(np.isnan(med), 0.0, med)
            X = np.where(np.isnan(X), med, X)

        if self.norm != "none":
            X = self._normalize(X)  # (W,R,L)

        Xt = np.transpose(X, (0, 2, 1))
        r = np.matmul(X, Xt) / float(L)  # (W,R,R)

        if self.diag_zero:
            idx = np.arange(R)
            r[:, idx, idx] = 0.0

        if self.fisher:
            r = np.clip(r, -1.0 + self.clip_eps, 1.0 - self.clip_eps)
            z = np.arctanh(r).astype(self.dtype, copy=False)
            return z
        else:
            return r.astype(self.dtype, copy=False)

    def compute_dynamic_fc(self, ts: Union[np.ndarray, Iterable[np.ndarray]]) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Entrada flexible:
          - ts (R,T): retorna (W,R,R)
          - ts iterable de (R,T): retorna lista de (W,R,R)
          - ts (N,R,T): retorna lista de (W_i,R,R)
        """
        # Caso 1: array (R,T)
        if isinstance(ts, np.ndarray) and ts.ndim == 2:
            windows = self.sliding_windows(ts)
            return self.ts_to_fc(windows)

        # Caso 2: array (N,R,T)
        if isinstance(ts, np.ndarray) and ts.ndim == 3:
            return [self.compute_dynamic_fc(ts[i]) for i in range(ts.shape[0])]

        # Caso 3: iterable de sujetos
        if isinstance(ts, (list, tuple)):
            return self.compute_dynamic_fc_batch(ts)

        # Otro tipo → error
        raise ValueError(
            f"`ts` debe ser (R,T), (N,R,T) o iterable de (R,T). "
            f"Recibido tipo={type(ts).__name__} con atributo shape={getattr(ts, 'shape', None)}"
        )

    def compute_dynamic_fc_batch(self, ts_batch: Iterable[np.ndarray]) -> List[np.ndarray]:
        """
        ts_batch: iterable de arrays (R,T)
        retorna: lista de (W,R,R)
        """
        out: List[np.ndarray] = []
        for i, ts in enumerate(ts_batch):
            arr = np.asarray(ts, dtype=self.dtype)
            if arr.ndim != 2:
                raise ValueError(f"Sujeto {i}: ts debe ser 2D (R,T), recibido shape={getattr(arr,'shape',None)}")
            out.append(self.compute_dynamic_fc(arr))
        return np.array(out)

    # -----------------------
    #    HELPERS PRIVADOS
    # -----------------------
    def _check_and_prepare_ts(self, ts: np.ndarray) -> Tuple[int, int]:
        if ts.ndim != 2:
            raise ValueError(
                f"`ts` debe ser 2D (R,T). Recibido shape={getattr(ts,'shape',None)}. "
                f"Si tienes múltiples sujetos, usa compute_dynamic_fc_batch(...) "
                f"o pasa un array (N,R,T)."
            )
        R, T = ts.shape
        if self.win_len > T:
            raise ValueError(f"win_len={self.win_len} > T={T}. Ajusta win_len/step o usa series más largas.")
        return R, T

    def _check_windows(self, windows: np.ndarray) -> Tuple[int, int, int]:
        if windows.ndim != 3:
            raise ValueError(f"`windows` debe ser (W,R,L); recibido shape={windows.shape}")
        W, R, L = windows.shape
        return W, R, L

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        if self.norm == "demean":
            mu = X.mean(axis=2, keepdims=True)
            return np.array(X - mu)
        if self.norm == "robust":
            med = np.median(X, axis=2, keepdims=True)
            mad = np.median(np.abs(X - med), axis=2, keepdims=True)
            scale = 1.4826 * mad
            scale = np.where(scale < self.eps_std, 1.0, scale)
            return np.array((X - med) / scale)
        if self.norm == "zscore":
            mu  = X.mean(axis=2, keepdims=True)
            var = X.var(axis=2, ddof=self.ddof, keepdims=True)
            std = np.sqrt(var)
            std = np.where(std < self.eps_std, 1.0, std)
            return (X - mu) / std
        return np.array(X)

