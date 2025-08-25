import numpy as np
import numpy as np
from torch.utils.data import Dataset
import torch


class AugmentedFCDataset(Dataset):
    """
    Envuelve un dataset base que devuelve (X, y) con X:(C,18,18).
    Aplica augment solo si train=True.
    """
    def __init__(self, base_dataset, indices, augment=None, train=False, dtype=torch.float32):
        self.base = base_dataset
        self.indices = np.asarray(indices)
        self.augment = augment
        self.train = train
        self.dtype = dtype

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        X, y = self.base[idx]           # espera (C,18,18), y
        X = X.numpy() if torch.is_tensor(X) else X
        if self.train and self.augment is not None:
            X = self.augment(X)         # aplica ruido simétrico por canal
        X = torch.as_tensor(X, dtype=self.dtype)
        y = torch.as_tensor(int(y), dtype=torch.long)
        return X, y

class FCSymmetricAugmentor:
    """
    Augmentación en espacio de conectividad funcional (FC) para tensores (C, R, R).

    Operaciones:
      - Ruido gaussiano SIMÉTRICO por canal.
      - 'Shrink' hacia 0 en los off-diagonales (coherente si luego fuerzas diag=0).
      - Opción de forzar diagonal a 0 tras el perturbado.
      - Clamp (útil si tus FC están en Fisher-z).
      - Probabilidad p para aplicar (permite mezclas identity/augmented).

    Uso:
      aug = FCSymmetricAugmentor(sigma=0.02, alpha_shrink=0.05, clamp=(-3,3), zero_diag=True, p=1.0, rng=42)
      X_aug = aug(X)  # X: np.ndarray (C,R,R) -> (C,R,R)
    """
    def __init__(self,
                 sigma: float = 0.02,
                 alpha_shrink: float = 0.05,
                 clamp: tuple | None = (-3.0, 3.0),
                 zero_diag: bool = True,
                 p: float = 1.0,
                 rng: int | np.random.Generator | None = None):
        self.sigma = float(sigma)
        self.alpha = float(alpha_shrink)
        self.clamp = clamp
        self.zero_diag = bool(zero_diag)
        self.p = float(p)
        self.rng = np.random.default_rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: (C, R, R)
        if self.rng.random() > self.p:
            return np.array(x, copy=True, dtype=np.float32)

        x = np.array(x, copy=True, dtype=np.float32, order="C")
        C, R, _ = x.shape
        idx = np.arange(R)

        # Ruido simétrico vectorizado
        noise = self.rng.normal(0.0, self.sigma, size=(C, R, R)).astype(np.float32)
        noise = 0.5 * (noise + noise.transpose(0, 2, 1))
        if self.zero_diag:
            noise[:, idx, idx] = 0.0

        # Shrink hacia 0 (no hacia I, porque luego ponemos diag=0)
        x = (1.0 - self.alpha) * (x + noise)

        if self.zero_diag:
            x[:, idx, idx] = 0.0
        if self.clamp is not None:
            lo, hi = self.clamp
            x = np.clip(x, lo, hi)

        return x


class BoldAugmentorPro:
    """
    Augmentación sobre BOLD (R, T) ANTES de calcular dFC.
    Transforms suaves y realistas:
      - Jitter temporal global (shift pequeño).
      - Time-masking con interpolación lineal.
      - Ruido gaussiano leve (ideal si las series están z-score).
      - Escalado leve por ROI.
      - Aleatorización PARCIAL de fase en FFT (conserva espectro, cambia fase).

    Uso:
      aug = BoldAugmentorPro(rng=42)
      ts_aug = aug(ts)  # ts: np.ndarray (R,T) -> (R,T)
    """
    def __init__(self,
                 p_shift: float = 0.3, shift_max: int = 4,
                 p_mask: float = 0.3, mask_frac: float = 0.05, mask_blocks: int = 1,
                 p_noise: float = 0.5, noise_std: float = 0.02,
                 p_scale: float = 0.5, scale_range: tuple = (0.95, 1.05),
                 p_phase: float = 0.2, phase_frac: float = 0.2,
                 rng: int | np.random.Generator | None = None):
        self.p_shift, self.shift_max = float(p_shift), int(shift_max)
        self.p_mask, self.mask_frac, self.mask_blocks = float(p_mask), float(mask_frac), int(mask_blocks)
        self.p_noise, self.noise_std = float(p_noise), float(noise_std)
        self.p_scale, self.scale_range = float(p_scale), tuple(scale_range)
        self.p_phase, self.phase_frac = float(p_phase), float(phase_frac)
        self.rng = np.random.default_rng(rng)

    def __call__(self, ts: np.ndarray) -> np.ndarray:
        # ts: (R, T)  (preferiblemente ya z-score por ROI)
        x = np.asarray(ts, dtype=np.float32).copy()
        R, T = x.shape

        # 1) Jitter temporal global (shift)
        if self.rng.random() < self.p_shift and self.shift_max > 0:
            s = self.rng.integers(-self.shift_max, self.shift_max + 1)
            if s > 0:
                x = np.pad(x, ((0, 0), (s, 0)), mode='constant')[:, :T]
            elif s < 0:
                s = -s
                x = np.pad(x, ((0, 0), (0, s)), mode='constant')[:, s:]

        # 2) Time-masking + interpolación lineal (misma máscara para todos los ROIs)
        if self.rng.random() < self.p_mask and self.mask_frac > 0:
            total = max(1, int(T * self.mask_frac))
            idx = np.arange(T)
            for _ in range(self.mask_blocks):
                if total <= 0:
                    break
                L = self.rng.integers(1, total + 1)
                total -= L
                start = self.rng.integers(0, max(1, T - L))
                end = start + L
                mask = np.ones(T, dtype=bool)
                mask[start:end] = False
                for r in range(R):
                    x[r, ~mask] = np.interp(idx[~mask], idx[mask], x[r, mask])

        # 3) Ruido gaussiano leve
        if self.rng.random() < self.p_noise:
            x += self.rng.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)

        # 4) Escalado leve por ROI
        if self.rng.random() < self.p_scale:
            scales = self.rng.uniform(self.scale_range[0], self.scale_range[1], size=(R, 1)).astype(np.float32)
            x *= scales

        # 5) Aleatorización parcial de fase (por ROI)
        if self.rng.random() < self.p_phase and T >= 8 and self.phase_frac > 0:
            x = self._partial_phase_randomize(x, frac=self.phase_frac)

        return np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    # --- helper FFT ---
    def _partial_phase_randomize(self, x: np.ndarray, frac: float = 0.2) -> np.ndarray:
        R, T = x.shape
        for r in range(R):
            X = np.fft.rfft(x[r])
            n = X.shape[0]
            if n <= 2:  # solo DC/Nyquist
                continue
            elig = np.arange(1, n - 1)  # evita DC y Nyquist
            k = max(1, int(len(elig) * frac))
            pick = self.rng.choice(elig, size=k, replace=False)
            phases = self.rng.uniform(0, 2 * np.pi, size=k)
            X[pick] *= np.exp(1j * phases)
            x[r] = np.fft.irfft(X, n=T).astype(np.float32)
        return x

# ------------------- BOLD → dFC → Canales: builder para CV --------------------
import numpy as np
import torch
from torch.utils.data import Subset, ConcatDataset, TensorDataset

def build_augmented_channels_for_indices(
    indices,
    bold_list, labels,
    dfc_builder, chan_builder,
    K: int = 1,
    augmentor=None,
    verbose: bool = False,
):
    """
    Genera K copias augmentadas por sujeto (para 'indices'), calcula dFC y canales.
    Devuelve X_aug:(M,C,18,18) y y_aug:(M,) listos para entrenar.
    """
    X_aug_list, y_aug_list = [], []
    for idx in indices:
        ts = bold_list[idx]    # (R, T)
        y  = int(labels[idx])
        for _ in range(K):
            ts_aug = augmentor(ts) if augmentor is not None else ts
            fcs    = dfc_builder.compute_dynamic_fc([ts_aug])[0]      # (W,R,R)
            chans  = chan_builder.build(fcs, return_names=False)       # (C,R,R)
            X_aug_list.append(chans.astype(np.float32, copy=False))
            y_aug_list.append(y)

    if not X_aug_list:
        return np.zeros((0, 1, 18, 18), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    X_aug = np.stack(X_aug_list, axis=0)
    y_aug = np.asarray(y_aug_list, dtype=np.int64)
    if verbose:
        print(f"[BOLD-AUG] Generadas {len(y_aug)} muestras (K={K}) para {len(indices)} sujetos.")
    return X_aug, y_aug


def make_bold_train_builder(
    bold_list, labels,
    dfc_builder, chan_builder,
    K: int = 1,
    augmentor=None,
    dtype=torch.float32,
):
    """
    Devuelve un builder compatible con run_stratified_5fold:
      builder(base_dataset, indices) -> ConcatDataset
    que concatena:
      - Subset(base_dataset, indices)                    (FC originales)
      - TensorDataset(X_aug, y_aug) generados desde BOLD (FC augmentadas)
    """
    def builder(base_dataset, indices):
        # Parte original (sin augment)
        subset_orig = Subset(base_dataset, indices)

        # Generar copias augmentadas desde BOLD -> dFC -> canales
        X_aug, y_aug = build_augmented_channels_for_indices(
            indices, bold_list, labels,
            dfc_builder, chan_builder,
            K=K, augmentor=augmentor, verbose=False
        )

        if X_aug.shape[0] == 0:
            return subset_orig

        aug_ds = TensorDataset(
            torch.as_tensor(X_aug, dtype=dtype),
            torch.as_tensor(y_aug, dtype=torch.long),
        )
        return ConcatDataset([subset_orig, aug_ds])

    return builder
