# cv_train_validate.py
# ------------------------------------------------------------
# Cross-Validation y entrenamiento con métricas completas
# - Early stopping por pérdida o métrica
# - Guardado de mejores checkpoints por pérdida y por métrica
# - Reporte de accuracy, precision, recall, F1 y ROC-AUC
# - Promedio y desviación estándar (muestral) al final del 5-fold
# - Control de verbosidad: per-epoch (verbose_epochs) y por-fold (verbose_cv)
# ------------------------------------------------------------

import os
import random
from inspect import isclass

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score
)
from src.preprocessing.data_augmentation import *
import numpy as np
import torch
from torch.utils.data import Dataset



def _use_pinned(device):
    # Solo tiene sentido en CUDA; en MPS/CPU será False
    return isinstance(device, torch.device) and device.type == 'cuda'


def _seed_worker(worker_id):
    # semillas reproducibles por DataLoader worker (afecta augment aleatorio)
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

# ------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------
def _extract_label_from_item(item):
    """
    Extrae la etiqueta y de un item del dataset que devuelve (X, y) o (X, y, ...).
    """
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        y = item[1]
        if torch.is_tensor(y):
            return int(y.item())
        return int(y)
    raise ValueError("El dataset debe retornar (X, y) o (X, y, ...).")

def set_seed(seed=42):
    """Fija semillas para reproducibilidad en CV."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinismo (puede ralentizar)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@torch.no_grad()
def _predict_on_loader(model, loader, device):
    """
    Pasa de validación para obtener probabilidades, predicciones y etiquetas.
    """
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())
        all_labels.append(y.cpu())
    probs = torch.cat(all_probs, dim=0).numpy()
    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    return probs, preds, labels

def _compute_metrics(y_true, y_pred, y_prob):
    """
    Calcula métricas agregadas (binario: average='binary'; multiclase: 'macro').
    AUC: binario con prob de clase 1; multiclase OVR macro.
    """
    num_classes = len(np.unique(y_true))
    average = 'binary' if num_classes == 2 else 'macro'

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    try:
        if num_classes == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except Exception:
        auc = np.nan

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': auc}

# ------------------------------------------------------------
# Entrenamiento + validación con opciones de checkpoint
# ------------------------------------------------------------
def train_and_validate(model, train_loader, val_loader, device,
                       epochs=50, lr=1e-3, weight_decay=1e-4, es_patience=10,
                       checkpoint_path='checkpoints/best_model.pt', verbose=True,
                       save_best_on='accuracy', early_stop_on='loss', final_selection='metric',
                       class_weight_mode='none'):
    """
    Entrena un modelo y devuelve el mejor desempeño en validación.

    Parámetros clave:
    - save_best_on:  métrica para guardar mejor checkpoint adicional ('accuracy'|'precision'|'recall'|'f1'|'auc')
    - early_stop_on: criterio de early stopping ('loss'|'metric')
    - final_selection: cuál checkpoint cargar al final ('loss'|'metric')
    - class_weight_mode: 'none' o 'balanced' (para CE con pesos por clase)

    Retorna:
      history, y_true, y_pred, y_prob, metrics, model
    """
    assert early_stop_on in ('loss', 'metric')
    assert final_selection in ('loss', 'metric')

    # Inferimos num_classes del primer batch (val o train)
    try:
        _, y0 = next(iter(val_loader))
    except StopIteration:
        _, y0 = next(iter(train_loader))
    num_classes = int(y0.max().item() + 1)

    # Pesos de clase (opcional)
    class_weight_tensor = None
    if class_weight_mode == 'balanced':
        y_train_all = []
        for _, yb in train_loader:
            y_train_all.extend(yb.cpu().numpy().tolist())
        classes = np.unique(y_train_all)
        from sklearn.utils.class_weight import compute_class_weight
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_all)
        class_weight_tensor = torch.tensor(cw, dtype=torch.float32, device=device)

    # param groups sin decay en norm/bias
    param_groups = model.get_param_groups(weight_decay=weight_decay, skip_norm=True)
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Rutas de checkpoints
    base, ext = os.path.splitext(checkpoint_path)
    ckpt_loss   = base + '_best_loss' + (ext or '.pt')
    ckpt_metric = base + f'_best_{save_best_on}' + (ext or '.pt')

    # Tracking
    best_val_loss = float('inf'); best_epoch_loss = 0; best_snapshot_loss = None
    best_metric_val = -float('inf'); best_epoch_metric = 0; best_snapshot_metric = None
    epochs_no_improve = 0

    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}
    os.makedirs(os.path.dirname(ckpt_loss), exist_ok=True)

    for epoch in range(1, epochs + 1):
        # ---------------- TRAIN ----------------
        model.train()
        train_loss, train_preds, train_labels = 0.0, [], []
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = F.cross_entropy(logits, y, weight=class_weight_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
            train_labels.extend(y.detach().cpu().numpy())
        train_loss /= max(1, len(train_loader))
        train_acc = accuracy_score(train_labels, train_preds)

        # ---------------- VALID ----------------
        model.eval()
        val_loss = 0.0
        all_probs, all_preds, all_labels = [], [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = F.cross_entropy(logits, y, weight=class_weight_tensor)
                val_loss += loss.item()
                probs = torch.softmax(logits, dim=1)
                preds = probs.argmax(dim=1)
                all_probs.append(probs.cpu())
                all_preds.append(preds.cpu())
                all_labels.append(y.cpu())
        val_loss /= max(1, len(val_loader))
        val_probs_now = torch.cat(all_probs, dim=0).numpy()
        val_preds_now = torch.cat(all_preds, dim=0).numpy()
        val_labels_now = torch.cat(all_labels, dim=0).numpy()
        val_acc = accuracy_score(val_labels_now, val_preds_now)
        metrics_now = _compute_metrics(val_labels_now, val_preds_now, val_probs_now)

        if verbose:
            print(f"Epoch {epoch}/{epochs} — "
                  f"Train Acc: {train_acc:.4f}, Train Loss: {train_loss:.4f} — "
                  f"Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f} — "
                  f"{save_best_on.upper()}: {metrics_now[save_best_on]:.4f}")

        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss);     history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        # --- checkpoint por pérdida ---
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch_loss = epoch
            best_snapshot_loss = (val_probs_now.copy(), val_preds_now.copy(), val_labels_now.copy())
            torch.save(model.state_dict(), ckpt_loss)

        # --- checkpoint por métrica ---
        metric_val = metrics_now.get(save_best_on, None)
        if metric_val is not None and not np.isnan(metric_val) and metric_val > best_metric_val + 1e-12:
            best_metric_val = metric_val
            best_epoch_metric = epoch
            best_snapshot_metric = (val_probs_now.copy(), val_preds_now.copy(), val_labels_now.copy())
            torch.save(model.state_dict(), ckpt_metric)

        # --- early stopping ---
        improved = (val_loss < best_val_loss - 1e-4) if early_stop_on == 'loss' else (metric_val > best_metric_val + 1e-12)
        if improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= es_patience:
                if verbose:
                    print(f"--> Early stopping ({early_stop_on}) tras {es_patience} épocas sin mejora.")
                break

    # --- cargar checkpoint final elegido y reportar ---
    if final_selection == 'loss':
        chosen_ckpt = ckpt_loss
        chosen_snapshot = best_snapshot_loss
        chosen_desc = f"mejor por val_loss (época {best_epoch_loss})"
    else:
        chosen_ckpt = ckpt_metric
        chosen_snapshot = best_snapshot_metric
        chosen_desc = f"mejor por {save_best_on} (época {best_epoch_metric})"

    model.load_state_dict(torch.load(chosen_ckpt, map_location=device))

    if chosen_snapshot is None:
        # recomputa si por alguna razón no quedó snapshot
        best_probs, best_preds, best_labels = _predict_on_loader(model, val_loader, device)
    else:
        best_probs, best_preds, best_labels = chosen_snapshot

    metrics = _compute_metrics(best_labels, best_preds, best_probs)

    if verbose:
        print(f"\nCheckpoint final cargado: {chosen_desc}")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1-score : {metrics['f1']:.4f}")
        print(f"  ROC-AUC  : {metrics['auc']:.4f}")

    return history, best_labels, best_preds, best_probs, metrics, model



# ---- añade este helper cerca de tus imports (una sola vez) ----
def _use_pinned(device):
    """
    Devuelve True solo en CUDA, donde tiene sentido usar pin_memory y non_blocking.
    En MPS/CPU devuelve False (evita el warning en Apple Silicon).
    """
    return isinstance(device, torch.device) and device.type == 'cuda'


import os
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

# Se asume que ya tienes estas utilidades en tu proyecto:
# - set_seed(seed)
# - _use_pinned(device) -> bool
# - _seed_worker(worker_id)
# - train_and_validate(model, train_loader, val_loader, device, checkpoint_path, verbose, **train_kwargs)
# - _extract_label_from_item(dataset[i])  # solo si dataset no expone .y

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def _infer_probs(logits: torch.Tensor) -> torch.Tensor:
    """
    Convierte logits a probabilidades:
      - Binario (2 clases): retorna probs de la clase 1 con shape (N,)
      - Multiclase (K>=3): retorna probs por clase con shape (N, K)
      - Logit único: sigmoid
    """
    with torch.no_grad():
        if logits.ndim == 2 and logits.shape[1] == 2:      # binario (2 columnas)
            probs = torch.softmax(logits, dim=1)[:, 1]
        elif logits.ndim == 2 and logits.shape[1] > 2:     # multiclase
            probs = torch.softmax(logits, dim=1)
        elif logits.ndim == 1:                              # binario (1 logit)
            probs = torch.sigmoid(logits)
        else:
            # fallback genérico
            probs = torch.softmax(logits, dim=-1)
            if probs.ndim == 2 and probs.shape[1] == 2:
                probs = probs[:, 1]
    return probs

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def _evaluate_loader(
    model,
    loader,
    device,
    threshold: float = 0.5,
    average_multiclass: str = "macro",  # 'macro'|'weighted'|'micro'
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Evalúa un DataLoader y devuelve y_true, y_pred, y_prob y métricas.
    - Binario: average='binary' si hay {0,1}. AUC solo si y_true tiene ambas clases.
      * Si y_prob tiene NaN/inf, se filtran para AUC.
      * Si los scores son constantes (sin varianza) y hay ambas clases -> AUC=0.5.
    - Multiclase: average=average_multiclass, AUC=ovo si es posible; si no, NaN.
    """
    model.eval()
    ys, yh, yp = [], [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            # ¡NO muevas yb al device aquí!
            logits = model(xb)
            probs = _infer_probs(logits)

            if probs.ndim == 1:
                preds = (probs >= threshold).long()
                yp.append(probs.detach().cpu().numpy())
            else:
                preds = torch.argmax(probs, dim=1)
                yp.append(probs.detach().cpu().numpy())

            ys.append(yb.detach().cpu().numpy())   # yb permanece en CPU
            yh.append(preds.detach().cpu().numpy())


    y_true = np.concatenate(ys)
    y_pred = np.concatenate(yh)
    y_prob = np.concatenate(yp)

    # --- SANEAR y_true: deben ser 0/1 enteros ---
    if not np.issubdtype(y_true.dtype, np.integer):
        y_true = y_true.astype(np.int64, copy=False)

    uniq_before = np.unique(y_true)
    if not set(uniq_before).issubset({0, 1}):
        # Mapear "no-cero -> 1" (válido porque el problema es binario)
        y_true = (y_true != 0).astype(np.int64, copy=False)
        uniq_after = np.unique(y_true)
        print("[SANEAR y_true] Valores raros detectados:", uniq_before, "=> mapeados a", uniq_after)

    # 🔍 Debug: distribución y calidad de scores
  #  print("Eval TRAIN/VAL dist:", np.unique(y_true, return_counts=True),
  #        "| score finite ratio:", float(np.isfinite(y_prob).mean()),
  #        "| score var:", float(np.var(y_prob)))

    # Accuracy
    acc = accuracy_score(y_true, y_pred)

    # PRF1 + AUC
    unique_all = np.unique(np.concatenate([y_true, y_pred]))
    if set(unique_all).issubset({0, 1}):
        # --- Binario ---
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        # AUC binario solo si y_true tiene ambas clases
        if set(np.unique(y_true)) == {0, 1}:
            # y_prob para binario es 1D; sanear NaN/inf
            y_score = y_prob
            finite_mask = np.isfinite(y_score)
            y_score_clean = y_score[finite_mask]
            y_true_clean  = y_true[finite_mask]

            if y_score_clean.size == 0:
                auc = np.nan
            else:
                # Si tras filtrar hay ambas clases
                if set(np.unique(y_true_clean)) == {0, 1}:
                    # Scores constantes => AUC=0.5
                    if np.allclose(y_score_clean, y_score_clean[0]):
                        auc = 0.5
                    else:
                        try:
                            auc = roc_auc_score(y_true_clean, y_score_clean)
                        except Exception:
                            # Fallback por si alguna librería lanza
                            auc = 0.5 if np.allclose(y_score_clean, y_score_clean[0]) else np.nan
                else:
                    auc = np.nan
        else:
            auc = np.nan
    else:
        # --- Multiclase ---
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average_multiclass, zero_division=0
        )
        try:
            auc = roc_auc_score(y_true, y_prob, multi_class="ovo")
        except Exception:
            auc = np.nan

    metrics = dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc)
    return y_true, y_pred, y_prob, metrics


from sklearn.model_selection import StratifiedKFold
import numpy as np

def _make_stratified_splits_strict(y_all, n_splits=5, seed=42, max_tries=100):
    """
    Genera splits estratificados garantizando que en CADA fold
    haya al menos una muestra de cada clase, tanto en train como en val.

    Retorna:
      - splits: lista de (train_idx, val_idx)
      - used_seed: semilla usada (puede ser distinta si hubo que reintentar)
    """
    classes = np.unique(y_all)
    if len(classes) < 2:
        raise ValueError("Necesitas al menos dos clases para StratifiedKFold.")

    for try_seed in range(seed, seed + max_tries):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=try_seed)
        splits = list(skf.split(np.zeros_like(y_all), y_all))

        ok = True
        for tr_idx, va_idx in splits:
            if len(np.unique(y_all[tr_idx])) < 2 or len(np.unique(y_all[va_idx])) < 2:
                ok = False
                break
        if ok:
            return splits, try_seed

    raise RuntimeError(
        f"No se pudo generar una partición válida con {n_splits} folds tras {max_tries} intentos."
    )


def run_stratified_kfold(
    dataset,
    create_model_fn,
    device,
    n_splits=8,
    batch_size=32,
    num_workers=0,
    seed=42,
    out_dir="checkpoints/nyu_kfold",
    verbose_epochs=True,
    verbose_cv=False,
    train_dataset_builder=None,
    val_dataset_builder=None,
    generator=None,
    **train_kwargs
):
    """
    Ejecuta k-fold estratificado y reporta métricas de TRAIN y VALIDACIÓN.
    Garantiza que cada fold (train/val) tenga ambas clases {0,1} (vía _make_stratified_splits_strict).
    Retorna:
      - fold_metrics_val, avg_val, std_val
      - fold_metrics_train, avg_tr, std_tr
    """
    # ---- Semillas y carpeta de salida ----
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    # ---- Etiquetas para estratificación ----
    try:
        y_all = getattr(dataset, "y_np", None)
        if y_all is None:
            y_all = dataset.y
            y_all = y_all.cpu().numpy() if torch.is_tensor(y_all) else np.asarray(y_all)
    except AttributeError:
        y_all = np.array([_extract_label_from_item(dataset[i]) for i in range(len(dataset))])
    y_all = y_all.astype(int).ravel()
    assert len(y_all) == len(dataset), "Las etiquetas y el dataset no tienen la misma longitud"


    # ---- Splits estrictos (garantizan ambas clases en cada fold) ----
    splits, used_seed = _make_stratified_splits_strict(y_all, n_splits, seed)
    if verbose_cv and used_seed != seed:
        print(f"[Info] Ajusté random_state de {seed} a {used_seed} para obtener folds válidos.")

    # ---- Generator para DataLoader (shuffle reproducible) ----
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(used_seed)

    pin = _use_pinned(device)

    # ---- Logging de distribución por fold + asserts de seguridad ----
    if verbose_cv:
        from collections import Counter
        for f, (tr_idx, va_idx) in enumerate(splits, 1):
            print(f"Fold {f} | TRAIN dist: {Counter(y_all[tr_idx])} | VAL dist: {Counter(y_all[va_idx])}")

    fold_metrics_val = []
    fold_metrics_train = []

    # Evita colisión si el caller metió 'verbose' en train_kwargs
    local_train_kwargs = dict(train_kwargs)
    local_train_kwargs.pop('verbose', None)

    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        if verbose_cv:
            print(f"\n===== Fold {fold}/{n_splits} =====")

        # Seguridad extra: ambas clases en TR/VAL (ya garantizado, pero por si acaso)
        u_tr, u_va = np.unique(y_all[tr_idx]), np.unique(y_all[va_idx])
        assert set(u_tr) == {0, 1}, f"Fold {fold}: TRAIN no tiene ambas clases: {u_tr}"
        assert set(u_va) == {0, 1}, f"Fold {fold}: VAL no tiene ambas clases: {u_va}"

        # ---- Datasets por fold ----
        train_ds = train_dataset_builder(dataset, tr_idx) if callable(train_dataset_builder) else Subset(dataset, tr_idx)
        val_ds   = val_dataset_builder(dataset, va_idx)   if callable(val_dataset_builder)   else Subset(dataset, va_idx)

        # ---- DataLoaders ----
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, drop_last=True,
            worker_init_fn=_seed_worker, generator=generator,
            pin_memory=pin
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            worker_init_fn=_seed_worker, generator=generator,
            pin_memory=pin
        )

        # ---- Modelo por fold ----
        if isinstance(create_model_fn, nn.Module):
            raise TypeError("create_model_fn debe ser FUNCIÓN/CLASE (no instancia) y crear un modelo nuevo por fold.")
        model = create_model_fn().to(device)

        ckpt_base = os.path.join(out_dir, f"fold{fold}")

        # ---- Entrenar + métricas de VALIDACIÓN (tu rutina) ----
        history, y_true_val, y_pred_val, y_prob_val, metrics_val, _ = train_and_validate(
            model, train_loader, val_loader, device,
            checkpoint_path=ckpt_base + ".pt",
            verbose=verbose_epochs,
            **local_train_kwargs
        )

        # ---- Métricas de TRAIN con loader limpio (sin shuffle/drop_last) ----
        train_eval_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, drop_last=False,
            worker_init_fn=_seed_worker, generator=generator,
            pin_memory=pin
        )
        _, _, _, metrics_tr = _evaluate_loader(model, train_eval_loader, device)

        # ---- Guardar métricas ----
        mv = dict(metrics_val); mv['fold'] = fold
        mt = dict(metrics_tr);  mt['fold'] = fold
        fold_metrics_val.append(mv)
        fold_metrics_train.append(mt)

        if verbose_cv:
            print(f"[TRAIN] Acc:{mt['accuracy']:.4f} | Prec:{mt['precision']:.4f} | Rec:{mt['recall']:.4f} | F1:{mt['f1']:.4f} | AUC:{mt['auc']:.4f}")
            print(f"[VAL]   Acc:{mv['accuracy']:.4f} | Prec:{mv['precision']:.4f} | Rec:{mv['recall']:.4f} | F1:{mv['f1']:.4f} | AUC:{mv['auc']:.4f}")

    # ---- Promedio y std (robustos a NaNs) ----
    keys = ['accuracy', 'precision', 'recall', 'f1', 'auc']

    def _avg_std_safe(metrics_list, keys=keys):
        avg, std = {}, {}
        for k in keys:
            arr = np.array([m[k] for m in metrics_list], dtype=float)
            if np.all(np.isnan(arr)):
                avg[k], std[k] = np.nan, np.nan
            else:
                avg[k] = float(np.nanmean(arr))
                valid = np.isfinite(arr)
                std[k] = float(np.nanstd(arr[valid], ddof=1)) if valid.sum() >= 2 else np.nan
        return avg, std

    def _fmt(avg, std, keys=keys):
        f = lambda x: "N/A" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.4f}"
        return {k: f"{f(avg[k])} ± {f(std[k])}" for k in keys}

    avg_val, std_val = _avg_std_safe(fold_metrics_val)
    avg_tr,  std_tr  = _avg_std_safe(fold_metrics_train)

    if verbose_cv:
        print()
       # print(f"\n===== Promedio CV TRAIN ({n_splits} folds) =====")
        print(f'CV TRAIN ({n_splits} folds): {_fmt(avg_tr, std_tr)}')
      #  print(f"\n===== Promedio CV VALIDACIÓN ({n_splits} folds) =====")
        print(f'CV VALID ({n_splits} folds): {_fmt(avg_val, std_val)}')

    return fold_metrics_val, avg_val, std_val, fold_metrics_train, avg_tr, std_tr


