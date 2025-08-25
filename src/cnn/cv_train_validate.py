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
import torch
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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

# ------------------------------------------------------------
# Stratified 5-Fold (NYU) con control de verbosidad
# ------------------------------------------------------------
from inspect import isclass
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

from inspect import isclass
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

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

def run_stratified_kfold(
    dataset,
    create_model_fn,
    device,
    n_splits=8,                 # <=--- ahora configurable
    batch_size=32,
    num_workers=0,
    seed=42,
    out_dir="checkpoints/nyu_kfold",
    verbose_epochs=True,        # imprime métricas por época dentro del trainer
    verbose_cv=True,            # imprime resumen por fold y promedio final
    train_dataset_builder=None, # callable: (base_dataset, indices) -> Dataset (con augment SOLO en train)
    val_dataset_builder=None,   # callable: (base_dataset, indices) -> Dataset (sin augment)
    generator=None,             # torch.Generator opcional para DataLoader reproducible
    **train_kwargs              # epochs, lr, weight_decay, es_patience, save_best_on, early_stop_on, final_selection, class_weight_mode...
):
    """
    Ejecuta k-fold estratificado. Si pasas builders, puedes crear datasets
    distintos por fold (e.g., con augment en train y sin augment en val).

    Retorna: fold_metrics(list[dict]), avg(dict), std(dict)
    """
    # ---- Semillas y carpeta de salida ----
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    # ---- Etiquetas para estratificación ----
    try:
        y_all = dataset.y
        y_all = y_all.cpu().numpy() if torch.is_tensor(y_all) else np.asarray(y_all)
    except AttributeError:
        y_all = np.array([_extract_label_from_item(dataset[i]) for i in range(len(dataset))])
    y_all = y_all.astype(int).ravel()
    assert len(y_all) == len(dataset), "Las etiquetas y el dataset no tienen la misma longitud"

    # Validación: n_splits no puede exceder el mínimo por clase
    _, counts = np.unique(y_all, return_counts=True)
    min_per_class = int(counts.min())
    if n_splits > min_per_class:
        raise ValueError(
            f"n_splits={n_splits} excede el mínimo por clase ({min_per_class}). "
            f"Reduce n_splits o re-balancea."
        )

    # ---- Generator para DataLoader (shuffle reproducible) ----
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    # SOLO en CUDA usamos memoria "pinned"
    pin = _use_pinned(device)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics = []

    # Evita colisión si el caller metió 'verbose' en train_kwargs
    local_train_kwargs = dict(train_kwargs)
    local_train_kwargs.pop('verbose', None)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), 1):
        if verbose_cv:
            print(f"\n===== Fold {fold}/{n_splits} =====")

        # ---- Datasets por fold (augment SOLO en train) ----
        if callable(train_dataset_builder):
            train_ds = train_dataset_builder(dataset, tr_idx)
        else:
            train_ds = Subset(dataset, tr_idx)

        if callable(val_dataset_builder):
            val_ds = val_dataset_builder(dataset, va_idx)
        else:
            val_ds = Subset(dataset, va_idx)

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

        # ---- Entrenar y evaluar ----
        history, y_true, y_pred, y_prob, metrics, _ = train_and_validate(
            model, train_loader, val_loader, device,
            checkpoint_path=ckpt_base + ".pt",
            verbose=verbose_epochs,
            **local_train_kwargs
        )
        metrics['fold'] = fold
        fold_metrics.append(metrics)

        if verbose_cv:
            print(f"Fold {fold} — "
                  f"Acc:{metrics['accuracy']:.4f} | Prec:{metrics['precision']:.4f} "
                  f"| Rec:{metrics['recall']:.4f} | F1:{metrics['f1']:.4f} | AUC:{metrics['auc']:.4f}")

    # ---- Promedio y std (muestral) ----
    keys = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    vals = {k: np.array([m[k] for m in fold_metrics], dtype=float) for k in keys}
    avg  = {k: float(np.nanmean(vals[k])) for k in keys}
    std  = {k: float(np.nanstd(vals[k], ddof=1)) for k in keys}

    if verbose_cv:
        print(f"\n===== Promedio CV ({n_splits} folds) =====")
        print({k: f"{avg[k]:.4f} ± {std[k]:.4f}" for k in keys})

    return fold_metrics, avg, std


