# util.py (merged/extended)
# -*- coding: utf-8 -*-
import random, os
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from collections import Counter

from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, accuracy_score
)

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# IUPAC → {A,C,G,T} 확률 분포
IUPAC_TO_PROBS: Dict[str, List[float]] = {
    "A":[1,0,0,0],"C":[0,1,0,0],"G":[0,0,1,0],"T":[0,0,0,1],
    "R":[0.5,0,0.5,0], "Y":[0,0.5,0,0.5], "S":[0,0.5,0.5,0],
    "W":[0.5,0,0,0.5], "K":[0,0,0.5,0.5], "M":[0.5,0.5,0,0],
    "B":[0,1/3,1/3,1/3], "D":[1/3,0,1/3,1/3], "H":[1/3,1/3,0,1/3],
    "V":[1/3,1/3,1/3,0], "N":[0.25,0.25,0.25,0.25]
}

def _specificity_from_confmat(cm: np.ndarray) -> float:
    K = cm.shape[0]
    specs = []
    total = cm.sum()
    for i in range(K):
        TP = cm[i,i]
        FP = cm[:,i].sum() - TP
        FN = cm[i,:].sum() - TP
        TN = total - (TP + FP + FN)
        denom = TN + FP
        specs.append(float(TN)/denom if denom>0 else 0.0)
    return float(np.mean(specs))

def compute_metrics(task: str, logits: torch.Tensor, labels: torch.Tensor, num_classes: int):
    metrics = {}
    y_true = labels.cpu().numpy()

    if task == "classification":
        if num_classes == 1:
            probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            y_pred = (probs >= 0.5).astype(int)
            acc  = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec  = recall_score(y_true, y_pred, zero_division=0)
            f1   = f1_score(y_true, y_pred, zero_division=0)
            cm   = confusion_matrix(y_true, y_pred, labels=[0,1])
            spec = _specificity_from_confmat(cm)
            try: auroc = roc_auc_score(y_true, probs)
            except: auroc = float("nan")
            try: auprc = average_precision_score(y_true, probs)
            except: auprc = float("nan")
            metrics.update(dict(acc=acc, precision=prec, recall=rec, f1=f1,
                                specificity=spec, auroc=auroc, auprc=auprc))
        else:
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            y_pred = probs.argmax(axis=-1)
            acc  = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
            rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
            f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
            cm   = confusion_matrix(y_true, y_pred)
            spec = _specificity_from_confmat(cm)
            try: auroc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
            except: auroc = float("nan")
            try:
                import pandas as pd
                auprc = average_precision_score(pd.get_dummies(y_true).values, probs, average="macro")
            except: auprc = float("nan")
            metrics.update(dict(acc=acc, precision=prec, recall=rec, f1=f1,
                                specificity=spec, auroc=auroc, auprc=auprc))
    else:
        preds = logits.squeeze(-1)
        mse = F.mse_loss(preds, labels.float()).item()
        mae = F.l1_loss(preds, labels.float()).item()
        metrics["mse"] = mse; metrics["mae"] = mae
    return metrics


# === (추가) Binary 확률 기반 메트릭 ===
def compute_metrics_binary(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5):
    """
    y_prob: positive 클래스 확률 (N,)
    """
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    p = np.asarray(y_prob).reshape(-1)
    y_pred = (p >= thr).astype(int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred, labels=[0,1])
    spec = _specificity_from_confmat(cm)
    try: auroc = roc_auc_score(y_true, p)
    except: auroc = float("nan")
    try: auprc = average_precision_score(y_true, p)
    except: auprc = float("nan")

    return dict(acc=acc, precision=prec, recall=rec, f1=f1,
                specificity=spec, auroc=auroc, auprc=auprc)


# 모델 정보 로그 출력
def _dtype_nbytes(dt: torch.dtype) -> int:
    try:
        if torch.is_floating_point(torch.tensor(0, dtype=dt)):
            return torch.finfo(dt).bits // 8
        else:
            return torch.iinfo(dt).bits // 8
    except Exception:
        return 4  # fallback

def _count_params(model: torch.nn.Module):
    total = 0
    trainable = 0
    bytes_all = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        bytes_all += n * _dtype_nbytes(p.dtype)
    frozen = total - trainable
    return dict(
        total=total,
        trainable=trainable,
        frozen=frozen,
        size_mb=bytes_all / (1024**2)
    )

def _dataset_stats(ds):
    """
    ds: Bag 계열은 ds.groups를, Single/Pair 계열은 ds.samples를 가정
    """
    stats = {}
    if hasattr(ds, "groups"):  # Bag 형태
        import numpy as np
        from collections import Counter

        bags = len(ds.groups)
        raw_counts, labels = [], []
        for g in ds.groups:
            if "seq_r" in g and isinstance(g["seq_r"], (list, tuple)):
                raw_counts.append(len(g["seq_r"]))
            elif "seqs" in g and isinstance(g["seqs"], (list, tuple)):
                raw_counts.append(len(g["seqs"]))
            if "y" in g:
                labels.append(g["y"])

        # --- effective counts (실제로 학습에 들어가는 개수) ---
        eff_counts = None
        if hasattr(ds, "_indices_per_bag") and ds._indices_per_bag is not None:
            try:
                eff_counts = [int(len(ix)) for ix in ds._indices_per_bag]
            except Exception:
                eff_counts = None
        if eff_counts is None and hasattr(ds, "max_loci_per_bag"):
            K = getattr(ds, "max_loci_per_bag", None)
            if K is not None and K > 0:
                eff_counts = [min(c, K) for c in raw_counts]
        if eff_counts is None:
            eff_counts = raw_counts

        stats.update(dict(
            type="bag",
            num_bags=bags,
            raw_total_instances=int(np.sum(raw_counts)) if raw_counts else None,
            raw_avg_instances=(float(np.mean(raw_counts)) if raw_counts else None),
            raw_min_instances=(int(np.min(raw_counts)) if raw_counts else None),
            raw_max_instances=(int(np.max(raw_counts)) if raw_counts else None),
            eff_total_instances=int(np.sum(eff_counts)) if eff_counts else None,
            eff_avg_instances=(float(np.mean(eff_counts)) if eff_counts else None),
            eff_min_instances=(int(np.min(eff_counts)) if eff_counts else None),
            eff_max_instances=(int(np.max(eff_counts)) if eff_counts else None),
            label_dist=dict(Counter(labels)) if labels else None
        ))
    elif hasattr(ds, "samples"):  # 행 단위 샘플
        from collections import Counter
        samples = len(ds.samples)
        labels = [s["y"] for s in ds.samples if "y" in s]
        stats.update(dict(
            type="sample",
            num_samples=samples,
            label_dist=dict(Counter(labels)) if labels else None
        ))
    else:
        stats.update(dict(type="unknown", length=len(ds)))
    return stats


def _pretty_print_ds(name: str, st: dict):
    print(f"[Data] {name}:")
    if st["type"] == "bag":
        print(f"  - bags              : {st['num_bags']:,}")
        if st.get("raw_total_instances") is not None:
            print(f"  - available instances (raw)    : {st['raw_total_instances']:,}")
            print(f"    per bag (avg/min/max)        : {st['raw_avg_instances']:.2f} / "
                  f"{st['raw_min_instances']} / {st['raw_max_instances']}")
        if st.get("eff_total_instances") is not None:
            print(f"  - effective instances (sampled): {st['eff_total_instances']:,}")
            print(f"    per bag (avg/min/max)        : {st['eff_avg_instances']:.2f} / "
                  f"{st['eff_min_instances']} / {st['eff_max_instances']}")
        if st.get("label_dist") is not None:
            print(f"  - label distribution: {st['label_dist']}")
    elif st["type"] == "sample":
        print(f"  - samples           : {st['num_samples']:,}")
        if st.get("label_dist") is not None:
            print(f"  - label distribution: {st['label_dist']}")
    else:
        print(f"  - length            : {st['length']:,}")


def print_model_data_info(model: torch.nn.Module, train_ds, val_ds=None, title: str = "Model/Data Summary"):
    """
    모델 파라미터/용량 + 데이터 통계를 깔끔하게 출력
    """
    print(f"\n========== {title} ==========")
    pc = _count_params(model)
    print("[Model]")
    print(f"  - total params      : {pc['total']:,}")
    print(f"  - trainable params  : {pc['trainable']:,}")
    print(f"  - frozen params     : {pc['frozen']:,}")
    print(f"  - approx size (MB)  : {pc['size_mb']:.2f} MB")
    try:
        per_mod = []
        for name, p in model.named_parameters():
            per_mod.append((name, p.numel()))
        per_mod.sort(key=lambda x: x[1], reverse=True)
        topk = per_mod[:5]
        print("  - top-5 heavy params:")
        for n, c in topk:
            print(f"      • {n:40s}  {c:,}")
    except Exception:
        pass

    _pretty_print_ds("train", _dataset_stats(train_ds))
    if val_ds is not None:
        _pretty_print_ds("valid", _dataset_stats(val_ds))
    print("================================\n")

# === checkpoint save helper ===
def save_checkpoint(save_dir, subdir, name, model, optimizer, scheduler, epoch, args, metrics=None):
    path = os.path.join(save_dir, subdir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "args": vars(args),
        "metrics": metrics,
    }
    torch.save(payload, path)
    print(f"⚑ Saved checkpoint → {path}")

# === (추가) best 판단 함수 ===
def better(v_new, v_best, key: str):
    """
    val_metric 기준으로 best 여부 판단
    - acc/f1/auroc: 높을수록 좋음
    - loss: 낮을수록 좋음
    """
    if key in ["auroc", "f1", "acc"]:
        return (v_best is None) or (v_new > v_best)
    elif key == "loss":
        return (v_best is None) or (v_new < v_best)
    return False
