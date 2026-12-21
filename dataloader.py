# dataloader.py
# -*- coding: utf-8 -*-
from typing import Optional, List
import json
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.utils.data import get_worker_info

# ---------- Single (단일 시퀀스) ----------
class SingleSeqDataset(Dataset):
    def __init__(self, csv_path: str, sequence_col: Optional[str], label_col: Optional[str],
                 task: str, label_map_json: Optional[str] = None):
        assert task in ["classification","regression"]
        self.df = pd.read_csv(csv_path)

        if sequence_col is None:
            for c in ["Sequence", "Sequence_1", "Sequence_2"]:
                if c in self.df.columns:
                    sequence_col = c; break
        if sequence_col is None:
            raise ValueError("시퀀스 컬럼을 찾을 수 없습니다. --sequence_col 로 지정하세요.")
        self.sequence_col = sequence_col

        self.task = task
        self.label_col = label_col
        self.has_label = (label_col is not None and label_col in self.df.columns)

        self.label_map = None
        if self.has_label and task == "classification":
            y = self.df[label_col].astype(str).values
            uniq = sorted(pd.Series(y).unique())
            if not np.issubdtype(self.df[label_col].dtype, np.number):
                self.label_map = {u:i for i,u in enumerate(uniq)}
            if label_map_json:
                self.label_map = json.loads(label_map_json)

        if self.has_label and task == "regression":
            self.df[label_col] = pd.to_numeric(self.df[label_col], errors="coerce")

        self.samples = []
        for _, row in self.df.iterrows():
            seq = str(row[self.sequence_col])
            item = {"seq": seq}
            if self.has_label:
                if task == "classification":
                    yv = row[self.label_col]
                    if self.label_map is not None: yv = self.label_map[str(yv)]
                    item["y"] = int(yv)
                else:
                    item["y"] = float(row[self.label_col])
            self.samples.append(item)

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        return (s["seq"], s.get("y", None))

def collate_single(batch):
    seqs, ys = zip(*batch)
    seqs = list(seqs)
    if ys[0] is None: return seqs, None
    y = torch.tensor(ys)
    return seqs, y

# ---------- Pair (로커스 단위 REF/ALT) ----------
class PairSeqDataset(Dataset):
    """
    각 로우 = 하나의 로커스
    컬럼: Sequence_1(REF), Sequence_2(ALT), (선택) Phenotype
    """
    def __init__(self, csv_path: str,
                 sequence_col1: Optional[str], sequence_col2: Optional[str],
                 label_col: Optional[str], task: str, label_map_json: Optional[str] = None):
        assert task in ["classification","regression"]
        self.df = pd.read_csv(csv_path)

        sequence_col1 = sequence_col1 or "Sequence_1"
        sequence_col2 = sequence_col2 or "Sequence_2"
        if sequence_col1 not in self.df.columns or sequence_col2 not in self.df.columns:
            raise ValueError(f"입력 CSV에 '{sequence_col1}', '{sequence_col2}' 컬럼이 모두 필요합니다.")
        self.sequence_col1 = sequence_col1
        self.sequence_col2 = sequence_col2

        self.task = task
        self.label_col = label_col
        self.has_label = (label_col is not None and label_col in self.df.columns)

        self.label_map = None
        if self.has_label and task == "classification":
            y = self.df[label_col].astype(str).values
            uniq = sorted(pd.Series(y).unique())
            if not np.issubdtype(self.df[label_col].dtype, np.number):
                self.label_map = {u:i for i,u in enumerate(uniq)}
            if label_map_json: self.label_map = json.loads(label_map_json)

        if self.has_label and task == "regression":
            self.df[label_col] = pd.to_numeric(self.df[label_col], errors="coerce")

        self.samples = []
        for _, row in self.df.iterrows():
            seq_ref = str(row[self.sequence_col1])
            seq_alt = str(row[self.sequence_col2])
            item = {"seq_ref": seq_ref, "seq_alt": seq_alt}
            if self.has_label:
                if task == "classification":
                    yv = row[self.label_col]
                    if self.label_map is not None: yv = self.label_map[str(yv)]
                    item["y"] = int(yv)
                else:
                    item["y"] = float(row[self.label_col])
            self.samples.append(item)

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        return (s["seq_ref"], s["seq_alt"], s.get("y", None))

def collate_pair(batch):
    seq_r, seq_a, ys = zip(*batch)
    seq_r = list(seq_r); seq_a = list(seq_a)
    if ys[0] is None: return seq_r, seq_a, None
    y = torch.tensor(ys)
    return seq_r, seq_a, y

# ---------- Pair-Bag (long-form: 개인×로커스 여러 줄) ----------
class PairBagDataset(Dataset):
    """
    CSV: 각 로우가 개인×로커스 (long-form)
    필수 컬럼: Individual_ID, Sequence_1(REF), Sequence_2(ALT)
    선택 컬럼: Phenotype (개인 라벨; 그룹 내 동일하다고 가정)
    """
    def __init__(self, csv_path, id_col="Individual_ID",
                 seq_col1="Sequence_1", seq_col2="Sequence_2",
                 label_col="Phenotype", task="classification",
                 label_map_json=None, max_loci_per_bag=None, seed=42):
        self.df = pd.read_csv(csv_path)
        self.id_col = id_col; self.seq_col1 = seq_col1; self.seq_col2 = seq_col2
        self.label_col = label_col; self.task = task
        self.has_label = (label_col in self.df.columns) if label_col else False

        # 라벨 매핑
        self.label_map = None
        if self.has_label and task=="classification":
            y = self.df[label_col].astype(str).values
            uniq = sorted(pd.Series(y).unique())
            if not np.issubdtype(self.df[label_col].dtype, np.number):
                self.label_map = {u:i for i,u in enumerate(uniq)}
            if label_map_json: self.label_map = json.loads(label_map_json)
        if self.has_label and task=="regression":
            self.df[label_col] = pd.to_numeric(self.df[label_col], errors="coerce")

        # 그룹화
        self.groups = []
        for g, gdf in self.df.groupby(self.id_col):
            seq_r = gdf[self.seq_col1].astype(str).tolist()
            seq_a = gdf[self.seq_col2].astype(str).tolist()
            item = {"id": g, "seq_r": seq_r, "seq_a": seq_a}
            if self.has_label:
                yv = gdf[self.label_col].iloc[0]
                if self.label_map is not None: yv = self.label_map[str(yv)]
                item["y"] = int(yv) if task=="classification" else float(yv)
            self.groups.append(item)
        
        self.seed = seed if seed is not None else 0
        self.max_loci_per_bag = max_loci_per_bag

        # bag별 원본 로커스 수 M, 선택 인덱스, attn EMA 초기화
        self._Ms = [len(g["seq_r"]) for g in self.groups]   # SEP 아닌 Pair도 동일 키 사용
        K = self.max_loci_per_bag

        self._indices_per_bag = []
        self._attn_ema = []
        rng = np.random.default_rng(self.seed)
        for M in self._Ms:
            if (K is None) or (K >= M) or (K <= 0):
                idx = np.arange(M, dtype=np.int64)
            else:
                idx = rng.choice(M, size=K, replace=False)
            self._indices_per_bag.append(idx)
            self._attn_ema.append(np.zeros(M, dtype=np.float32))
        self.rng = np.random.default_rng(seed)

    def __len__(self): return len(self.groups)

    def __getitem__(self, i):
        # 선택 인덱스 적용 후 bag 반환 (+ bag index)
        g = self.groups[i]
        idx = self._indices_per_bag[i]
        seq_r = [g["seq_r"][j] for j in idx]
        seq_a = [g["seq_a"][j] for j in idx]
        y = g["y"] if "y" in g else None
        return seq_r, seq_a, y, i
    
    def update_alpha_ema(self, bag_indices, alpha_list, ema=0.9):
        """
        bag_indices: 리스트[int], 이번 배치에 포함된 bag의 인덱스
        alpha_list : 리스트[np.ndarray], 각 원소 shape=(K,)  (heads 평균된 α)
        ema        : 0~1, 클수록 과거 가중치 큼
        현재 에폭에서 사용된 부분 인덱스(self._indices_per_bag)를 기준으로 EMA 업데이트.
        """
        for b_idx, a in zip(bag_indices, alpha_list):
            idx = self._indices_per_bag[b_idx]          # 이번 배치에서 사용된 로커스 위치(K,)
            v = self._attn_ema[b_idx]                   # (M,)
            # 주의: a와 idx의 길이는 동일(K)
            v[idx] = ema * v[idx] + (1.0 - ema) * np.asarray(a, dtype=np.float32)
    
    def resample_epoch(self, epoch, warmup_epochs=3, keep_topk=32, temperature=1.0, shuffle_within=True):
        """
        warmup 전: 확률적(중복없이) 샘플링 (α EMA 있으면 softmax(α/τ), 없으면 균등)
        warmup 후: top-k(α EMA 기준) 고정 + 나머지(K-k)는 확률 샘플링(중복없이)
        """
        rng = np.random.default_rng(self.seed + 9973 * epoch)
        K = self.max_loci_per_bag
        if K is None or K <= 0:
            # 전체 사용 모드에서는 리샘플 불필요
            return
        keep_topk = max(0, min(int(keep_topk), K))  # 안전 가드

        for i, M in enumerate(self._Ms):
            if K >= M:   # 전체 사용
                self._indices_per_bag[i] = np.arange(M, dtype=np.int64)
                continue

            scores = self._attn_ema[i]                        # (M,)
            has_signal = bool(np.any(scores != 0.0))
            # 확률 분포 계산
            if (epoch <= warmup_epochs) or (not has_signal):
                # warmup: 균등 또는 soft 분포
                if has_signal and temperature is not None and temperature > 0:
                    p = np.exp(scores / max(1e-6, float(temperature)))
                    p = p / p.sum()
                else:
                    p = None  # 균등
                idx = rng.choice(M, size=K, replace=False, p=p)
            else:
                # steady: top-k 유지 + 나머지 확률 샘플
                if keep_topk > 0:
                    # argpartition으로 빠르게 top-k 인덱스
                    top_idx = np.argpartition(scores, -keep_topk)[-keep_topk:]
                else:
                    top_idx = np.array([], dtype=np.int64)
                mask = np.ones(M, dtype=bool); mask[top_idx] = False
                remain = np.where(mask)[0]
                rem_k = K - keep_topk
                if rem_k > 0:
                    if temperature is not None and temperature > 0:
                        p = np.exp(scores[remain] / max(1e-6, float(temperature)))
                        p = p / p.sum()
                    else:
                        p = None
                    samp = rng.choice(remain, size=rem_k, replace=False, p=p)
                    idx = np.concatenate([top_idx, samp])
                else:
                    idx = top_idx

            if shuffle_within:
                rng.shuffle(idx)
            self._indices_per_bag[i] = idx

def collate_bag(batch):
    # bag index까지 함께 묶어서 반환
    seq_rs, seq_as, ys, bag_idxs = zip(*batch)
    y = torch.tensor(ys) if ys[0] is not None else None
    bag_idxs = torch.tensor(bag_idxs, dtype=torch.long)
    return list(seq_rs), list(seq_as), y, bag_idxs

def collate_sep_bag(batch):
    # bag index까지 함께 묶어서 반환
    seq_rs, seq_as, ys, bag_idxs = zip(*batch)
    y = torch.tensor(ys) if ys[0] is not None else None
    bag_idxs = torch.tensor(bag_idxs, dtype=torch.long)
    return list(seq_rs), list(seq_as), y, bag_idxs

# ---------- NEW: Pair-SEP-Bag (한 줄에 [SEP]로 이어붙인 후 bag 분할) ----------
class PairSepBagDataset(Dataset):
    """
    CSV: 각 로우가 '하나의 bag'(예: 개인×유전자) 을 나타내며,
         Sequence_1(REF_concat), Sequence_2(ALT_concat) 에
         여러 로커스 윈도우가 [SEP] 토큰으로 이어붙어 있음.

    예)
      Individual_ID, Sequence_1, Sequence_2, Phenotype
      ID001, REF1 [SEP] REF2 [SEP] ... [SEP] REFm, ALT1 [SEP] ALT2 ... ALTm, AD

    파라미터:
      - sep_token: 분리 토큰 문자열 (기본 "[SEP]")
      - mismatch_policy:
          "error": REF/ALT 분할 개수 다르면 에러
          "min"  : 두 개수의 min 길이에 맞춰 절단
          "skip" : 해당 행을 건너뜀
      - max_loci_per_bag: bag당 최대 로커스 수(초과 시 무작위 서브샘플링)
    """
    def __init__(self, csv_path: str,
                 id_col: str = "Individual_ID",
                 seq_concat_col1: str = "Sequence_1",
                 seq_concat_col2: str = "Sequence_2",
                 label_col: Optional[str] = "Phenotype",
                 task: str = "classification",
                 label_map_json: Optional[str] = None,
                 sep_token: str = "[SEP]",
                 mismatch_policy: str = "error",  # "error" | "min" | "skip"
                 max_loci_per_bag: Optional[int] = None,
                 seed: int = 42,
                 strip_chars: str = " \t\r\n"):
        assert task in ["classification","regression"]
        assert mismatch_policy in ["error", "min", "skip"]
        self.df = pd.read_csv(csv_path)
        self.id_col = id_col
        self.seq_concat_col1 = seq_concat_col1
        self.seq_concat_col2 = seq_concat_col2
        self.sep_token = sep_token
        self.mismatch_policy = mismatch_policy
        self.max_loci_per_bag = max_loci_per_bag
        self.strip_chars = strip_chars

        self.task = task
        self.label_col = label_col
        self.has_label = (label_col is not None and label_col in self.df.columns)

        # 라벨 매핑
        self.label_map = None
        if self.has_label and task == "classification":
            y = self.df[label_col].astype(str).values
            uniq = sorted(pd.Series(y).unique())
            if not np.issubdtype(self.df[label_col].dtype, np.number):
                self.label_map = {u:i for i,u in enumerate(uniq)}
            if label_map_json:
                self.label_map = json.loads(label_map_json)
        if self.has_label and task == "regression":
            self.df[label_col] = pd.to_numeric(self.df[label_col], errors="coerce")

        # 한 행 = 하나의 bag 으로 파싱
        self.groups = []
        skipped = 0
        for ridx, row in self.df.iterrows():
            bag_id = row[self.id_col] if self.id_col in self.df.columns else f"row{ridx}"
            ref_concat = str(row[self.seq_concat_col1])
            alt_concat = str(row[self.seq_concat_col2])

            sep_pat = re.compile(rf"\s*{re.escape(self.sep_token)}\s*", flags=re.IGNORECASE)

            ref_list = [p.strip(self.strip_chars) for p in sep_pat.split(ref_concat)]
            alt_list = [p.strip(self.strip_chars) for p in sep_pat.split(alt_concat)]

            # 빈 토큰 제거
            ref_list = [p for p in ref_list if len(p) > 0]
            alt_list = [p for p in alt_list if len(p) > 0]

            if len(ref_list) == 0 or len(alt_list) == 0:
                # 빈 bag → 건너뜀
                skipped += 1
                continue

            if len(ref_list) != len(alt_list):
                if self.mismatch_policy == "error":
                    raise ValueError(
                        f"[PairSepBagDataset] REF/ALT 개수 불일치 at {bag_id}: "
                        f"len(REF)={len(ref_list)}, len(ALT)={len(alt_list)}"
                    )
                elif self.mismatch_policy == "min":
                    m = min(len(ref_list), len(alt_list))
                    ref_list = ref_list[:m]; alt_list = alt_list[:m]
                elif self.mismatch_policy == "skip":
                    skipped += 1
                    continue

            item = {"id": bag_id, "seq_r": ref_list, "seq_a": alt_list}
            if self.has_label:
                yv = row[self.label_col]
                if self.label_map is not None: yv = self.label_map[str(yv)]
                item["y"] = int(yv) if task == "classification" else float(yv)
            self.groups.append(item)

        if skipped > 0:
            print(f"[PairSepBagDataset] 경고: 유효하지 않아 건너뛴 행 수 = {skipped}")

        # --- 리샘플/EMA를 위해 필요한 상태 초기화 ---
        self.seed = seed if seed is not None else 0
        self.max_loci_per_bag = max_loci_per_bag
        self._Ms = [len(g["seq_r"]) for g in self.groups]
        K = self.max_loci_per_bag

        self._indices_per_bag = []
        self._attn_ema = []
        rng = np.random.default_rng(self.seed)
        for M in self._Ms:
            if (K is None) or (K >= M) or (K <= 0):
                idx = np.arange(M, dtype=np.int64)
            else:
                idx = rng.choice(M, size=K, replace=False)
            self._indices_per_bag.append(idx)
            self._attn_ema.append(np.zeros(M, dtype=np.float32))

        self.rng = np.random.default_rng(seed)  # (미사용이어도 유지)

    def __len__(self): return len(self.groups)

    def __getitem__(self, i):
        # 선택 인덱스 적용 후 bag 반환 (+ bag index)
        g = self.groups[i]
        idx = self._indices_per_bag[i]
        seq_r = [g["seq_r"][j] for j in idx]
        seq_a = [g["seq_a"][j] for j in idx]
        y = g["y"] if "y" in g else None
        return seq_r, seq_a, y, i

    # --- 배치 후 α EMA 업데이트 ---
    def update_alpha_ema(self, bag_indices, alpha_list, ema=0.9):
        for b_idx, a in zip(bag_indices, alpha_list):
            idx = self._indices_per_bag[b_idx]          # 이번 배치에서 사용된 로커스 위치(K,)
            v = self._attn_ema[b_idx]                   # (M,)
            v[idx] = ema * v[idx] + (1.0 - ema) * np.asarray(a, dtype=np.float32)

    # --- 에폭 시작 시 리샘플 (warmup/steady) ---
    def resample_epoch(self, epoch, warmup_epochs=3, keep_topk=32, temperature=1.0, shuffle_within=True):
        rng = np.random.default_rng(self.seed + 9973 * epoch)
        K = self.max_loci_per_bag
        if K is None or K <= 0:
            return
        keep_topk = max(0, min(int(keep_topk), K))  # 안전 가드

        for i, M in enumerate(self._Ms):
            if K >= M:
                self._indices_per_bag[i] = np.arange(M, dtype=np.int64)
                continue

            scores = self._attn_ema[i]                 # (M,)
            has_signal = bool(np.any(scores != 0.0))

            if (epoch <= warmup_epochs) or (not has_signal):
                # warmup: 균등 또는 soft 분포
                if has_signal and temperature is not None and temperature > 0:
                    p = np.exp(scores / max(1e-6, float(temperature)))
                    p = p / p.sum()
                else:
                    p = None
                idx = rng.choice(M, size=K, replace=False, p=p)
            else:
                # steady: top-k 유지 + 나머지 확률 샘플
                if keep_topk > 0:
                    top_idx = np.argpartition(scores, -keep_topk)[-keep_topk:]
                else:
                    top_idx = np.array([], dtype=np.int64)
                mask = np.ones(M, dtype=bool); mask[top_idx] = False
                remain = np.where(mask)[0]
                rem_k = K - keep_topk
                if rem_k > 0:
                    if temperature is not None and temperature > 0:
                        p = np.exp(scores[remain] / max(1e-6, float(temperature)))
                        p = p / p.sum()
                    else:
                        p = None
                    samp = rng.choice(remain, size=rem_k, replace=False, p=p)
                    idx = np.concatenate([top_idx, samp])
                else:
                    idx = top_idx

            if shuffle_within:
                rng.shuffle(idx)
            self._indices_per_bag[i] = idx
