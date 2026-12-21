# model.py
# -*- coding: utf-8 -*-
import math
from typing import List, Optional, Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from util import IUPAC_TO_PROBS

# =========================
# RoPE
# =========================
def apply_rope(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    B,H,L,Dh = q.shape
    assert Dh % 2 == 0
    q = q.view(B,H,L,Dh//2,2); k = k.view(B,H,L,Dh//2,2)
    cos = freqs_cis[...,0].unsqueeze(0).unsqueeze(0)
    sin = freqs_cis[...,1].unsqueeze(0).unsqueeze(0)
    q0,q1 = q[...,0], q[...,1]; k0,k1 = k[...,0], k[...,1]
    q_rot0 = q0*cos - q1*sin;  q_rot1 = q0*sin + q1*cos
    k_rot0 = k0*cos - k1*sin;  k_rot1 = k0*sin + k1*cos
    q_out = torch.stack([q_rot0,q_rot1], dim=-1).view(B,H,L,Dh)
    k_out = torch.stack([k_rot0,k_rot1], dim=-1).view(B,H,L,Dh)
    return q_out, k_out

def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None, dtype=None) -> torch.Tensor:
    assert head_dim % 2 == 0
    device = device or torch.device("cpu")
    dtype = dtype or torch.get_default_dtype()
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    t = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
    freqs = t * inv_freq.unsqueeze(0)
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    return torch.stack([cos, sin], dim=-1)

# =========================
# Blocks
# =========================
class RotaryMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, rope_cache: Optional[torch.Tensor] = None):
        B,L,D = x.shape; H,Dh = self.n_heads, self.d_head
        q = self.q_proj(x).view(B,L,H,Dh).transpose(1,2)
        k = self.k_proj(x).view(B,L,H,Dh).transpose(1,2)
        v = self.v_proj(x).view(B,L,H,Dh).transpose(1,2)
        if rope_cache is not None:
            q, k = apply_rope(q, k, rope_cache)
        attn = torch.matmul(q, k.transpose(-1,-2)) / math.sqrt(Dh)
        if attn_mask is not None:
            attn = attn + attn_mask.to(attn.dtype)
        w = F.softmax(attn, dim=-1); w = self.dropout(w)
        out = torch.matmul(w, v).transpose(1,2).contiguous().view(B,L,D)
        return self.o_proj(out)

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mha   = RotaryMHA(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model)
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor], rope_cache: torch.Tensor):
        h  = self.mha(self.norm1(x), attn_mask=attn_mask, rope_cache=rope_cache)
        x  = x + self.drop1(h)
        h2 = self.mlp(self.norm2(x))
        x  = x + self.drop2(h2)
        return x

# =========================
# Embedding
# =========================
class IUPACTokenEmbed(nn.Module):
    """중앙 분기 없이 단일 경로: IUPAC 확률 → Linear(d_model)"""
    def __init__(self, d_model: int, pad_char: str = "N"):
        super().__init__()
        self.proj = nn.Linear(4, d_model, bias=False)
        self.pad_char = pad_char

    @staticmethod
    def _char_to_probs(ch: str) -> torch.Tensor:
        return torch.tensor(IUPAC_TO_PROBS.get(ch.upper(), IUPAC_TO_PROBS["N"]), dtype=torch.float32)

    def forward(self, seqs: List[str]):
        B = len(seqs)
        L = max(len(s) for s in seqs)
        padded = [s + (self.pad_char * (L - len(s))) for s in seqs]

        probs = torch.zeros(B, L, 4, dtype=torch.float32)
        attn_mask = torch.zeros(B, 1, 1, L, dtype=torch.float32)
        for b, s in enumerate(padded):
            valid_len = len(seqs[b])
            if valid_len < L:
                attn_mask[b, :, :, valid_len:] = float("-inf")
            for i, ch in enumerate(s):
                probs[b, i] = self._char_to_probs(ch)

        dev = self.proj.weight.device
        probs = probs.to(dev)
        x = self.proj(probs)  # (B,L,D)
        return x, attn_mask

# =========================
# Encoders
# =========================
class _BaseEncoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, mlp_ratio, dropout, use_rope, cls_token):
        super().__init__()
        self.layers   = nn.ModuleList([EncoderBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.use_rope = use_rope
        self.cls_token = cls_token
        if cls_token:
            self.cls_param = nn.Parameter(torch.zeros(1,1,d_model))
            nn.init.trunc_normal_(self.cls_param, std=0.02)
        self.d_head = d_model // n_heads

    def encode(self, x: torch.Tensor, attn_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B,L,D = x.shape
        if self.cls_token:
            cls = self.cls_param.expand(B,-1,-1)
            x = torch.cat([cls, x], dim=1)
            cls_mask = torch.zeros(B,1,1,1, device=x.device, dtype=attn_mask.dtype)
            attn_mask = torch.cat([cls_mask, attn_mask], dim=-1)
            L = L+1
        rope_cache = None
        if self.use_rope:
            rope_cache = build_rope_cache(L, self.d_head, device=x.device, dtype=x.dtype)
        for blk in self.layers:
            x = blk(x, attn_mask=attn_mask, rope_cache=rope_cache)
        return self.final_ln(x), attn_mask

    @staticmethod
    def pool(x: torch.Tensor, attn_mask: torch.Tensor, has_cls: bool) -> torch.Tensor:
        if has_cls: return x[:,0,:]
        B,L,D = x.shape
        valid = (attn_mask > -1e4).to(x.dtype).view(B,L)
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (x * valid.unsqueeze(-1)).sum(dim=1) / denom

# 단일 입력(참고용)
class SinglePathTransformer(nn.Module):
    def __init__(self, d_model=256, n_layers=4, n_heads=8, mlp_ratio=4.0, dropout=0.1,
                 use_rope=True, cls_token=False, num_classes: Optional[int]=None, out_dim: Optional[int]=None):
        super().__init__()
        self.embed = IUPACTokenEmbed(d_model)
        self.encoder = _BaseEncoder(d_model, n_layers, n_heads, mlp_ratio, dropout, use_rope, cls_token)
        d = d_model
        if num_classes is not None:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, (1 if num_classes==1 else num_classes)))
        elif out_dim is not None:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out_dim))
        else:
            self.head = None
        self.has_cls = cls_token

    def forward(self, seqs: List[str], return_all: bool=False):
        device = next(self.parameters()).device
        x, am = self.embed(seqs)
        x, am = x.to(device), am.to(device)
        z, am = self.encoder.encode(x, am)
        h = self.encoder.pool(z, am, self.has_cls)
        out = {"h": h}
        if self.head is not None:
            out["out"] = self.head(h)
        if return_all:
            out["z"] = z; out["attn_mask"] = am
        return out

# 쌍 입력(REF/ALT) → Δ
class PairDeltaTransformer(nn.Module):
    """
    (수정) 외부 백본 인코더(ext_encoder)를 옵션으로 지원.
    - ext_encoder가 주어지면, 내부 임베딩/트랜스포머 대신 ext_encoder(seqs)->(B,d)를 사용
    - 이후 Δ=h_alt - h_ref 를 동일하게 계산
    """
    def __init__(self, d_model=256, n_layers=4, n_heads=8, mlp_ratio=4.0, dropout=0.1,
                 use_rope=True, cls_token=False, num_classes: Optional[int]=None, out_dim: Optional[int]=None,
                 ext_encoder: Optional[nn.Module] = None,   # ★ 추가
                 freeze_ext_encoder: bool = False):          # ★ 추가
        super().__init__()
        self.d_model = d_model
        self.use_rope = use_rope
        self.cls_token = cls_token

        # ---- (A) 외부 백본 경로 ----
        self.ext_encoder = ext_encoder
        if self.ext_encoder is not None:
            # 외부 인코더 hidden size를 d_model로 동기화(다운스트림 모듈과 일치)
            if hasattr(self.ext_encoder, "d_model"):
                self.d_model = int(self.ext_encoder.d_model)
            if freeze_ext_encoder:
                for p in self.ext_encoder.parameters():
                    p.requires_grad = False
        else : 
            self.embed = IUPACTokenEmbed(d_model)
            self.encoder = _BaseEncoder(d_model, n_layers, n_heads, mlp_ratio, dropout, use_rope, cls_token)
            self.has_cls = cls_token
            pass
        
        # 최종 head (Δ 임베딩에 적용)
        self.head = None
        if num_classes is not None:
            self.head = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, num_classes))
        elif out_dim is not None:
            self.head = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, out_dim))

    def _encode_with_ext(self, seqs: List[str]) -> torch.Tensor:
        assert self.ext_encoder is not None
        return self.ext_encoder(seqs)   # (B, d)

    def forward(self, seqs_ref: List[str], seqs_alt: List[str], return_all: bool=False):
        device = next(self.parameters()).device

        if self.ext_encoder is not None:
            # 외부 백본: REF/ALT 각각 (B,d) 풀링 → Δ
            h_ref = self._encode_with_ext(seqs_ref)     # (B,d)
            h_alt = self._encode_with_ext(seqs_alt)     # (B,d)
            h_delta = h_alt - h_ref                     # (B,d)
            out = {"h_ref": h_ref, "h_alt": h_alt, "h_delta": h_delta}
            if self.head is not None:
                out["out"] = self.head(h_delta)
            return out

        # ref
        x_r, am_r = self.embed(seqs_ref); x_r, am_r = x_r.to(device), am_r.to(device)
        z_r, am_r = self.encoder.encode(x_r, am_r)
        h_r = self.encoder.pool(z_r, am_r, self.has_cls)
        # alt
        x_a, am_a = self.embed(seqs_alt); x_a, am_a = x_a.to(device), am_a.to(device)
        z_a, am_a = self.encoder.encode(x_a, am_a)
        h_a = self.encoder.pool(z_a, am_a, self.has_cls)
        h_delta = h_a - h_r
        out = {"h_ref": h_r, "h_alt": h_a, "h_delta": h_delta}
        if self.head is not None:
            out["out"] = self.head(h_delta)
        if return_all:
            out.update({"z_ref": z_r, "z_alt": z_a, "attn_mask_ref": am_r, "attn_mask_alt": am_a})
        return out
        raise NotImplementedError("ext_encoder가 None이면 내부 인코더 경로를 구현/유지하세요.")

# =========================
# MIL 집계기 & Bag 모델
# =========================
class GatedAttentionMIL(nn.Module):
    """Ilse et al., 2018 스타일 게이티드 어텐션. heads>1이면 concat."""
    def __init__(self, d, hidden=256, heads=1, dropout=0.1):
        super().__init__()
        self.V = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.Tanh()) for _ in range(heads)])
        self.U = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.Sigmoid()) for _ in range(heads)])
        self.W = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(heads)])
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d)
        self.heads = heads

    def forward(self, H: torch.Tensor):
        """
        H: (B, M, d) 또는 (1, M, d)
        return:
          Z: (B, d*heads)
          alphas: list of (B, M) 길이=heads
        """
        H = self.ln(H)
        alphas = []
        head_outs = []
        for v,u,w in zip(self.V, self.U, self.W):
            A = w(self.dropout(v(H) * u(H))).squeeze(-1)  # (B,M)
            alpha = torch.softmax(A, dim=-1)              # (B,M)
            alphas.append(alpha)
            head_outs.append((alpha.unsqueeze(-1) * H).sum(dim=1))  # (B,d)
        Z = torch.cat(head_outs, dim=-1)  # (B, d*heads)
        return Z, alphas

class PairDeltaBagModel(nn.Module):
    """
    Bag(MIL): 각 개인의 다수 로커스(REF/ALT 윈도우)를 입력 → Δ 임베딩 → Gated-Attention 집계 → 로짓
    - encoder_cfg: PairDeltaTransformer 생성 인자(헤드 없음 권장)
    """
    def __init__(self, encoder_cfg: dict, mil_hidden=256, mil_heads=1, mil_dropout=0.1,
                 num_classes: Optional[int]=None, out_dim: Optional[int]=None):
        super().__init__()
        enc_cfg = dict(encoder_cfg)
        enc_cfg["num_classes"] = None
        enc_cfg["out_dim"] = None
        # ★ enc_cfg 안에 'ext_encoder'와 'freeze_ext_encoder'가 있으면 그대로 전달
        self.encoder = PairDeltaTransformer(**enc_cfg)
        d = self.encoder.d_model  # 외부 백본이면 그 hidden size로 동기화
        self.agg = GatedAttentionMIL(d, hidden=mil_hidden, heads=mil_heads, dropout=mil_dropout)
        out_d = d * mil_heads
        if num_classes is not None:
            self.head = nn.Sequential(nn.LayerNorm(out_d), nn.Linear(out_d, (1 if num_classes==1 else num_classes)))
        elif out_dim is not None:
            self.head = nn.Sequential(nn.LayerNorm(out_d), nn.Linear(out_d, out_dim))
        else:
            self.head = None

    def forward(self, batch_seq_r: List[List[str]], batch_seq_a: List[List[str]]):
        """
        batch_seq_* : 길이 B의 리스트, 각 원소는 길이 Mi의 문자열 리스트
        """
        device = next(self.parameters()).device
        # 1) 모든 로커스를 평탄화해서 한번에 인코딩(속도↑)
        flat_r, flat_a, lengths = [], [], []
        for rr, aa in zip(batch_seq_r, batch_seq_a):
            assert len(rr) == len(aa), "REF/ALT 개수가 다릅니다."
            lengths.append(len(rr))
            flat_r += rr
            flat_a += aa
        if len(flat_r) == 0:
            raise ValueError("빈 bag이 포함되어 있습니다.")
        enc = self.encoder(flat_r, flat_a)              # h_delta: (sumM, d)
        H_all = enc["h_delta"].to(device)

        # 2) bag별로 분할 후 어텐션 집계(패딩 없이 루프; 오버헤드는 매우 작음)
        H_bags = torch.split(H_all, lengths, dim=0)     # tuple of (Mi, d)
        bag_embeds = []
        all_alphas = []  # list of list(heads) of (Mi,)
        for H in H_bags:
            H = H.unsqueeze(0)                          # (1, Mi, d)
            Z, alphas = self.agg(H)                     # Z: (1, d*heads), alphas: list of (1, Mi)
            bag_embeds.append(Z)                        # list of (1, d*heads)
            all_alphas.append([a.squeeze(0) for a in alphas])  # -> list(heads) of (Mi,)
        H_bag = torch.cat(bag_embeds, dim=0).to(device) # (B, d*heads)

        out = {"bag_h": H_bag, "alphas": all_alphas}
        if self.head is not None:
            out["out"] = self.head(H_bag)
        return out
