# encoders.py
# -*- coding: utf-8 -*-
"""
HuggingFace 기반 파운데이션 백본을 최소 변경으로 꽂아넣기 위한 래퍼 모듈.
- BaseEncoder: 공통 인터페이스
- DnaBert2Encoder
- NucleotideTransformerEncoder
주의: pip install transformers 필요
"""

from typing import List, Literal, Optional, Dict
import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModel, AutoTokenizer
try:
    from transformers import EsmModel  # ESM 전용 클래스
except Exception:
    EsmModel = None
    


PoolType = Literal["cls", "mean"]


class BaseEncoder(nn.Module):
    """
    공통 인터페이스: 입력 DNA 문자열 리스트 -> 풀링 임베딩 (B, d)
    """
    def __init__(self, d_model: int, pool: PoolType = "cls"):
        super().__init__()
        assert pool in ("cls", "mean")
        self.d_model = d_model
        self.pool = pool

    @torch.inference_mode(False)
    def forward(self, seqs: List[str]) -> torch.Tensor:
        """
        구현체에서 토크나이즈/모델 호출 후 (B, d) 리턴.
        """
        raise NotImplementedError


def _clean_seqs(seqs: List[str]) -> List[str]:
    # 대문자, 공백 제거, U->T 치환. (IUPAC 문자는 토크나이저에 맡기되, 많으면 성능 영향)
    out = []
    for s in seqs:
        s = str(s).strip().upper().replace(" ", "")
        s = s.replace("U", "T")
        out.append(s)
    return out


def _masked_mean(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    # last_hidden: (B, T, d), attn_mask: (B, T)
    mask = attn_mask.unsqueeze(-1).to(last_hidden.dtype)  # (B,T,1)
    summed = (last_hidden * mask).sum(dim=1)              # (B,d)
    denom = mask.sum(dim=1).clamp(min=1e-6)               # (B,1)
    return summed / denom


# encoders.py (_HFAutoEncoder.__init__ 수정)
# encoders.py (_HFAutoEncoder.__init__ 교체)
class _HFAutoEncoder(BaseEncoder):
    def __init__(
        self,
        pretrained_name: str,
        pool: PoolType = "cls",
        gradient_checkpointing: bool = False,
        use_bf16_amp: bool = False,
        trust_remote_code: bool = True,
        revision: Optional[str] = None,
        attn_impl: Optional[str] = None,
        config_overrides: Optional[Dict[str, int]] = None,
    ):
        if AutoTokenizer is None or AutoModel is None:
            raise ImportError("transformers 패키지가 필요합니다. `pip install transformers` 후 재시도하세요.")
        super().__init__(d_model=0, pool=pool)

        # 1) 토크나이저
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_name, use_fast=True, trust_remote_code=trust_remote_code, revision=revision
        )
        # NT v2 계열은 pad_token 미정인 경우가 있어 안전하게 설정
        if getattr(self.tokenizer, "pad_token", None) is None:
            self.tokenizer.pad_token = getattr(self.tokenizer, "eos_token", None) or "[PAD]"

        # 2) 참고용 cfg (첫 로드에는 명시하지 않음)
        cfg = AutoConfig.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code, revision=revision)
        if config_overrides:
            for k, v in config_overrides.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)

        # 3) 로더 유틸
        model_kwargs = dict(trust_remote_code=trust_remote_code)
        if revision is not None:
            model_kwargs["revision"] = revision
        if attn_impl is not None:
            model_kwargs["attn_implementation"] = attn_impl

        is_esm = (getattr(cfg, "model_type", None) == "esm") or ("esm" in cfg.__class__.__name__.lower())

        def _load_without_cfg():
            # 체크포인트가 들고 있는 정확한 config를 그대로 사용 (가장 안전)
            if is_esm and EsmModel is not None:
                return EsmModel.from_pretrained(pretrained_name, **model_kwargs)
            return AutoModel.from_pretrained(pretrained_name, **model_kwargs)

        def _load_with_cfg(c):
            if is_esm and EsmModel is not None:
                return EsmModel.from_pretrained(pretrained_name, config=c, **model_kwargs)
            return AutoModel.from_pretrained(pretrained_name, config=c, **model_kwargs)

        def _extract_from_classifier():
            # 예전에 잘 되던 경로: 분류모델을 로드 후 베이스 인코더만 추출
            clf = AutoModelForSequenceClassification.from_pretrained(
                pretrained_name, trust_remote_code=True, revision=revision
            )
            for attr in ("base_model", "bert", "esm", "model", "backbone"):
                if hasattr(clf, attr) and getattr(clf, attr) is not None:
                    print(f"[Foundation] loaded via classifier-extract path (attr='{attr}')")
                    return getattr(clf, attr)
            print("[Foundation] classifier-extract path fallback → AutoModel")
            return AutoModel.from_pretrained(pretrained_name, trust_remote_code=True, revision=revision)

        # 1차: config 미지정 로드(가장 안전)
        try:
            self.auto_model = _load_without_cfg()
        except Exception as e1:
            # 2차: 분류모델에서 베이스 추출 (ESM/NT v2에서 매우 잘 맞음)
            try:
                self.auto_model = _extract_from_classifier()
            except Exception as e2:
                # 3차: 로컬 cfg로 직접 로드하되, size mismatch면 8× 보정
                try:
                    self.auto_model = _load_with_cfg(cfg)
                except RuntimeError as e3:
                    msg = str(e3)
                    if "size mismatch" in msg and hasattr(cfg, "hidden_size"):
                        hs = int(getattr(cfg, "hidden_size", 0) or 0)
                        inter = getattr(cfg, "intermediate_size", None)
                        expected_inter = 8 * hs if hs > 0 else None
                        if expected_inter and (inter is None or int(inter) != expected_inter):
                            print(f"[NT/ESM auto-fix] intermediate_size {inter} → {expected_inter} 로 보정 후 재로딩")
                            setattr(cfg, "intermediate_size", expected_inter)
                            self.auto_model = _load_with_cfg(cfg)
                        else:
                            raise
                    else:
                        raise

        self.auto_model.eval()
        if gradient_checkpointing:
            try:
                self.auto_model.gradient_checkpointing_enable()
            except Exception:
                pass
        self.use_bf16_amp = use_bf16_amp

        # hidden size 추론 및 로그
        try:
            self.d_model = int(self.auto_model.config.hidden_size)
        except Exception:
            dummy = torch.zeros(1, 2, dtype=torch.long)
            with torch.no_grad():
                out = self.auto_model(input_ids=dummy, attention_mask=dummy)
            self.d_model = out.last_hidden_state.size(-1)
        try:
            inter = getattr(self.auto_model.config, "intermediate_size", None)
            print(f"[Foundation] model_type={getattr(self.auto_model.config,'model_type',None)} "
                  f"hidden_size={self.d_model}, intermediate_size={inter}")
        except Exception:
            pass

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.auto_model.parameters()).device
        seqs = _clean_seqs(seqs)
        toks = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        toks = {k: v.to(device) for k, v in toks.items()}
        autocast_dtype = torch.bfloat16 if self.use_bf16_amp else None
        with torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_dtype else torch.enable_grad():
            out = self.auto_model(**toks)
            last_hidden = out.last_hidden_state  # (B, T, d)
            if self.pool == "cls":
                h = last_hidden[:, 0, :]        # (B, d)
            else:
                h = _masked_mean(last_hidden, toks["attention_mask"])
        return h


class DnaBert2Encoder(_HFAutoEncoder):
    """
    DNABERT-2 래퍼.
    예) pretrained_name:
       - "zhihan1996/DNABERT-2-117M"
       - "zhihan1996/DNABERT-2-326M"
    """
    def __init__(
        self,
        pretrained_name: str = "zhihan1996/DNABERT-2-117M",
        pool: PoolType = "cls",
        gradient_checkpointing: bool = False,
        use_bf16_amp: bool = False,
        revision: Optional[str] = None,
        attn_impl: Optional[str] = None,
        config_overrides: Optional[Dict[str, int]] = None
    ):
        super().__init__(
            pretrained_name=pretrained_name,
            pool=pool,
            gradient_checkpointing=gradient_checkpointing,
            use_bf16_amp=use_bf16_amp,
            revision=revision,
            attn_impl=attn_impl,
            config_overrides=config_overrides
        )


class NucleotideTransformerEncoder(_HFAutoEncoder):
    """
    Nucleotide Transformer 래퍼.
    예) pretrained_name:
       - "InstaDeepAI/nucleotide-transformer-500m-1000g"
       - "InstaDeepAI/nucleotide-transformer-250m-1000g"
       - "InstaDeepAI/nucleotide-transformer-50m-1000g"
    """
    def __init__(
        self,
        pretrained_name: str = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        pool: PoolType = "cls",
        gradient_checkpointing: bool = False,
        use_bf16_amp: bool = False,
        revision: Optional[str] = None,
        attn_impl: Optional[str] = None,
        config_overrides: Optional[Dict[str, int]] = None
    ):
        super().__init__(
            pretrained_name=pretrained_name,
            pool=pool,
            gradient_checkpointing=gradient_checkpointing,
            use_bf16_amp=use_bf16_amp,
            revision=revision,
            attn_impl=attn_impl,
            config_overrides=config_overrides
        )
