# trainer.py
# -*- coding: utf-8 -*-
import os, math, argparse, copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold

from util import set_seed, compute_metrics, print_model_data_info, save_checkpoint
from dataloader import (
    SingleSeqDataset, PairSeqDataset, PairBagDataset, PairSepBagDataset,
    collate_single, collate_pair, collate_bag, collate_sep_bag
)
from model import SinglePathTransformer, PairDeltaTransformer, PairDeltaBagModel
from encoders import DnaBert2Encoder, NucleotideTransformerEncoder


###########################################################################################
# 공용 유틸: α 평균화 (MIL 정규화/EMA용)
###########################################################################################
def _avg_alphas_for_ema(alpha_out):
    """
    alpha_out의 가능한 형태를 모두 수용해서
    배치 길이의 리스트[np.ndarray(K,)]로 반환.
    - 케이스 A(bag-first): alpha_out = [ [Tensor(Mi,)] * H ] * B
    - 케이스 B(head-first-tensor): alpha_out = [ Tensor(B,Mi) ] * H
    - 케이스 C(head-first-list):  alpha_out = [ [Tensor(Mi,)] * B ] * H
    """
    avg_list = []
    if not isinstance(alpha_out, list) or len(alpha_out) == 0:
        return avg_list

    # 케이스 A: bag-first
    if isinstance(alpha_out[0], list):
        for bag_alphas in alpha_out:
            if len(bag_alphas) == 0: continue
            a = torch.stack(bag_alphas, dim=0).mean(dim=0)  # (Mi,)
            avg_list.append(a.detach().cpu().numpy())
        return avg_list

    # 케이스 B/C: head-first
    if torch.is_tensor(alpha_out[0]):
        # head마다 (B,Mi)
        heads = [h.detach().cpu() for h in alpha_out]  # list of (B,Mi)
        mean_head = torch.stack(heads, dim=0).mean(dim=0)  # (B,Mi)
        for row in mean_head:  # B x Mi
            avg_list.append(row.numpy())
        return avg_list
    else:
        # head마다 리스트 길이 B, 각 원소 (Mi,)
        H = len(alpha_out); B = len(alpha_out[0]) if H > 0 else 0
        for b in range(B):
            rows = [alpha_out[h][b] for h in range(H)]
            a = torch.stack(rows, dim=0).mean(dim=0)
            avg_list.append(a.detach().cpu().numpy())
        return avg_list


###########################################################################################
# 공용 유틸: 파운데이션 인코더 빌더 (CPU에서 생성, 이후 필요 시 .to(device))
###########################################################################################
def build_foundation_encoder(args):
    if args.foundation_backbone == "none":
        return None

    cfg_over = {}
    if getattr(args, "foundation_intermediate_override", 0) and args.foundation_intermediate_override > 0:
        cfg_over["intermediate_size"] = int(args.foundation_intermediate_override)

    if args.foundation_backbone == "dnabert2":
        enc = DnaBert2Encoder(
            pretrained_name=args.pretrained_name or "zhihan1996/DNABERT-2-117M",
            pool=args.foundation_pool,
            gradient_checkpointing=args.foundation_grad_ckpt,
            use_bf16_amp=args.foundation_bf16,
            revision=args.pretrained_revision,
            attn_impl=args.foundation_attn_impl if args.foundation_attn_impl else None,
            config_overrides=(cfg_over if len(cfg_over)>0 else None),
        )
    elif args.foundation_backbone == "nt":
        enc = NucleotideTransformerEncoder(
            pretrained_name=args.pretrained_name or "InstaDeepAI/nucleotide-transformer-500m-1000g",
            pool=args.foundation_pool,
            gradient_checkpointing=args.foundation_grad_ckpt,
            use_bf16_amp=args.foundation_bf16,
            revision=args.pretrained_revision,
            attn_impl=args.foundation_attn_impl if args.foundation_attn_impl else None,
            config_overrides=(cfg_over if len(cfg_over)>0 else None),
        )
    else:
        raise ValueError(f"Unknown foundation_backbone: {args.foundation_backbone}")

    if args.freeze_foundation:
        for p in enc.parameters():
            p.requires_grad = False
    return enc


###########################################################################################
# 공용 유틸: 데이터셋/콜레이트, num_classes, 모델/criterion, 옵티마이저/스케줄러, 평가
###########################################################################################
def _make_dataset(args, csv_path, is_val=False):
    """현재 스크립트의 입력 모드에 맞춰 Dataset과 collate_fn을 생성."""
    if getattr(args, "pair_bag_mil", False) and getattr(args, "pair_bag_sep", False):
        ds = PairSepBagDataset(
            csv_path,
            id_col=args.id_col,
            seq_concat_col1=args.sequence_col1,
            seq_concat_col2=args.sequence_col2,
            label_col=args.label_col,
            task=args.task,
            label_map_json=args.label_map_json,
            sep_token=args.sep_token,
            mismatch_policy=args.sep_mismatch_policy,
            max_loci_per_bag=(args.val_max_loci_per_bag if (is_val and args.val_max_loci_per_bag and args.val_max_loci_per_bag>0)
                               else (args.max_loci_per_bag if (not is_val) else None)),
            seed=args.seed,
        )
        collate_fn = collate_sep_bag

    elif getattr(args, "pair_bag_mil", False):
        ds = PairBagDataset(
            csv_path,
            id_col=args.id_col,
            seq_col1=args.sequence_col1,
            seq_col2=args.sequence_col2,
            label_col=args.label_col,
            task=args.task,
            label_map_json=args.label_map_json,
            max_loci_per_bag=(args.val_max_loci_per_bag if (is_val and args.val_max_loci_per_bag and args.val_max_loci_per_bag>0)
                               else (args.max_loci_per_bag if (not is_val) else None)),
            seed=args.seed,
        )
        collate_fn = collate_bag

    else:
        # 필요 시 Single/Pair 분기 추가 가능
        raise ValueError("현재 스크립트는 --pair_bag_mil 설정에 맞춰 작성되었습니다.")

    return ds, collate_fn


def _infer_num_classes_from_dataset(args, train_ds):
    """train/val/test 공통의 num_classes 추론."""
    if args.task != "classification" or args.num_classes is not None:
        return args.num_classes
    if getattr(train_ds, "has_label", False):
        if hasattr(train_ds, "samples"):  # single/pair
            uniq = sorted(pd.Series([s["y"] for s in train_ds.samples]).unique())
        else:  # bag
            uniq = sorted(pd.Series([g["y"] for g in train_ds.groups]).unique())
        return 1 if len(uniq) == 2 else len(uniq)
    return 1


def _build_model_and_criterion(args, num_classes):
    """모델 + 손실함수 (둘 다 CPU에서 생성)."""
    ext_enc = build_foundation_encoder(args)

    if args.pair_bag_mil:
        encoder_cfg = dict(
            d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio, dropout=args.dropout,
            use_rope=not args.no_rope, cls_token=args.cls_token,
            num_classes=None, out_dim=None,
            ext_encoder=ext_enc, freeze_ext_encoder=args.freeze_foundation
        )
        model = PairDeltaBagModel(
            encoder_cfg,
            mil_hidden=args.mil_hidden, mil_heads=args.mil_heads, mil_dropout=args.mil_dropout,
            num_classes=(num_classes if args.task=="classification" else None),
            out_dim=(None if args.task=="classification" else 1)
        )

    elif args.pair_input:
        model = PairDeltaTransformer(
            d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio, dropout=args.dropout,
            use_rope=not args.no_rope, cls_token=args.cls_token,
            num_classes=(num_classes if args.task=="classification" else None),
            out_dim=(None if args.task=="classification" else 1),
            ext_encoder=ext_enc, freeze_ext_encoder=args.freeze_foundation
        )

    else:
        model = SinglePathTransformer(
            d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio, dropout=args.dropout,
            use_rope=not args.no_rope, cls_token=args.cls_token,
            num_classes=(num_classes if args.task=="classification" else None),
            out_dim=(None if args.task=="classification" else 1)
        )

    # criterion (CPU에서 생성; pos_weight가 텐서이므로 나중에 .to(device))
    if args.task == "classification":
        if num_classes == 1:
            pos_weight = torch.tensor([args.pos_weight]) if args.pos_weight > 0 else None
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    return model, criterion


def _build_optim_sched(args, model, train_len):
    """Optimizer / Scheduler 생성."""
    steps_per_epoch = max(1, (train_len // args.batch_size + (1 if train_len % args.batch_size else 0)))
    total_steps = steps_per_epoch * args.epochs

    def lr_lambda(step):
        if step < args.warmup_steps:
            return float(step) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def _forward_and_loss(args, model, batch, criterion, num_classes, device, use_cuda_amp):
    """train step 공통: batch 언패킹 → 모델 forward → loss 계산.
    반환: loss, logits, out_dict, bag_idxs
    """
    # unpack
    if args.pair_bag_mil:
        seq_rs, seq_as, y, bag_idxs = batch
    elif args.pair_input:
        seq_rs, seq_as, y = batch
        bag_idxs = None
    else:
        seq_rs, y = batch
        seq_as = None
        bag_idxs = None

    if y is not None:
        y = y.to(device)

    # autocast 컨텍스트
    if use_cuda_amp:
        ctx = torch.amp.autocast('cuda')
    else:
        class _NoOp:
            def __enter__(self): return None
            def __exit__(self, *exc): return False
        ctx = _NoOp()

    with ctx:
        if args.pair_bag_mil:
            out = model(seq_rs, seq_as)               # dict: out["out"], out["alphas"]
        elif args.pair_input:
            out = model(seq_rs, seq_as)
        else:
            out = model(seq_rs)

        logits = out["out"]
        if args.task == "classification" and num_classes == 1:
            loss_main = criterion(logits.squeeze(-1), y.float())
        elif args.task == "classification":
            loss_main = criterion(logits, y.long())
        else:
            loss_main = criterion(logits, y.float())

        # (선택) MIL 정규화
        loss = loss_main
        if args.pair_bag_mil and args.mil_reg > 0.0:
            avg_alphas = _avg_alphas_for_ema(out.get("alphas", []))
            if len(avg_alphas) > 0:
                if args.mil_reg_type == "topk":
                    regs = []
                    for a_np in avg_alphas:
                        a = torch.from_numpy(a_np).to(device)
                        k = max(1, int(a.numel() * args.mil_topk_ratio))
                        regs.append(1.0 - torch.topk(a, k, dim=0).values.sum())
                    loss_reg = torch.stack(regs).mean() if len(regs) > 0 else torch.tensor(0.0, device=device)
                else:  # entropy
                    regs = []
                    eps = 1e-8
                    for a_np in avg_alphas:
                        a = torch.from_numpy(a_np).to(device)
                        regs.append(-(a * (a + eps).log()).sum())
                    loss_reg = torch.stack(regs).mean() if len(regs) > 0 else torch.tensor(0.0, device=device)
                loss = loss_main + args.mil_reg * loss_reg

    return loss, logits, out, bag_idxs


@torch.no_grad()
def _eval_on_loader(args, model, loader, criterion, device):
    """검증/테스트 공용 평가(로짓 수집 → compute_metrics)."""
    model.eval()
    all_logits, all_labels, total_loss, n = [], [], 0.0, 0
    for batch in loader:
        if args.pair_bag_mil:
            seq_rs, seq_as, yb, _ = batch
            out = model(seq_rs, seq_as)
        elif args.pair_input:
            seq_rs, seq_as, yb = batch
            out = model(seq_rs, seq_as)
        else:
            seq_rs, yb = batch
            out = model(seq_rs)

        logits = out["out"]
        yb = yb.to(device) if yb is not None else None

        if args.task == "classification":
            if logits.shape[-1] == 1:
                loss = criterion(logits.squeeze(-1), yb.float())
            else:
                loss = criterion(logits, yb.long())
        else:
            loss = criterion(logits, yb.float())

        bs = logits.size(0)
        total_loss += loss.item() * bs
        n += bs
        all_logits.append(logits.detach().cpu()); all_labels.append(yb.detach().cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    # num_classes 추론(이진=1, 다중=logits.shape[-1])
    inferred_nc = (1 if logits.shape[-1] in [1] else logits.shape[-1]) if args.num_classes is None else args.num_classes
    metrics = compute_metrics(args.task, logits, labels, inferred_nc)
    return metrics, total_loss / max(1, n)


###########################################################################################
# 학습 루틴
###########################################################################################
def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # -------- Dataset / Loader --------
    train_ds, collate_fn = _make_dataset(args, args.train_csv, is_val=False)
    val_ds = None
    if args.val_csv:
        val_ds, _ = _make_dataset(args, args.val_csv, is_val=True)

    print(f"[Info] train dataset class = {type(train_ds).__name__}")
    if val_ds is not None:
        print(f"[Info] valid dataset class = {type(val_ds).__name__}")

    # -------- num_classes / Model / Criterion --------
    num_classes = _infer_num_classes_from_dataset(args, train_ds)
    model, criterion = _build_model_and_criterion(args, num_classes)  # CPU에서 생성
    model.to(device)        # 사용 직전에만 이동
    criterion.to(device)

    # -------- Optim / Scheduler --------
    optimizer, scheduler = _build_optim_sched(args, model, len(train_ds))  # 모델 이동 후 생성

    # -------- Dataloaders --------
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn) if val_ds else None

    use_cuda_amp = (args.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda') if use_cuda_amp else None

    best_auroc = float("-inf")
    best_acc   = float("-inf")

    os.makedirs(args.save_dir, exist_ok=True)
    writer = None if args.no_tb else SummaryWriter(log_dir=os.path.join(args.save_dir, args.tb_logdir, args.tb_name))

    if args.log_model_info:
        try:
            print_model_data_info(model, train_ds, val_ds, title="Model/Data Summary")
        except Exception as e:
            print(f"[Warn] print_model_data_info failed: {e}")

    # -------- Train Loop --------
    for epoch in range(1, args.epochs + 1):
        # 에폭 시작 시 리샘플링 (MIL)
        if args.pair_bag_mil and hasattr(train_ds, "resample_epoch") and (args.max_loci_per_bag is not None) and (args.max_loci_per_bag > 0):
            train_ds.resample_epoch(
                epoch=epoch,
                warmup_epochs=args.resample_warmup_epochs,
                keep_topk=args.resample_keep_topk,
                temperature=args.resample_temperature,
                shuffle_within=True
            )

        model.train()
        epoch_loss = 0.0
        it = enumerate(train_loader)
        if args.use_tqdm:
            it = tqdm(it, total=len(train_loader), ncols=100, desc=f"Epoch {epoch}/{args.epochs}")

        for _, batch in it:
            optimizer.zero_grad(set_to_none=True)

            loss, logits, out, bag_idxs = _forward_and_loss(
                args, model, batch, criterion, num_classes, device, use_cuda_amp
            )

            # backward & step
            if use_cuda_amp:
                scaler.scale(loss).backward()
                if args.max_grad_norm and args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

            scheduler.step()
            epoch_loss += loss.item()

            # α-EMA 업데이트
            if args.pair_bag_mil and (bag_idxs is not None) and hasattr(train_ds, "update_alpha_ema"):
                avg_alphas = _avg_alphas_for_ema(out.get("alphas", []))
                if len(avg_alphas) == len(bag_idxs):
                    train_ds.update_alpha_ema(
                        bag_indices=list(bag_idxs.detach().cpu().numpy()),
                        alpha_list=avg_alphas,
                        ema=args.resample_alpha_ema
                    )

            if args.use_tqdm:
                it.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        curr_lr = scheduler.get_last_lr()[0]
        print(f"[Epoch {epoch}] train_loss={avg_train_loss:.4f} lr={curr_lr:.2e}")
        if writer is not None:
            writer.add_scalar("train/loss", avg_train_loss, epoch)
            writer.add_scalar("train/lr", curr_lr, epoch)

        # -------- Validation --------
        run_val = (val_loader is not None) and (epoch % args.eval_every == 0)
        if run_val:
            metrics, val_loss = _eval_on_loader(args, model, val_loader, criterion, device)
            if args.task == "classification":
                print(f"[Val @Epoch {epoch}] loss={val_loss:.4f} | acc={metrics.get('acc', float('nan')):.4f} | "
                      f"f1={metrics.get('f1', float('nan')):.4f} | prec={metrics.get('precision', float('nan')):.4f} | "
                      f"recall={metrics.get('recall', float('nan')):.4f} | spec={metrics.get('specificity', float('nan')):.4f} | "
                      f"auroc={metrics.get('auroc', float('nan')):.4f} | auprc={metrics.get('auprc', float('nan')):.4f}")
                if writer is not None:
                    for k, v in metrics.items():
                        writer.add_scalar(f"val/{k}", v, epoch)
                    writer.add_scalar("val/loss", val_loss, epoch)

                auroc_val = metrics.get("auroc", float("nan"))
                acc_val   = metrics.get("acc", float("nan"))

                if auroc_val == auroc_val and auroc_val > best_auroc:
                    best_auroc = auroc_val
                    save_checkpoint(args.save_dir, args.tb_logdir, "best_auroc.pt",
                                    model, optimizer, scheduler, epoch, args,
                                    metrics={"auroc": auroc_val, "acc": acc_val})

                if acc_val == acc_val and acc_val > best_acc:
                    best_acc = acc_val
                    save_checkpoint(args.save_dir, args.tb_logdir, "best_acc.pt",
                                    model, optimizer, scheduler, epoch, args,
                                    metrics={"auroc": auroc_val, "acc": acc_val})
            else:
                print(f"[Val @Epoch {epoch}] loss={val_loss:.4f}")

        # -------- Epochic / Last Checkpoint --------
        if args.save_epoch and args.save_epoch > 0 and (epoch % args.save_epoch == 0):
            save_checkpoint(
                args.save_dir, args.tb_logdir, f"epoch{epoch:03d}.pt",
                model, optimizer, scheduler, epoch, args,
                metrics={"train_loss": avg_train_loss}
            )
        if epoch == args.epochs:
            save_checkpoint(
                args.save_dir, args.tb_logdir, "last.pt",
                model, optimizer, scheduler, epoch, args,
                metrics={"train_loss": avg_train_loss}
            )

    if writer is not None:
        writer.close()
    print("학습 완료.")


###########################################################################################
# Test only 실행
###########################################################################################
def run_test_only(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    """--mode test: 체크포인트 로드 후 --test_csv로 평가."""
    assert args.test_csv is not None, "--test_csv를 지정하세요."
    assert args.ckpt_path is not None and os.path.isfile(args.ckpt_path), "--ckpt_path(.pt)을 올바르게 지정하세요."

    # Dataset/Loader
    test_ds, collate_fn = _make_dataset(args, args.test_csv, is_val=True)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    # num_classes 추론 & 모델/criterion (CPU에서 생성)
    ncls = _infer_num_classes_from_dataset(args, test_ds)
    model, criterion = _build_model_and_criterion(args, ncls)

    # ckpt 로드 (CPU에서)
    state = torch.load(args.ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)

    # 사용 직전 이동
    model.to(device)
    criterion.to(device)

    # 평가
    metrics, loss = _eval_on_loader(args, model, test_loader, criterion, device)
    print("\n=== Test Metrics ===")
    print({**metrics, "loss": loss})


###########################################################################################
# K-fold 실행
###########################################################################################
def run_kfold(args):
    """--mode fold: args.train_csv를 K 분할하여 fold마다 학습. (GroupKFold 우선)"""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    assert args.train_csv is not None and os.path.isfile(args.train_csv), "--train_csv 경로가 필요합니다."
    assert args.kfold and args.kfold > 1, "--kfold는 2 이상이어야 합니다."

    df = pd.read_csv(args.train_csv)
    assert args.label_col in df.columns, f"{args.label_col} 컬럼이 필요합니다."
    y = df[args.label_col].values
    use_group = (args.id_col in df.columns)
    groups = df[args.id_col].values if use_group else None

    if use_group:
        splitter = GroupKFold(n_splits=args.kfold)
        splits = splitter.split(df, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
        splits = splitter.split(df, y)

    fold_metrics = []
    tmp_dir = os.path.join(args.save_dir, "_fold_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    for fi, (tr_idx, va_idx) in enumerate(splits):
        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)

        tr_csv = os.path.join(tmp_dir, f"train_fold{fi}.csv")
        va_csv = os.path.join(tmp_dir, f"val_fold{fi}.csv")
        tr_df.to_csv(tr_csv, index=False)
        va_df.to_csv(va_csv, index=False)

        # fold별 args 복제
        fargs = copy.deepcopy(args)
        fargs.mode = "train"
        fargs.train_csv = tr_csv
        fargs.val_csv = va_csv
        fargs.save_dir = os.path.join(args.save_dir, f"fold{fi}")
        os.makedirs(fargs.save_dir, exist_ok=True)

        print(f"\n==== [Fold {fi}/{args.kfold}] train={len(tr_df)} val={len(va_df)} save_dir={fargs.save_dir} ====")
        train(fargs)  # 기존 학습 루틴 재사용 (best_auroc.pt / best_acc.pt 저장됨)

        # fold 종료 후 best_auroc.pt가 있으면 그걸로 fold 검증 점수 다시 계산
        best_ckpt = os.path.join(fargs.save_dir, "runs", "best_auroc.pt")
        if not os.path.isfile(best_ckpt):
            # fallback: best_acc.pt
            best_ckpt = os.path.join(fargs.save_dir, "runs", "best_acc.pt")
        if os.path.isfile(best_ckpt):
            # 평가
            va_ds, collate_fn = _make_dataset(fargs, va_csv, is_val=True)
            va_loader = DataLoader(va_ds, batch_size=fargs.eval_batch_size, shuffle=False,
                                   num_workers=fargs.num_workers, pin_memory=True, collate_fn=collate_fn)

            ncls = _infer_num_classes_from_dataset(fargs, va_ds)
            model, criterion = _build_model_and_criterion(fargs, ncls)  # CPU에서 생성
            state = torch.load(best_ckpt, map_location="cpu")
            model.load_state_dict(state["model"], strict=False)

            # 사용 직전 이동
            model.to(device)
            criterion.to(device)

            m, l = _eval_on_loader(fargs, model, va_loader, criterion, device)
            m["loss"] = l
            fold_metrics.append(m)
            print(f"[Fold {fi}] {m}")
        else:
            print(f"[Fold {fi}] 경고: best 체크포인트를 찾지 못했습니다. (경로: {best_ckpt})")

    if len(fold_metrics) > 0:
        keys = sorted(fold_metrics[0].keys())
        mean_std = {k: (np.mean([m[k] for m in fold_metrics]),
                        np.std ([m[k] for m in fold_metrics])) for k in keys}
        print("\n=== K-fold CV (mean ± std) ===")
        for k,(mu,sd) in mean_std.items():
            print(f"{k}: {mu:.4f} ± {sd:.4f}")

        pd.DataFrame(fold_metrics).to_csv(os.path.join(args.save_dir, "kfold_metrics.csv"), index=False)


###########################################################################################
# Argument Parser
###########################################################################################
def parse_args():
    p = argparse.ArgumentParser(description="Differential Transformer (Single / Pair / Pair-Bag MIL)")
    # mode
    p.add_argument("--mode", type=str, choices=["train", "test", "fold"], default="train",
                   help="train: 기존 학습, test: 체크포인트로 테스트만, fold: K-fold 학습")
    p.add_argument("--kfold", type=int, default=5, help="fold 모드일 때의 분할 수 (기본 5)")
    p.add_argument("--test_csv", type=str, default=None, help="test 모드에서 사용할 CSV 경로")
    p.add_argument("--ckpt_path", type=str, default=None, help="test 모드에서 불러올 체크포인트(.pt)")

    # 데이터
    p.add_argument("--train_csv", type=str)  #, required=True )
    p.add_argument("--val_csv", type=str, default=None)
    p.add_argument("--id_col", type=str, default="Individual_ID", help="bag 식별자(개인)")

    # single-input
    p.add_argument("--sequence_col", type=str, default=None)

    # pair & pair-bag
    p.add_argument("--sequence_col1", type=str, default="Sequence_1", help="REF 시퀀스 컬럼")
    p.add_argument("--sequence_col2", type=str, default="Sequence_2", help="ALT 시퀀스 컬럼")
    p.add_argument("--pair_input", action="store_true", help="로커스 단위 Pair 입력")
    p.add_argument("--pair_bag_mil", action="store_true", help="개인 단위 MIL 입력")
    p.add_argument("--pair_bag_sep", action="store_true", help="[SEP] 이어붙인 한 행을 bag으로 읽기")
    p.add_argument("--sep_token", type=str, default="[SEP]")
    p.add_argument("--sep_mismatch_policy", type=str, choices=["error","min","skip"], default="error")
    p.add_argument("--label_col", type=str, default="Phenotype")
    p.add_argument("--label_map_json", type=str, default=None)

    # 태스크
    p.add_argument("--task", type=str, choices=["classification","regression"], default="classification")
    p.add_argument("--num_classes", type=int, default=None)
    p.add_argument("--pos_weight", type=float, default=0.0)

    # vanilla transformer 사용 시 모델 param
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no_rope", action="store_true")
    p.add_argument("--cls_token", action="store_true")

    # === Foundation backbone options ===
    p.add_argument("--foundation_backbone", type=str, choices=["none","dnabert2","nt"], default="none",
                   help="파운데이션 백본 선택 (none=기존 내부 인코더)")
    p.add_argument("--pretrained_name", type=str, default=None,
                   help="HuggingFace 모델 이름 (dnabert2/nt 공통). None이면 기본값")
    p.add_argument("--pretrained_revision", type=str, default=None,
                   help="특정 리비전/커밋을 쓰고 싶을 때")
    p.add_argument("--foundation_pool", type=str, choices=["cls","mean"], default="cls",
                   help="백본 풀링 방법")
    p.add_argument("--foundation_bf16", action="store_true", help="백본 인코더에서 bfloat16 autocast")
    p.add_argument("--foundation_grad_ckpt", action="store_true", help="백본 gradient checkpointing")
    p.add_argument("--foundation_attn_impl", type=str, default=None,
                   help="일부 모델의 어텐션 구현 지정 (예: flash_attention_2)")
    p.add_argument("--freeze_foundation", action="store_true", help="백본 파라미터 동결")
    p.add_argument("--foundation_intermediate_override", type=int, default=0,
                   help=">0 이면 config.intermediate_size를 강제로 이 값으로 설정(예: 8192)")

    # MIL 집계기
    p.add_argument("--mil_heads", type=int, default=2)
    p.add_argument("--mil_hidden", type=int, default=256)
    p.add_argument("--mil_dropout", type=float, default=0.1)
    p.add_argument("--mil_reg", type=float, default=0.0, help="MIL 정규화 가중치(0=off)")
    p.add_argument("--mil_reg_type", type=str, choices=["topk","entropy"], default="topk")
    p.add_argument("--mil_topk_ratio", type=float, default=0.1, help="top-k 비율 (0.05~0.2 권장)")

    # MIL sampling
    p.add_argument("--max_loci_per_bag", type=int, default=64, help="bag당 샘플링할 로커스 수 (None=전부)")
    p.add_argument("--val_max_loci_per_bag", type=int, default=0,
                   help="밸리데이션용 bag당 최대 로커스 수 (0 또는 음수 => 전체 사용)")
    p.add_argument("--resample_warmup_epochs", type=int, default=30,
                   help="warmup 동안은 확률적(중복없이) 선택, 이후에는 top-k 유지+나머지 리샘플")
    p.add_argument("--resample_keep_topk", type=int, default=32,
                   help="warmup 이후 매 에폭 보존할 상위 k(α 기준). k<=max_loci_per_bag")
    p.add_argument("--resample_alpha_ema", type=float, default=0.9,
                   help="배치별 α를 bag별 전로커스 점수로 EMA 업데이트할 때의 모멘텀(0~1)")
    p.add_argument("--resample_temperature", type=float, default=1.0,
                   help="확률 샘플링 온도. 낮을수록 상위 점수에 치우침")

    # 학습
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_dir", type=str, default="outputs/run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--use_tqdm", action="store_true")
    p.add_argument("--tb_logdir", type=str, default="runs")
    p.add_argument("--tb_name", type=str, default="diff-mil")
    p.add_argument("--no_tb", action="store_true")
    p.add_argument("--save_epoch", type=int, default=0,
                   help="에폭마다 체크포인트 저장 (epochXXX.pt)")

    p.add_argument("--log_model_info", action="store_true",
                   help="모델/데이터 요약 정보를 학습 시작 시 출력")

    return p.parse_args()


###########################################################################################
# Entry
###########################################################################################
if __name__ == "__main__":
    args = parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "test":
        run_test_only(args)
    elif args.mode == "fold":
        run_kfold(args)
