# Vòng lặp huấn luyện thống nhất cho cả 6 cấu hình:
#   - edkt           : E-DKT gốc (chỉ L_BCE)
#   - dkt_plus       : E-DKT + DKT+ (L_BCE + 0.1*L_r + 0.003*L_w1 + 3.0*L_w2)
#   - m7             : E-DKT + XAI M7 (chỉ L_BCE trên X_swap)
#   - m7_random_dktp : Đối chứng tráo ngẫu nhiên + DKT+
#   - ag_edkt_plus   : ĐỀ XUẤT CHÍNH (E-DKT + M7 + DKT+)
#   - oracle_m3      : Mốc trần lý thuyết (biết trước tên cột bẫy, L_BCE + 50*M3)

import copy
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from data import make_loader, move_batch_to_device
from evaluate import evaluate_model
from losses import DKTPlusLoss, OracleM3Loss
from model import EDKTModel
from xai_m7 import XAIM7Augmentor


VALID_MODELS = ("edkt", "dkt_plus", "m7", "m7_random_dktp", "ag_edkt_plus", "oracle_m3")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_model(
    model_name: str,
    train_recs: List[Dict[str, object]],
    val_id_recs: List[Dict[str, object]],
    val_sh_recs: Optional[List[Dict[str, object]]],
    cfg: Config,
    skill_num: int,
    block_dims: Dict[str, int],
    device: torch.device,
    seed: int,
    trap_cols: Sequence[str] = (),
) -> Tuple[EDKTModel, Dict[str, object]]:
    """Huấn luyện 1 mô hình trên 1 fold và trả về (model_best, train_info)."""
    if model_name not in VALID_MODELS:
        raise ValueError(f"model_name '{model_name}' không hợp lệ. Chọn trong {VALID_MODELS}.")
    if model_name == "oracle_m3" and not trap_cols:
        raise ValueError("Chế độ 'oracle_m3' chỉ dùng khi kịch bản có cột bẫy để tham chiếu trần.")

    set_seed(seed)
    train_loader = make_loader(train_recs, cfg.feature_blocks, cfg.batch_size, shuffle=True, seed=seed)
    val_id_loader = make_loader(val_id_recs, cfg.feature_blocks, cfg.eval_batch_size, shuffle=False, seed=seed)
    val_sh_loader = (
        make_loader(val_sh_recs, cfg.feature_blocks, cfg.eval_batch_size, shuffle=False, seed=seed)
        if val_sh_recs is not None
        else None
    )

    model = EDKTModel(
        skill_num=skill_num,
        feature_blocks=cfg.feature_blocks,
        block_dims=block_dims,
        hidden_size=cfg.hidden_size,
        dropout=cfg.dropout,
        init_scale=cfg.init_scale,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # Bật thành phần tương ứng theo model_name
    dktp_fn = (
        DKTPlusLoss(cfg.lambda_r, cfg.lambda_w1, cfg.lambda_w2)
        if model_name in ("dkt_plus", "m7_random_dktp", "ag_edkt_plus")
        else None
    )
    m3_fn = OracleM3Loss(trap_cols, cfg.lambda_m3) if model_name == "oracle_m3" else None
    augmentor = None
    if model_name in ("m7", "ag_edkt_plus"):
        augmentor = XAIM7Augmentor("m7", cfg.p_perturb, cfg.tau, cfg.warmup_epochs)
    elif model_name == "m7_random_dktp":
        augmentor = XAIM7Augmentor("m7_random", cfg.p_perturb, cfg.tau, cfg.warmup_epochs)

    # Quy tắc chọn checkpoint chống rò rỉ (không chọn theo val_shifted_auc):
    #   - edkt, dkt_plus : chọn epoch có val_id_auc cao nhất.
    #   - oracle_m3      : chọn epoch có val_id_total_loss (BCE + M3) thấp nhất.
    #   - m7 family      : dùng last_epoch (tránh chọn sớm trước khi hết warmup).
    use_last_epoch = augmentor is not None
    best_state = None
    best_epoch = cfg.epochs
    best_score = -float("inf") if model_name in ("edkt", "dkt_plus") else float("inf")
    epoch_logs: List[Dict[str, object]] = []
    trap_set = set(trap_cols)

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train(True)
        total_bce, total_dktp, total_m3, total_tok = 0.0, 0.0, 0.0, 0
        intervened, trap_hits = 0, 0

        for batch in train_loader:
            b_dev = move_batch_to_device(batch, device, block_dims)

            # Bước 1: Tăng cường đầu vào dẫn đường bởi XAI (nếu dùng M7) -> X_swap
            if augmentor is not None:
                in_batch, stats = augmentor.augment_batch(model, b_dev, epoch=epoch)
                intervened += int(stats["intervened"])
                trap_hits += sum(int(stats["var_counts"].get(tc, 0)) for tc in trap_set)
            else:
                in_batch = b_dev

            # Forward qua E-DKT (chỉ 1 lần cho cả BCE và DKT+)
            logits = model(in_batch["blocks"], in_batch["lengths"], use_packed=True)
            mask = in_batch["mask"]
            v_logits = model.extract_target_logits(logits, in_batch["target_skill"], mask)
            v_targets = in_batch["target_correct"][mask]

            # Bước 2: Hàm mất mát tổng hợp
            l_bce = F.binary_cross_entropy_with_logits(v_logits, v_targets, reduction="mean")
            loss = l_bce
            l_dktp = logits.new_zeros(())
            l_m3 = logits.new_zeros(())

            if dktp_fn is not None:
                l_dktp = dktp_fn(model, in_batch, logits)
                loss = loss + l_dktp
            if m3_fn is not None:
                l_m3 = m3_fn(model, in_batch)
                loss = loss + l_m3

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            n_tok = int(v_targets.numel())
            total_tok += n_tok
            total_bce += float(l_bce.detach().item()) * n_tok
            total_dktp += float(l_dktp.detach().item()) * n_tok
            total_m3 += float(l_m3.detach().item()) * n_tok

        # Đánh giá validation sau mỗi epoch
        val_id = evaluate_model(model, val_id_loader, device)
        val_sh_auc = evaluate_model(model, val_sh_loader, device)["auc"] if val_sh_loader is not None else float("nan")
        det_p = (trap_hits / intervened) if (intervened > 0 and trap_set) else float("nan")

        if model_name == "oracle_m3":
            # Cộng thêm M3 loss trên tập val_id (cùng scale mean) để chọn checkpoint chuẩn
            model.eval()
            val_m3_sum, val_tok = 0.0, 0
            with torch.no_grad():
                for batch in val_id_loader:
                    b_dev = move_batch_to_device(batch, device, block_dims)
                    nt = int(b_dev["mask"].sum().item())
                    val_m3_sum += float(m3_fn(model, b_dev).item()) * nt
                    val_tok += nt
            val_total = val_id["loss"] + val_m3_sum / max(val_tok, 1)
            if val_total < best_score:
                best_score, best_epoch = val_total, epoch
                best_state = copy.deepcopy(model.state_dict())
        elif model_name in ("edkt", "dkt_plus"):
            if val_id["auc"] > best_score:
                best_score, best_epoch = val_id["auc"], epoch
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_epoch = epoch

        denom = max(total_tok, 1)
        epoch_logs.append(
            {
                "epoch": epoch,
                "bce_loss": total_bce / denom,
                "dktp_loss": total_dktp / denom,
                "m3_loss": total_m3 / denom,
                "det_p": det_p,
                "val_id_auc": val_id["auc"],
                "val_shifted_auc": val_sh_auc,
            }
        )

    elapsed = time.perf_counter() - t0
    if not use_last_epoch and best_state is not None:
        model.load_state_dict(best_state)

    info = {
        "model_name": model_name,
        "best_epoch": int(best_epoch),
        "elapsed_sec": float(elapsed),
        "epoch_logs": epoch_logs,
    }
    return model, info
