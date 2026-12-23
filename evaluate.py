# Đánh giá độc lập (chống tuần hoàn): AUC / RMSE / R2, lỗi ngược đơn điệu (mono_viol) & Exact Block-SHAP.

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader

from data import move_batch_to_device
from model import EDKTModel


def compute_auc_rmse_r2(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float]:
    """Tính (AUC, RMSE, R2), an toàn với tập chỉ có 1 lớp nhãn."""
    if len(y_true) == 0:
        return float("nan"), float("nan"), float("nan")
    rmse = float(np.sqrt(mean_squared_error(y_true, y_prob)))
    if len(np.unique(y_true)) < 2:
        return float("nan"), rmse, float("nan")
    fpr, tpr, _ = metrics.roc_curve(y_true, y_prob, pos_label=1)
    auc = float(metrics.auc(fpr, tpr))
    r2 = float(r2_score(y_true, y_prob))
    return auc, rmse, r2


def evaluate_model(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Chạy đánh giá (eval + no_grad) trả về loss, auc, rmse, r2."""
    model.eval()
    total_bce = 0.0
    total_tok = 0
    preds, targets = [], []

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            logits = model(b_dev["blocks"], b_dev["lengths"], use_packed=True)
            mask = b_dev["mask"]
            v_logits = model.extract_target_logits(logits, b_dev["target_skill"], mask)
            v_targets = b_dev["target_correct"][mask]
            bce = F.binary_cross_entropy_with_logits(v_logits, v_targets, reduction="mean")
            n_tok = int(v_targets.numel())
            total_bce += float(bce.item()) * n_tok
            total_tok += n_tok
            preds.append(torch.sigmoid(v_logits).cpu().numpy())
            targets.append(v_targets.cpu().numpy())

    y_true = np.concatenate(targets, axis=0)
    y_prob = np.concatenate(preds, axis=0)
    auc, rmse, r2 = compute_auc_rmse_r2(y_true, y_prob)
    return {"loss": total_bce / max(total_tok, 1), "auc": auc, "rmse": rmse, "r2": r2}


def compute_pedagogical_metrics(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Tính độ dao động (waviness_l1, waviness_l2) và tỷ lệ lỗi ngược đơn điệu (mono_viol)."""
    model.eval()
    w1_sum, w2_sum, w_cnt = 0.0, 0.0, 0
    pos_viol, pos_tot = 0, 0
    neg_viol, neg_tot = 0, 0

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            mask = b_dev["mask"]
            probs = torch.sigmoid(model(b_dev["blocks"], b_dev["lengths"], use_packed=True))
            valid_pair = mask[:, :-1] & mask[:, 1:]
            if not torch.any(valid_pair):
                continue

            diff = (probs[:, 1:, :] - probs[:, :-1, :])[valid_pair]
            w1_sum += float(diff.abs().sum().item())
            w2_sum += float((diff**2).sum().item())
            w_cnt += int(diff.numel())

            # Tại bước t >= 1, học sinh vừa làm kỹ năng prev_skill[t] với kết quả target_correct[t-1]
            cur_skill = b_dev["prev_skill"][:, 1:]
            cur_correct = b_dev["target_correct"][:, :-1]
            p_before = torch.gather(probs[:, :-1, :], -1, cur_skill.unsqueeze(-1)).squeeze(-1)
            p_after = torch.gather(probs[:, 1:, :], -1, cur_skill.unsqueeze(-1)).squeeze(-1)

            c_pos = valid_pair & (cur_correct > 0.5)
            c_neg = valid_pair & (cur_correct < 0.5)
            pos_tot += int(c_pos.sum().item())
            neg_tot += int(c_neg.sum().item())
            pos_viol += int((p_after[c_pos] < p_before[c_pos]).sum().item())
            neg_viol += int((p_after[c_neg] > p_before[c_neg]).sum().item())

    return {
        "waviness_l1": w1_sum / max(w_cnt, 1),
        "waviness_l2": w2_sum / max(w_cnt, 1),
        "mono_viol": (pos_viol + neg_viol) / max(pos_tot + neg_tot, 1),
        "mono_viol_pos": pos_viol / max(pos_tot, 1),
        "mono_viol_neg": neg_viol / max(neg_tot, 1),
    }


def _shuffle_baseline_blocks(
    blocks: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    gen: torch.Generator,
) -> Dict[str, torch.Tensor]:
    base = {}
    for k, orig in blocks.items():
        valid = orig[mask]
        out = torch.zeros_like(orig)
        if valid.size(0) > 1:
            perm = torch.randperm(valid.size(0), generator=gen, device=mask.device)
            out[mask] = valid[perm]
        else:
            out[mask] = valid
        base[k] = out
    return base


def compute_exact_block_shap(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
    max_students: int = 250,
    seed: int = 42,
) -> Dict[str, object]:
    """Tính Exact Block-SHAP chính xác trên toàn bộ 2^K tập con khối đặc trưng (không gian xác suất).

    Dùng làm thước đo kiểm toán độc lập (chuẩn vàng chống tuần hoàn) để đo tỷ trọng bám cột bẫy.
    """
    model.eval()
    block_names = list(model.feature_blocks)
    num_blocks = len(block_names)
    fact = [math.factorial(i) for i in range(num_blocks + 1)]
    gen = torch.Generator(device=device).manual_seed(seed)

    abs_phi_sums = {k: 0.0 for k in block_names}
    total_tokens = 0
    seen_students = 0
    max_local_err = 0.0

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            bsz = int(b_dev["lengths"].numel())
            if seen_students + bsz > max_students and seen_students > 0:
                break
            seen_students += bsz

            mask = b_dev["mask"]
            total_tokens += int(mask.sum().item())
            b_base = _shuffle_baseline_blocks(b_dev["blocks"], mask, gen)

            # Đánh giá tất cả 2^K tổ hợp bật/tắt khối
            coalition_out: List[torch.Tensor] = []
            for bitmask in range(1 << num_blocks):
                blocks_s = {
                    block_names[j]: (
                        b_dev["blocks"][block_names[j]] if (bitmask >> j) & 1 else b_base[block_names[j]]
                    )
                    for j in range(num_blocks)
                }
                logits = model(blocks_s, b_dev["lengths"], use_packed=True)
                v_logits = model.extract_target_logits(logits, b_dev["target_skill"], mask)
                coalition_out.append(torch.sigmoid(v_logits))

            phi_sum = torch.zeros_like(coalition_out[0])
            for j, name in enumerate(block_names):
                phi_j = torch.zeros_like(coalition_out[0])
                for s_mask in range(1 << num_blocks):
                    if (s_mask >> j) & 1:
                        continue
                    s_size = s_mask.bit_count()
                    w = (fact[s_size] * fact[num_blocks - s_size - 1]) / fact[num_blocks]
                    phi_j += w * (coalition_out[s_mask | (1 << j)] - coalition_out[s_mask])
                abs_phi_sums[name] += float(phi_j.abs().sum().item())
                phi_sum += phi_j

            # Kiểm tra tính chất local accuracy: sum(phi_j) == f(full) - f(empty)
            err = float((phi_sum - (coalition_out[(1 << num_blocks) - 1] - coalition_out[0])).abs().max().item())
            if err > max_local_err:
                max_local_err = err

            if seen_students >= max_students:
                break

    mean_abs = {k: abs_phi_sums[k] / max(total_tokens, 1) for k in block_names}
    total_abs = sum(mean_abs.values())
    shares = {k: (mean_abs[k] / total_abs if total_abs > 0 else 0.0) for k in block_names}
    return {
        "students": seen_students,
        "max_local_accuracy_err": max_local_err,
        "shares": shares,
    }
