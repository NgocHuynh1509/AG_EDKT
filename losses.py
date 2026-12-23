# Các hàm mất mát bổ trợ:
#   1. DKTPlusLoss  : hàm điều chuẩn chuẩn Yeung & Yeung (2018) (L_r, L_w1, L_w2) — giảm lỗi ngược đơn điệu.
#   2. OracleM3Loss : mốc trần lý thuyết khi BIẾT TRƯỚC tên cột bẫy (chỉ dùng để tham chiếu, không phải đề xuất chính).

from typing import Dict, Sequence

import torch
import torch.nn.functional as F

from model import EDKTModel


def consistent_prev_skill(model: EDKTModel, batch_dev: Dict[str, object]) -> torch.Tensor:
    """Đọc lại prev_skill từ chính khối skill_correct đã qua tráo biến M7.

    Đảm bảo hàm phạt tái tạo L_r của DKT+ không mâu thuẫn khi M7 chọn tráo biến 'skill' hoặc 'correct'.
    """
    blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]
    mask: torch.Tensor = batch_dev["mask"]
    if "skill_correct" in blocks:
        sc_idx = blocks["skill_correct"].argmax(dim=-1)
        s_aug = (sc_idx % model.skill_num).to(torch.long)
        return torch.where(mask, s_aug, batch_dev["prev_skill"])
    if "skill_id" in blocks:
        s_aug = blocks["skill_id"].argmax(dim=-1).to(torch.long)
        return torch.where(mask, s_aug, batch_dev["prev_skill"])
    return batch_dev["prev_skill"]


class DKTPlusLoss:
    """Hàm mất mát DKT+ (tái tạo bước vừa làm L_r + làm mượt quỹ đạo L_w1, L_w2).

    L_dkt+ = lambda_r * L_r + lambda_w1 * L_w1 + lambda_w2 * L_w2   (dùng reduction='mean').
    """

    def __init__(
        self,
        lambda_r: float = 0.1,
        lambda_w1: float = 0.003,
        lambda_w2: float = 3.0,
    ):
        self.lambda_r = float(lambda_r)
        self.lambda_w1 = float(lambda_w1)
        self.lambda_w2 = float(lambda_w2)

    @staticmethod
    def _extract_prev_correct(model: EDKTModel, blocks: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "skill_correct" in blocks:
            return blocks["skill_correct"][..., model.skill_num :].sum(dim=-1).detach()
        if "correct" in blocks:
            return blocks["correct"][..., 1].detach()
        raise KeyError("Cần có khối 'skill_correct' hoặc 'correct' để tính DKTPlusLoss.")

    def __call__(
        self,
        model: EDKTModel,
        batch_dev: Dict[str, object],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        mask: torch.Tensor = batch_dev["mask"]
        prev_skill = consistent_prev_skill(model, batch_dev)
        prev_correct = self._extract_prev_correct(model, batch_dev["blocks"])

        # (1) L_r: đầu ra cho chính kỹ năng vừa làm ở bước t phải khớp đúng/sai vừa nhập
        prev_logits = model.extract_target_logits(logits, prev_skill, mask)
        l_r = F.binary_cross_entropy_with_logits(prev_logits, prev_correct[mask], reduction="mean")

        # (2) L_w1 & L_w2: làm mượt xác suất thành thạo giữa 2 bước liên tiếp hợp lệ
        valid_pair = mask[:, :-1] & mask[:, 1:]
        if torch.any(valid_pair):
            probs = torch.sigmoid(logits)
            diff_valid = (probs[:, 1:, :] - probs[:, :-1, :])[valid_pair]
            l_w1 = diff_valid.abs().mean()
            l_w2 = (diff_valid**2).mean()
        else:
            l_w1 = logits.new_zeros(())
            l_w2 = logits.new_zeros(())

        return self.lambda_r * l_r + self.lambda_w1 * l_w1 + self.lambda_w2 * l_w2


class OracleM3Loss:
    """Phạt độ nhạy trực tiếp trên cột bẫy ĐÃ BIẾT TRƯỚC (chỉ dùng làm mốc trần lý thuyết)."""

    def __init__(
        self,
        target_blocks: Sequence[str],
        lambda_m3: float = 50.0,
        eval_seed: int = 12345,
    ):
        self.target_blocks = tuple(target_blocks)
        self.lambda_m3 = float(lambda_m3)
        self.eval_seed = int(eval_seed)

    def _shuffle_targets(
        self, blocks: Dict[str, torch.Tensor], mask: torch.Tensor, training: bool
    ) -> Dict[str, torch.Tensor]:
        pert = dict(blocks)
        gen = None if training else torch.Generator(device=mask.device).manual_seed(self.eval_seed)
        for blk in self.target_blocks:
            orig = blocks[blk]
            valid_vals = orig[mask]
            if valid_vals.size(0) > 1:
                perm = torch.randperm(valid_vals.size(0), generator=gen, device=mask.device)
                shuffled = torch.zeros_like(orig)
                shuffled[mask] = valid_vals[perm]
                pert[blk] = shuffled
            else:
                pert[blk] = orig.clone()
        return pert

    def __call__(self, model: EDKTModel, batch_dev: Dict[str, object]) -> torch.Tensor:
        if self.lambda_m3 == 0.0:
            return next(model.parameters()).new_zeros(())

        mask: torch.Tensor = batch_dev["mask"]
        lengths: torch.Tensor = batch_dev["lengths"]
        target_skill: torch.Tensor = batch_dev["target_skill"]
        blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]
        pert_blocks = self._shuffle_targets(blocks, mask, training=model.training)

        cat_blocks = {k: torch.cat([blocks[k], pert_blocks[k]], dim=0) for k in model.feature_blocks}
        cat_lengths = torch.cat([lengths, lengths], dim=0)

        # Tắt tạm dropout nhưng giữ nguyên model.train() để cuDNN LSTM backward hoạt động nhanh
        old_in_p = model.input_dropout.p
        old_out_p = model.output_dropout.p
        model.input_dropout.p = 0.0
        model.output_dropout.p = 0.0
        try:
            cat_logits = model(cat_blocks, cat_lengths, use_packed=True)
        finally:
            model.input_dropout.p = old_in_p
            model.output_dropout.p = old_out_p

        orig_logits, pert_logits = cat_logits.chunk(2, dim=0)
        p_orig = torch.sigmoid(model.extract_target_logits(orig_logits, target_skill, mask))
        p_pert = torch.sigmoid(model.extract_target_logits(pert_logits, target_skill, mask))
        return self.lambda_m3 * torch.mean((p_orig - p_pert) ** 2)
