# Thành phần XAI nội sinh M7: Tráo biến dẫn đường bởi độ nhạy (hoàn toàn mù tên cột bẫy).
#
# Quy trình 4 bước mỗi batch (từ epoch > warmup_epochs):
#   1. Đo xác suất dự đoán gốc p_orig (trong no_grad, tắt tạm dropout).
#   2. Lần lượt hoán đổi nhất quán từng biến ngữ nghĩa v để đo độ lệch |p_orig - p_pert^(v)|.
#   3. Chuẩn hóa thành tỷ trọng đóng góp s_{i,v} cho từng học sinh i, chọn v_i* = argmax_v s_{i,v}.
#   4. Chọn ngẫu nhiên p_perturb (50%) học sinh trong batch, tráo đồng bộ biến v_i* sang học sinh
#      khác (không trùng chính mình, không rò padding), GIỮ NGUYÊN nhãn đúng/sai y.

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from model import EDKTModel


_BASE_BLOCK_NAMES = {
    "skill_correct",
    "time_correct",
    "time_level",
    "first_action",
    "attempt_level",
    "skill_id",
    "correct",
}


def get_semantic_variables(feature_blocks: Sequence[str]) -> Tuple[str, ...]:
    """Nhóm các khối liên kết về biến ngữ nghĩa (để đảm bảo 0% mâu thuẫn liên khối khi tráo)."""
    out: List[str] = []
    if "skill_correct" in feature_blocks or "skill_id" in feature_blocks:
        out.append("skill")
    if "skill_correct" in feature_blocks or "time_correct" in feature_blocks or "correct" in feature_blocks:
        out.append("correct")
    if "time_level" in feature_blocks or "time_correct" in feature_blocks:
        out.append("time")
    if "first_action" in feature_blocks:
        out.append("first_action")
    if "attempt_level" in feature_blocks:
        out.append("attempt_level")
    # Các khối bổ sung (cột bẫy n_rand, n_spur, n_persist, school_tier...) giữ nguyên là 1 biến riêng
    for blk in feature_blocks:
        if blk not in _BASE_BLOCK_NAMES:
            out.append(blk)
    return tuple(out)


def extract_raw_ids(
    batch_dev: Dict[str, object], skill_num: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Khôi phục bộ chỉ số nguyên (skill_id, correct, time_level) kích thước [B, T]."""
    blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]
    skill_id = batch_dev["prev_skill"].to(torch.long)

    if "skill_correct" in blocks:
        correct = blocks["skill_correct"][..., skill_num:].sum(dim=-1).round().to(torch.long)
    elif "correct" in blocks:
        correct = blocks["correct"][..., 1].round().to(torch.long)
    else:
        raise KeyError("Thiếu cả khối 'skill_correct' và 'correct'.")

    if "time_level" in blocks:
        time_lvl = blocks["time_level"].argmax(dim=-1).to(torch.long)
    elif "time_correct" in blocks:
        time_num = blocks["time_correct"].size(-1) // 2
        time_lvl = (blocks["time_correct"].argmax(dim=-1) % time_num).to(torch.long)
    else:
        time_lvl = torch.zeros_like(skill_id)
    return skill_id, correct, time_lvl


def _shuffle_valid_1d(vals: torch.Tensor, mask: torch.Tensor, gen: Optional[torch.Generator]) -> torch.Tensor:
    out = torch.zeros_like(vals)
    valid = vals[mask]
    if valid.size(0) > 1:
        perm = torch.randperm(valid.size(0), generator=gen, device=vals.device)
        out[mask] = valid[perm]
    else:
        out[mask] = valid
    return out


def _shuffle_valid_block(blk: torch.Tensor, mask: torch.Tensor, gen: Optional[torch.Generator]) -> torch.Tensor:
    out = torch.zeros_like(blk)
    valid = blk[mask]
    if valid.size(0) > 1:
        perm = torch.randperm(valid.size(0), generator=gen, device=blk.device)
        out[mask] = valid[perm]
    else:
        out[mask] = valid
    return out


def perturb_single_var_consistent(
    batch_dev: Dict[str, object],
    feature_blocks: Sequence[str],
    block_dims: Dict[str, int],
    skill_num: int,
    var_name: str,
    gen: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Xáo trộn 1 biến ngữ nghĩa trên các token hợp lệ và mã hóa lại đồng bộ mọi khối liên quan."""
    blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]
    out = dict(blocks)
    mask: torch.Tensor = batch_dev["mask"]
    mask_f = mask.unsqueeze(-1).to(torch.float32)

    if var_name in ("skill", "correct", "time"):
        s_id, corr, t_lvl = extract_raw_ids(batch_dev, skill_num)
        s_use = _shuffle_valid_1d(s_id, mask, gen) if var_name == "skill" else s_id
        c_use = _shuffle_valid_1d(corr, mask, gen) if var_name == "correct" else corr
        t_use = _shuffle_valid_1d(t_lvl, mask, gen) if var_name == "time" else t_lvl
        time_num = block_dims.get("time_level", block_dims.get("time_correct", 8) // 2)

        if "skill_correct" in feature_blocks and var_name in ("skill", "correct"):
            sc_idx = (s_use + c_use * skill_num).clamp(0, block_dims["skill_correct"] - 1)
            out["skill_correct"] = F.one_hot(sc_idx, block_dims["skill_correct"]).float() * mask_f
        if "skill_id" in feature_blocks and var_name == "skill":
            out["skill_id"] = F.one_hot(s_use, block_dims["skill_id"]).float() * mask_f
        if "correct" in feature_blocks and var_name == "correct":
            out["correct"] = F.one_hot(c_use, block_dims["correct"]).float() * mask_f
        if "time_level" in feature_blocks and var_name == "time":
            out["time_level"] = F.one_hot(t_use, time_num).float() * mask_f
        if "time_correct" in feature_blocks and var_name in ("time", "correct"):
            tc_idx = (t_use + c_use * time_num).clamp(0, block_dims["time_correct"] - 1)
            out["time_correct"] = F.one_hot(tc_idx, block_dims["time_correct"]).float() * mask_f
    elif var_name in blocks:
        out[var_name] = _shuffle_valid_block(blocks[var_name], mask, gen)

    return out


def sample_derangement(n: int, device: torch.device, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sinh hoán vị không điểm cố định (perm[i] != i) để học sinh không bao giờ tự tráo với chính mình."""
    if n < 2:
        raise ValueError(f"Cần ít nhất 2 học sinh để hoán đổi, nhận được {n}.")
    ident = torch.arange(n, device=device)
    for _ in range(32):
        perm = torch.randperm(n, generator=gen, device=device)
        if torch.all(perm != ident):
            return perm
    shift = int(torch.randint(1, n, (1,), generator=gen, device=device).item())
    return (ident + shift) % n


def apply_student_swap_consistent(
    out_blocks: Dict[str, torch.Tensor],
    orig_blocks: Dict[str, torch.Tensor],
    raw_ids: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    lengths: torch.Tensor,
    feature_blocks: Sequence[str],
    block_dims: Dict[str, int],
    skill_num: int,
    var_name: str,
    student_indices: torch.Tensor,
    donor_perm: torch.Tensor,
) -> None:
    """Tráo biến `var_name` từ học sinh cho (donor) sang nhóm `student_indices`, 0% rò padding."""
    if student_indices.numel() == 0:
        return
    device = mask.device
    max_len = mask.size(1)
    donors = donor_perm[student_indices]
    t_grid = torch.arange(max_len, device=device).unsqueeze(0)
    # Quay vòng theo độ dài thực của học sinh cho để không bao giờ lấy trúng vùng padding
    src_t = t_grid % lengths[donors].clamp(min=1).unsqueeze(1)
    recip_mask_f = mask[student_indices].unsqueeze(-1).float()

    if var_name in ("skill", "correct", "time"):
        s_id, corr, t_lvl = raw_ids
        s_use = s_id[donors.unsqueeze(1), src_t] if var_name == "skill" else s_id[student_indices]
        c_use = corr[donors.unsqueeze(1), src_t] if var_name == "correct" else corr[student_indices]
        t_use = t_lvl[donors.unsqueeze(1), src_t] if var_name == "time" else t_lvl[student_indices]
        time_num = block_dims.get("time_level", block_dims.get("time_correct", 8) // 2)

        if "skill_correct" in feature_blocks and var_name in ("skill", "correct"):
            if out_blocks["skill_correct"] is orig_blocks["skill_correct"]:
                out_blocks["skill_correct"] = orig_blocks["skill_correct"].clone()
            sc_idx = (s_use + c_use * skill_num).clamp(0, block_dims["skill_correct"] - 1)
            out_blocks["skill_correct"][student_indices] = (
                F.one_hot(sc_idx, block_dims["skill_correct"]).float() * recip_mask_f
            )
        if "skill_id" in feature_blocks and var_name == "skill":
            if out_blocks["skill_id"] is orig_blocks["skill_id"]:
                out_blocks["skill_id"] = orig_blocks["skill_id"].clone()
            out_blocks["skill_id"][student_indices] = (
                F.one_hot(s_use, block_dims["skill_id"]).float() * recip_mask_f
            )
        if "correct" in feature_blocks and var_name == "correct":
            if out_blocks["correct"] is orig_blocks["correct"]:
                out_blocks["correct"] = orig_blocks["correct"].clone()
            out_blocks["correct"][student_indices] = (
                F.one_hot(c_use, block_dims["correct"]).float() * recip_mask_f
            )
        if "time_level" in feature_blocks and var_name == "time":
            if out_blocks["time_level"] is orig_blocks["time_level"]:
                out_blocks["time_level"] = orig_blocks["time_level"].clone()
            out_blocks["time_level"][student_indices] = (
                F.one_hot(t_use, time_num).float() * recip_mask_f
            )
        if "time_correct" in feature_blocks and var_name in ("time", "correct"):
            if out_blocks["time_correct"] is orig_blocks["time_correct"]:
                out_blocks["time_correct"] = orig_blocks["time_correct"].clone()
            tc_idx = (t_use + c_use * time_num).clamp(0, block_dims["time_correct"] - 1)
            out_blocks["time_correct"][student_indices] = (
                F.one_hot(tc_idx, block_dims["time_correct"]).float() * recip_mask_f
            )
    elif var_name in orig_blocks:
        if out_blocks[var_name] is orig_blocks[var_name]:
            out_blocks[var_name] = orig_blocks[var_name].clone()
        out_blocks[var_name][student_indices] = (
            orig_blocks[var_name][donors.unsqueeze(1), src_t, :] * recip_mask_f
        )


class XAIM7Augmentor:
    """Bộ tăng cường dữ liệu dẫn đường bởi độ nhạy XAI (hỗ trợ mode='m7' và đối chứng 'm7_random')."""

    def __init__(
        self,
        mode: str = "m7",
        p_perturb: float = 0.5,
        tau: float = 0.0,
        warmup_epochs: int = 3,
        chunk_branches: int = 4,
        eps: float = 1e-8,
    ):
        if mode not in ("m7", "m7_random"):
            raise ValueError(f"mode phải là 'm7' hoặc 'm7_random', nhận được '{mode}'.")
        self.mode = mode
        self.p_perturb = float(p_perturb)
        self.tau = float(tau)
        self.warmup_epochs = int(warmup_epochs)
        self.chunk_branches = max(1, int(chunk_branches))
        self.eps = float(eps)

    def _compute_student_sensitivity_shares(
        self,
        model: EDKTModel,
        batch_dev: Dict[str, object],
        vars_list: Sequence[str],
        gen: Optional[torch.Generator],
    ) -> torch.Tensor:
        """Tính tỷ trọng phụ thuộc s_{i,v} [B, F] cho từng học sinh bằng Perturbation Attribution."""
        mask: torch.Tensor = batch_dev["mask"]
        lengths: torch.Tensor = batch_dev["lengths"]
        target_skill: torch.Tensor = batch_dev["target_skill"]
        blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]

        branches = [blocks] + [
            perturb_single_var_consistent(
                batch_dev, model.feature_blocks, model.block_dims, model.skill_num, v_name, gen=gen
            )
            for v_name in vars_list
        ]

        # Tắt tạm dropout trong no_grad() để đo độ nhạy sạch, nhanh và không có nhiễu R-Drop
        old_in_p = model.input_dropout.p
        old_out_p = model.output_dropout.p
        model.input_dropout.p = 0.0
        model.output_dropout.p = 0.0
        try:
            with torch.no_grad():
                branch_probs: List[torch.Tensor] = []
                for start in range(0, len(branches), self.chunk_branches):
                    chunk = branches[start : start + self.chunk_branches]
                    m_cnt = len(chunk)
                    cat_blocks = {
                        k: torch.cat([b[k] for b in chunk], dim=0) for k in model.feature_blocks
                    }
                    cat_logits = model(cat_blocks, lengths.repeat(m_cnt), use_packed=True)
                    t_idx = target_skill.repeat(m_cnt, 1).unsqueeze(-1)
                    probs = torch.sigmoid(torch.gather(cat_logits, dim=-1, index=t_idx).squeeze(-1))
                    branch_probs.extend(probs.chunk(m_cnt, dim=0))
        finally:
            model.input_dropout.p = old_in_p
            model.output_dropout.p = old_out_p

        p_orig = branch_probs[0]
        mask_f = mask.float()
        denom = lengths.clamp(min=1).float()
        a_stu = torch.stack(
            [((p_orig - branch_probs[1 + k]).abs() * mask_f).sum(dim=-1) / denom for k in range(len(vars_list))],
            dim=-1,
        )
        return a_stu / (a_stu.sum(dim=-1, keepdim=True) + self.eps)

    def augment_batch(
        self,
        model: EDKTModel,
        batch_dev: Dict[str, object],
        epoch: int,
        gen: Optional[torch.Generator] = None,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Trả về (aug_batch, stats) — chỉ tráo đầu vào X, giữ nguyên nhãn mục tiêu y."""
        mask: torch.Tensor = batch_dev["mask"]
        lengths: torch.Tensor = batch_dev["lengths"]
        bsz = int(lengths.numel())
        vars_list = get_semantic_variables(model.feature_blocks)
        counts = {v: 0 for v in vars_list}

        # Warmup: chưa tráo biến để mô hình hình thành trọng số ban đầu
        if epoch <= self.warmup_epochs or bsz < 2 or self.p_perturb <= 0.0:
            return batch_dev, {"total_students": bsz, "intervened": 0, "var_counts": counts}

        device = mask.device
        k_sel = max(1, int(round(self.p_perturb * bsz)))
        chosen_idx = torch.randperm(bsz, generator=gen, device=device)[:k_sel]
        sel_mask = torch.zeros(bsz, dtype=torch.bool, device=device)
        sel_mask[chosen_idx] = True

        if self.mode == "m7":
            s_stu = self._compute_student_sensitivity_shares(model, batch_dev, vars_list, gen=gen)
            s_max, k_star = s_stu.max(dim=-1)
            eligible_mask = sel_mask & (s_max >= self.tau)
            target_var_idx = k_star
        else:
            eligible_mask = sel_mask
            target_var_idx = torch.randint(0, len(vars_list), (bsz,), generator=gen, device=device)

        eligible_indices = torch.nonzero(eligible_mask, as_tuple=False).squeeze(-1)
        if eligible_indices.numel() == 0:
            return batch_dev, {"total_students": bsz, "intervened": 0, "var_counts": counts}

        donor_perm = sample_derangement(bsz, device=device, gen=gen)
        orig_blocks: Dict[str, torch.Tensor] = batch_dev["blocks"]
        out_blocks = dict(orig_blocks)
        raw_ids = extract_raw_ids(batch_dev, model.skill_num)

        chosen_vars = target_var_idx[eligible_indices]
        for v_idx in chosen_vars.unique(sorted=True).tolist():
            v_name = vars_list[int(v_idx)]
            sub_idx = eligible_indices[chosen_vars == v_idx]
            apply_student_swap_consistent(
                out_blocks=out_blocks,
                orig_blocks=orig_blocks,
                raw_ids=raw_ids,
                mask=mask,
                lengths=lengths,
                feature_blocks=model.feature_blocks,
                block_dims=model.block_dims,
                skill_num=model.skill_num,
                var_name=v_name,
                student_indices=sub_idx,
                donor_perm=donor_perm,
            )
            counts[v_name] = int(sub_idx.numel())

        aug_batch = {
            "blocks": out_blocks,
            "lengths": lengths,
            "target_skill": batch_dev["target_skill"],
            "prev_skill": batch_dev["prev_skill"],
            "target_correct": batch_dev["target_correct"],
            "mask": mask,
        }
        return aug_batch, {
            "total_students": bsz,
            "intervened": int(eligible_indices.numel()),
            "var_counts": counts,
        }
