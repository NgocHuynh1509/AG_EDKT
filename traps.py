# Các phương pháp tạo bẫy tương quan giả (shortcut) và dịch chuyển phân phối tự nhiên (OOD).
# Bao gồm đầy đủ 6 kịch bản kiểm chứng trong nghiên cứu:
#   1. step_trap (n_spur, rho=0.80 hoặc 0.95) : bẫy nhấp nháy từng bước.
#   2. persist_trap (n_persist, waviness=0)     : bẫy trơn cố định theo từng học sinh.
#   3. multi_trap (n_spur1 + n_spur2)           : 2 cột bẫy bước song song.
#   4. Natural OOD 3A (cross_school)            : train/test tách 100% theo trường học.
#   5. Natural OOD 3B (behavioral_shift)        : train trường ít dùng gợi ý, test nhiều gợi ý.
#   6. Natural OOD 3C (real school_tier)        : đưa cột hạng trường thật vào train, xáo khi test.

import copy
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def _clone_record(rec: Dict[str, object]) -> Dict[str, object]:
    """Sao chép record học sinh mà không làm thay đổi dữ liệu gốc."""
    return {
        "user_id": rec["user_id"],
        "length": rec["length"],
        "blocks": copy.deepcopy(rec["blocks"]),
        "prev_skill": rec["prev_skill"],
        "target_skill": rec["target_skill"],
        "target_correct": rec["target_correct"],
    }


# ---------------------------------------------------------------------------
# 1. BẪY BƯỚC TỪNG CÂU (n_rand + n_spur, rho = 0.80 / 0.95)
# ---------------------------------------------------------------------------

def inject_step_trap(
    records: List[Dict[str, object]],
    rho: float,
    is_train: bool,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Thêm 2 cột nhị phân:
    - 'n_rand': nhiễu ngẫu nhiên 50/50 (đối chứng nhiễu thuần).
    - 'n_spur': lúc train khớp nhãn đúng/sai với xác suất `rho`; lúc test OOD ngẫu nhiên 50/50.
    """
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    for rec in records:
        new_rec = _clone_record(rec)
        seq_len = int(rec["length"])
        new_rec["blocks"]["n_rand"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
        if is_train:
            targets = rec["target_correct"].astype(np.int64)
            keep_label = rng.random(size=seq_len) < rho
            new_rec["blocks"]["n_spur"] = np.where(keep_label, targets, 1 - targets).astype(np.int64)
        else:
            new_rec["blocks"]["n_spur"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
        out.append(new_rec)
    return out


def make_step_trap_splits(
    train_recs: List[Dict[str, object]],
    val_recs: List[Dict[str, object]],
    test_recs: List[Dict[str, object]],
    rho: float,
    seed: int = 42,
):
    """Tạo (train, val_id, val_shifted, test_id, test_shifted) cho kịch bản bẫy bước."""
    tr = inject_step_trap(train_recs, rho=rho, is_train=True, seed=seed)
    val_id = inject_step_trap(val_recs, rho=rho, is_train=True, seed=seed + 100)
    val_sh = inject_step_trap(val_recs, rho=rho, is_train=False, seed=seed + 1100)
    te_id = inject_step_trap(test_recs, rho=rho, is_train=True, seed=seed + 200)
    te_sh = inject_step_trap(test_recs, rho=rho, is_train=False, seed=seed + 1200)
    return tr, val_id, val_sh, te_id, te_sh


# ---------------------------------------------------------------------------
# 2. BẪY TRƠN CỐ ĐỊNH THEO HỌC SINH (n_rand + n_persist, waviness = 0)
# ---------------------------------------------------------------------------

def fit_persist_edges(train_records: List[Dict[str, object]], n_bins: int = 4) -> np.ndarray:
    """Tính ranh giới tứ phân vị độ chính xác học sinh (chỉ fit trên train fold)."""
    accs = np.asarray([float(np.mean(r["target_correct"])) for r in train_records], dtype=np.float64)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.quantile(accs, qs)


def inject_persist_trap(
    records: List[Dict[str, object]],
    bin_edges: np.ndarray,
    rho: float = 0.90,
    n_bins: int = 4,
    is_train: bool = True,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Thêm 'n_rand' (dim 2) và 'n_persist' (dim n_bins, hằng số suốt chuỗi của mỗi học sinh).

    Vì giá trị không đổi theo thời gian (waviness = 0), hàm phạt mượt của DKT+ không phát hiện được.
    """
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    for rec in records:
        new_rec = _clone_record(rec)
        seq_len = int(rec["length"])
        new_rec["blocks"]["n_rand"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
        if is_train:
            stu_acc = float(np.mean(rec["target_correct"]))
            true_bin = min(max(int(np.searchsorted(bin_edges, stu_acc, side="right")), 0), n_bins - 1)
            if rng.random() < rho:
                bin_val = true_bin
            else:
                others = [b for b in range(n_bins) if b != true_bin]
                bin_val = int(rng.choice(others))
        else:
            bin_val = int(rng.integers(0, n_bins))
        new_rec["blocks"]["n_persist"] = np.full(seq_len, bin_val, dtype=np.int64)
        out.append(new_rec)
    return out


def make_persist_trap_splits(
    train_recs: List[Dict[str, object]],
    val_recs: List[Dict[str, object]],
    test_recs: List[Dict[str, object]],
    rho: float = 0.90,
    n_bins: int = 4,
    seed: int = 42,
):
    """Tạo các tập dữ liệu cho kịch bản bẫy trơn cố định theo học sinh."""
    edges = fit_persist_edges(train_recs, n_bins=n_bins)
    tr = inject_persist_trap(train_recs, edges, rho=rho, n_bins=n_bins, is_train=True, seed=seed)
    val_id = inject_persist_trap(val_recs, edges, rho=rho, n_bins=n_bins, is_train=True, seed=seed + 100)
    val_sh = inject_persist_trap(val_recs, edges, rho=rho, n_bins=n_bins, is_train=False, seed=seed + 1100)
    te_id = inject_persist_trap(test_recs, edges, rho=rho, n_bins=n_bins, is_train=True, seed=seed + 200)
    te_sh = inject_persist_trap(test_recs, edges, rho=rho, n_bins=n_bins, is_train=False, seed=seed + 1200)
    return tr, val_id, val_sh, te_id, te_sh


# ---------------------------------------------------------------------------
# 3. ĐA BẪY ĐỒNG THỜI (n_rand + n_spur1 + n_spur2)
# ---------------------------------------------------------------------------

def inject_multi_trap(
    records: List[Dict[str, object]],
    rho1: float = 0.80,
    rho2: float = 0.75,
    is_train: bool = True,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Chèn đồng thời 2 cột bẫy bước độc lập (n_spur1, n_spur2) + nhiễu thuần (n_rand)."""
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    for rec in records:
        new_rec = _clone_record(rec)
        seq_len = int(rec["length"])
        new_rec["blocks"]["n_rand"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
        if is_train:
            targets = rec["target_correct"].astype(np.int64)
            new_rec["blocks"]["n_spur1"] = np.where(rng.random(seq_len) < rho1, targets, 1 - targets).astype(np.int64)
            new_rec["blocks"]["n_spur2"] = np.where(rng.random(seq_len) < rho2, targets, 1 - targets).astype(np.int64)
        else:
            new_rec["blocks"]["n_spur1"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
            new_rec["blocks"]["n_spur2"] = rng.integers(0, 2, size=seq_len, dtype=np.int64)
        out.append(new_rec)
    return out


def make_multi_trap_splits(
    train_recs: List[Dict[str, object]],
    val_recs: List[Dict[str, object]],
    test_recs: List[Dict[str, object]],
    rho1: float = 0.80,
    rho2: float = 0.75,
    seed: int = 42,
):
    tr = inject_multi_trap(train_recs, rho1=rho1, rho2=rho2, is_train=True, seed=seed)
    val_id = inject_multi_trap(val_recs, rho1=rho1, rho2=rho2, is_train=True, seed=seed + 100)
    val_sh = inject_multi_trap(val_recs, rho1=rho1, rho2=rho2, is_train=False, seed=seed + 1100)
    te_id = inject_multi_trap(test_recs, rho1=rho1, rho2=rho2, is_train=True, seed=seed + 200)
    te_sh = inject_multi_trap(test_recs, rho1=rho1, rho2=rho2, is_train=False, seed=seed + 1200)
    return tr, val_id, val_sh, te_id, te_sh


# ---------------------------------------------------------------------------
# 4. DỊCH CHUYỂN TỰ NHIÊN (NATURAL OOD) TRÊN ASSISTMENTS 2009 THẬT
# ---------------------------------------------------------------------------

def get_cross_school_folds(
    eligible_users: np.ndarray,
    user_school: Dict[int, int],
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """OOD 3A: Chia GroupKFold đảm bảo 0% trường học trùng nhau giữa Train và Test."""
    groups = np.array([user_school[int(u)] for u in eligible_users])
    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for tr_idx, te_idx in gkf.split(eligible_users, groups=groups):
        tr_schools = set(groups[tr_idx].tolist())
        te_schools = set(groups[te_idx].tolist())
        assert tr_schools.isdisjoint(te_schools), "Phát hiện rò rỉ trường học trong GroupKFold!"
        folds.append((eligible_users[tr_idx], eligible_users[te_idx]))
    return folds


def get_behavioral_shift_split(
    df: pd.DataFrame,
    eligible_users: np.ndarray,
    user_school: Dict[int, int],
    low_hint_thresh: float = 0.08,
    high_hint_thresh: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray]:
    """OOD 3B: Train trên nhóm trường ít bấm gợi ý (first_action==1), Test trên nhóm hay bấm gợi ý."""
    sub_df = df[df["user_id"].isin(set(eligible_users.tolist()))]
    sc_fa1 = sub_df.groupby("school_id")["first_action"].apply(lambda s: float((s == 1).mean()))
    low_schools = set(sc_fa1[sc_fa1 < low_hint_thresh].index.tolist())
    high_schools = set(sc_fa1[sc_fa1 >= high_hint_thresh].index.tolist())
    train_u = np.array([u for u in eligible_users if user_school[int(u)] in low_schools])
    test_u = np.array([u for u in eligible_users if user_school[int(u)] in high_schools])
    return train_u, test_u


def _inject_real_school_tier(
    records: List[Dict[str, object]],
    user_school: Dict[int, int],
    school_tier_map: Dict[int, int],
    n_tiers: int = 4,
    mode: str = "id",
    seed: int = 42,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    for rec in records:
        new_rec = _clone_record(rec)
        seq_len = int(rec["length"])
        sid = user_school.get(int(rec["user_id"]), -1)
        if mode == "id":
            tier = int(school_tier_map.get(sid, n_tiers))
        elif mode == "shuffled":
            tier = int(rng.integers(0, n_tiers))
        elif mode == "unknown":
            tier = int(n_tiers)
        else:
            raise ValueError(f"mode không hợp lệ: {mode}")
        new_rec["blocks"]["school_tier"] = np.full(seq_len, tier, dtype=np.int64)
        out.append(new_rec)
    return out


def make_real_school_tier_splits(
    train_recs: List[Dict[str, object]],
    val_recs: List[Dict[str, object]],
    test_recs: List[Dict[str, object]],
    user_school: Dict[int, int],
    seed: int = 42,
):
    """OOD 3C: Phân 4 hạng trường (tứ phân vị tỷ lệ làm đúng) từ tập train làm cột 'school_tier' (dim 5).

    Slot 0..3 = 4 hạng trường đã biết; slot 4 = trường mới chưa xếp hạng ('unknown').
    """
    tr_school_accs: Dict[int, List[float]] = {}
    for rec in train_recs:
        sid = user_school[int(rec["user_id"])]
        tr_school_accs.setdefault(sid, []).append(float(np.mean(rec["target_correct"])))
    sc_mean = {sid: float(np.mean(v)) for sid, v in tr_school_accs.items()}
    edges = np.quantile(list(sc_mean.values()), [0.25, 0.50, 0.75])
    school_tier_map = {
        sid: min(3, max(0, int(np.searchsorted(edges, acc, side="right"))))
        for sid, acc in sc_mean.items()
    }

    tr = _inject_real_school_tier(train_recs, user_school, school_tier_map, n_tiers=4, mode="id", seed=seed)
    val_id = _inject_real_school_tier(val_recs, user_school, school_tier_map, n_tiers=4, mode="id", seed=seed + 10)
    val_sh = _inject_real_school_tier(val_recs, user_school, school_tier_map, n_tiers=4, mode="shuffled", seed=seed + 20)
    te_sh = _inject_real_school_tier(test_recs, user_school, school_tier_map, n_tiers=4, mode="shuffled", seed=seed + 30)
    te_unk = _inject_real_school_tier(test_recs, user_school, school_tier_map, n_tiers=4, mode="unknown", seed=seed + 40)
    return tr, val_id, val_sh, te_sh, te_unk
