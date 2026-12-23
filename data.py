# Tiền xử lý dữ liệu (ASSISTments 2009 & OLI Statics F2011), tạo đặc trưng chéo và DataLoader.
# Đảm bảo 0% rò rỉ dữ liệu: chuẩn hóa thời gian (z-score) chỉ fit trên tập train của từng fold.

from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from config import Config


# ---------------------------------------------------------------------------
# 1. ĐỌC VÀ LÀM SẠCH 2 BỘ DỮ LIỆU GỐC
# ---------------------------------------------------------------------------

def load_assist09(
    csv_path: Path,
    time_threshold: int = 400,
    include_school: bool = False,
):
    """Đọc và làm sạch ASSISTments 2009 (chrono-dedup, sửa lỗi tràn skill_id >= 124).

    Kết quả chuẩn với >= 3 dòng/học sinh: 3,835 học sinh, skill_num = 124 (chỉ số 1..123).
    """
    df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    df = df.rename(
        columns={
            "ms_first_response": "time",
            "hint_count": "_hint_count",
            "hint_total": "hint_count",
        }
    )
    # Các dòng thiếu skill_id không hợp lệ cho bài toán theo dõi kỹ năng
    df = df[df["skill_id"].notna()].copy()

    keep_cols = [
        "order_id",
        "skill_id",
        "user_id",
        "original",
        "correct",
        "attempt_count",
        "time",
        "hint_count",
        "problem_id",
        "first_action",
        "template_id",
        "opportunity",
    ]
    if include_school:
        keep_cols.append("school_id")

    df = df[keep_cols].fillna(0)
    df = df[df["original"] == 1]
    df = df[df["correct"].isin([0, 1])].copy()

    # Đổi ms -> giây nguyên, lọc thời gian hợp lệ (0, time_threshold]
    df["time"] = (pd.to_numeric(df["time"], errors="coerce").fillna(0) // 1000).astype(np.int64)
    df = df[(df["time"] > 0) & (df["time"] <= time_threshold)].copy()

    int_cols = ["order_id", "skill_id", "user_id", "correct", "attempt_count", "first_action"]
    if include_school:
        int_cols.append("school_id")
    for col in int_cols:
        df[col] = df[col].astype(np.int64)

    # Sửa lỗi bản gốc 2017: remap skill_id rời rạc (1..378) về liên tục (1..123)
    unique_skills = sorted(df["skill_id"].unique().tolist())
    skill_map = {raw_id: idx + 1 for idx, raw_id in enumerate(unique_skills)}
    df["skill_id"] = df["skill_id"].map(skill_map).astype(np.int64)

    # Sắp xếp theo thời gian (user_id, order_id) và khử dòng trùng
    df = df.sort_values(["user_id", "order_id"], kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset=["user_id", "order_id"], keep="first").reset_index(drop=True)

    skill_num = int(df["skill_id"].max()) + 1
    if include_school:
        # Gán mỗi học sinh về trường học xuất hiện nhiều nhất (mode)
        user_school = (
            df.groupby("user_id")["school_id"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .to_dict()
        )
        return df, skill_num, user_school
    return df, skill_num


def load_oli2011(csv_path: Path, time_cap: int = 150) -> Tuple[pd.DataFrame, int]:
    """Đọc và làm sạch OLI Statics F2011 (bỏ dòng thiếu KC: validkc).

    Kết quả chuẩn với >= 3 dòng/học sinh: 331 học sinh, 80 kỹ năng thực (chỉ số 1..80 -> skill_num = 81).
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.rename(
        columns={
            "Duration (sec)": "time",
            "Outcome": "correct",
            "KC (F2011)": "skill_id",
            "Anon Student Id": "user_id",
            "Student Response Type": "first_action",
            "Attempt At Step": "attempt_count",
        }
    )
    keep_cols = ["user_id", "skill_id", "correct", "time", "first_action", "attempt_count"]
    df = df[keep_cols].fillna(-1).copy()

    df = df[df["correct"].isin(["CORRECT", "INCORRECT"])]
    df = df[(df["time"] != ".") & (df["time"] != -1)]
    # Sửa lỗi bản gốc 2017: loại bỏ cả -1 (int) lẫn "-1" (str)
    df = df[(df["skill_id"] != -1) & (df["skill_id"] != "-1")].copy()

    df["correct"] = df["correct"].map({"CORRECT": 1, "INCORRECT": 0}).astype(np.int64)
    times = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype(np.int64)
    df["time"] = np.minimum(times, time_cap)

    skill_vals = sorted(df["skill_id"].astype(str).unique().tolist())
    df["skill_id"] = df["skill_id"].astype(str).map({v: i + 1 for i, v in enumerate(skill_vals)}).astype(np.int64)

    user_vals = sorted(df["user_id"].astype(str).unique().tolist())
    df["user_id"] = df["user_id"].astype(str).map({v: i + 1 for i, v in enumerate(user_vals)}).astype(np.int64)

    action_vals = sorted(df["first_action"].astype(str).unique().tolist())
    df["first_action"] = df["first_action"].astype(str).map({v: i for i, v in enumerate(action_vals)}).astype(np.int64)

    # Rời rạc số lần thử theo chuẩn OLI: ==1 -> 0, (1,5] -> 1, >5 -> 2, khác -> 3
    attempts = pd.to_numeric(df["attempt_count"], errors="coerce").fillna(-1).to_numpy()
    df["attempt_level"] = np.where(
        attempts == 1, 0, np.where((attempts > 1) & (attempts <= 5), 1, np.where(attempts > 5, 2, 3))
    ).astype(np.int64)

    df = df.sort_values("user_id", kind="mergesort").reset_index(drop=True)
    skill_num = int(df["skill_id"].max()) + 1
    return df, skill_num


# ---------------------------------------------------------------------------
# 2. CHUẨN HÓA THỜI GIAN TRONG TỪNG TRAIN FOLD & TẠO ĐẶC TRƯNG CHÉO
# ---------------------------------------------------------------------------

class TimePreprocessor:
    """Chuẩn hóa z-score thời gian theo từng skill_id (chỉ fit trên train fold) và rời rạc thành 4 mức."""

    def __init__(self, boundaries: Tuple[float, float, float] = (-0.8, -0.6, 0.0)):
        self.boundaries = boundaries
        self.mean_map: Dict[int, float] = {}
        self.std_map: Dict[int, float] = {}
        self.global_mean: float = 0.0
        self.global_std: float = 1.0
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "TimePreprocessor":
        stats = train_df.groupby("skill_id")["time"].agg(["mean", lambda s: s.std(ddof=0)])
        stats.columns = ["mean", "std"]
        self.mean_map = stats["mean"].to_dict()
        self.std_map = stats["std"].fillna(0.0).to_dict()
        self.global_mean = float(train_df["time"].mean())
        g_std = float(train_df["time"].std(ddof=0))
        self.global_std = g_std if g_std > 0 else 1.0
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame, discretize_attempt: bool = True) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Cần gọi fit(train_df) trước khi transform.")
        out = df.copy()
        means = out["skill_id"].map(self.mean_map).fillna(self.global_mean).to_numpy(dtype=np.float64)
        stds = out["skill_id"].map(self.std_map).fillna(self.global_std).to_numpy(dtype=np.float64)
        times = out["time"].to_numpy(dtype=np.float64)
        z = np.zeros_like(times, dtype=np.float64)
        valid = stds > 0.0
        z[valid] = (times[valid] - means[valid]) / stds[valid]

        # <=b0 -> 0, (b0,b1] -> 1, (b1,b2] -> 2, >b2 -> 3
        out["time_level"] = np.searchsorted(self.boundaries, z, side="left").astype(np.int64)
        if discretize_attempt:
            att = out["attempt_count"].to_numpy()
            out["attempt_level"] = np.where(att == 0, 0, np.where(att == 1, 1, 2)).astype(np.int64)
        return out

    def fit_transform(self, train_df: pd.DataFrame, discretize_attempt: bool = True) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df, discretize_attempt=discretize_attempt)


def add_cross_features(
    df: pd.DataFrame,
    skill_num: int,
    time_num: int = 4,
    extra_blocks: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Tạo 2 khối chéo của E-DKT: skill_correct và time_correct, trả về (df, block_dims)."""
    out = df.copy()
    action_num = max(1, int(out["first_action"].max()) + 1)
    attempt_num = max(1, int(out["attempt_level"].max()) + 1)

    skill = out["skill_id"].to_numpy(dtype=np.int64)
    correct = out["correct"].to_numpy(dtype=np.int64)
    time_lvl = out["time_level"].to_numpy(dtype=np.int64)

    out["skill_correct"] = skill + correct * skill_num
    out["time_correct"] = time_lvl + correct * time_num

    block_dims: Dict[str, int] = {
        "skill_id": skill_num,
        "correct": 2,
        "time_level": time_num,
        "first_action": action_num,
        "attempt_level": attempt_num,
        "skill_correct": skill_num * 2,
        "time_correct": time_num * 2,
    }
    if extra_blocks:
        block_dims.update(extra_blocks)
    return out, block_dims


def build_student_records(
    df: pd.DataFrame,
    feature_blocks: Sequence[str],
    min_user_records: int = 3,
    max_seq_len: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Dịch chuỗi từng học sinh 1 bước để tạo cặp (đầu vào bước t, nhãn bước t+1)."""
    records: List[Dict[str, object]] = []
    for user_id, group in df.groupby("user_id", sort=False):
        n = len(group)
        if n < min_user_records:
            continue
        limit = min(n - 1, max_seq_len) if max_seq_len is not None else (n - 1)
        blocks = {
            name: group[name].to_numpy(dtype=np.int64)[:-1][:limit]
            for name in feature_blocks
        }
        records.append(
            {
                "user_id": int(user_id),
                "length": limit,
                "blocks": blocks,
                "prev_skill": group["skill_id"].to_numpy(dtype=np.int64)[:-1][:limit],
                "target_skill": group["skill_id"].to_numpy(dtype=np.int64)[1 : 1 + limit],
                "target_correct": group["correct"].to_numpy(dtype=np.float32)[1 : 1 + limit],
            }
        )
    return records


def prepare_fold_data(
    raw_df: pd.DataFrame,
    train_users: np.ndarray,
    val_users: Optional[np.ndarray],
    test_users: np.ndarray,
    cfg: Config,
    skill_num: int,
):
    """Chuẩn bị (train_recs, val_recs, test_recs, block_dims) cho 1 fold mà không rò rỉ dữ liệu."""
    train_df = raw_df[raw_df["user_id"].isin(train_users)].copy()
    test_df = raw_df[raw_df["user_id"].isin(test_users)].copy()
    val_df = (
        raw_df[raw_df["user_id"].isin(val_users)].copy()
        if val_users is not None and len(val_users) > 0
        else None
    )

    # Fit TimePreprocessor strictly trên train_df
    tp = TimePreprocessor(boundaries=cfg.time_boundaries)
    discretize_att = cfg.dataset == "assist09"
    train_df = tp.fit_transform(train_df, discretize_attempt=discretize_att)
    test_df = tp.transform(test_df, discretize_attempt=discretize_att)
    if val_df is not None:
        val_df = tp.transform(val_df, discretize_attempt=discretize_att)

    train_df, block_dims = add_cross_features(train_df, skill_num=skill_num, extra_blocks=cfg.extra_blocks)
    test_df, _ = add_cross_features(test_df, skill_num=skill_num, extra_blocks=cfg.extra_blocks)
    if val_df is not None:
        val_df, _ = add_cross_features(val_df, skill_num=skill_num, extra_blocks=cfg.extra_blocks)

    # Chỉ đưa các khối cơ sở có sẵn trong DataFrame (các cột bẫy sẽ gắn riêng ở traps.py)
    base_blocks = [b for b in cfg.feature_blocks if b in train_df.columns]
    train_recs = build_student_records(train_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
    test_recs = build_student_records(test_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
    val_recs = (
        build_student_records(val_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
        if val_df is not None
        else None
    )
    return train_recs, val_recs, test_recs, block_dims


# ---------------------------------------------------------------------------
# 3. DATASET, BUCKET SAMPLER VÀ MÃ HÓA ONE-HOT TRÊN GPU
# ---------------------------------------------------------------------------

class KTDataset(Dataset):
    def __init__(self, records: List[Dict[str, object]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.records[idx]


class BucketBatchSampler(Sampler[List[int]]):
    """Gom các học sinh có độ dài chuỗi gần giống nhau vào cùng batch để giảm padding."""

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        n = len(self.lengths)
        if self.shuffle:
            noisy = self.lengths * self.rng.uniform(0.95, 1.05, size=n)
            order = np.argsort(noisy, kind="mergesort")
        else:
            order = np.argsort(self.lengths, kind="mergesort")

        batches = [order[i : i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]
        if self.shuffle:
            perm = self.rng.permutation(len(batches))
            batches = [batches[i] for i in perm]
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_ids(batch: List[Dict[str, object]], feature_blocks: Sequence[str]) -> Dict[str, object]:
    """Pad các chuỗi trong batch về max_len, giữ nguyên mã số nguyên để chuyển one-hot trên GPU."""
    bsz = len(batch)
    lengths = torch.tensor([r["length"] for r in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    target_skill = torch.zeros((bsz, max_len), dtype=torch.long)
    prev_skill = torch.zeros((bsz, max_len), dtype=torch.long)
    target_correct = torch.zeros((bsz, max_len), dtype=torch.float32)
    int_blocks = {name: torch.zeros((bsz, max_len), dtype=torch.long) for name in feature_blocks}

    for i, rec in enumerate(batch):
        seq_len = int(rec["length"])
        mask[i, :seq_len] = True
        target_skill[i, :seq_len] = torch.from_numpy(rec["target_skill"])
        prev_skill[i, :seq_len] = torch.from_numpy(rec["prev_skill"])
        target_correct[i, :seq_len] = torch.from_numpy(rec["target_correct"])
        for name in feature_blocks:
            int_blocks[name][i, :seq_len] = torch.from_numpy(rec["blocks"][name])

    return {
        "int_blocks": int_blocks,
        "lengths": lengths,
        "target_skill": target_skill,
        "prev_skill": prev_skill,
        "target_correct": target_correct,
        "mask": mask,
    }


def make_loader(
    records: List[Dict[str, object]],
    feature_blocks: Sequence[str],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> DataLoader:
    sampler = BucketBatchSampler(
        lengths=[int(r["length"]) for r in records],
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        KTDataset(records),
        batch_sampler=sampler,
        collate_fn=partial(collate_ids, feature_blocks=feature_blocks),
    )


def move_batch_to_device(
    batch: Dict[str, object],
    device: torch.device,
    block_dims: Dict[str, int],
) -> Dict[str, object]:
    """Đẩy batch lên GPU/CPU và mã hóa one-hot float32 (nhân mask để vị trí padding = 0)."""
    mask = batch["mask"].to(device)
    if "int_blocks" in batch:
        mask_f = mask.unsqueeze(-1).to(torch.float32)
        blocks = {
            k: F.one_hot(v.to(device), num_classes=block_dims[k]).to(torch.float32) * mask_f
            for k, v in batch["int_blocks"].items()
        }
    else:
        blocks = {k: v.to(device) for k, v in batch["blocks"].items()}
    return {
        "blocks": blocks,
        "lengths": batch["lengths"].to(device),
        "target_skill": batch["target_skill"].to(device),
        "prev_skill": batch["prev_skill"].to(device),
        "target_correct": batch["target_correct"].to(device),
        "mask": mask,
    }
