# Cấu hình trung tâm cho AG-EDKT+ (E-DKT + DKT+ + M7).
# Tất cả siêu tham số mặc định khớp với cấu hình chốt trong báo cáo thực nghiệm.

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent

# Tên file CSV mặc định cho 2 bộ dữ liệu
DATASET_RELPATHS: Dict[str, Path] = {
    "assist09": Path("Dataset") / "2009_skill_builder_data_corrected(ASSIST_2009).csv",
    "oli2011": Path("Dataset") / "OLI_2011F" / "AllData_transaction_2011F.csv",
}

# 5 khối đặc trưng giàu của E-DKT (bỏ Autoencoder đóng băng vì không cải thiện AUC sau khi làm sạch)
DEFAULT_FEATURE_BLOCKS: Tuple[str, ...] = (
    "skill_correct",
    "time_correct",
    "time_level",
    "first_action",
    "attempt_level",
)


def resolve_csv_path(dataset: str, custom_csv: Optional[str] = None) -> Path:
    """Tự động tìm đường dẫn CSV theo thứ tự: custom_csv -> ./Dataset -> ../Dataset -> ../../Dataset."""
    if dataset not in DATASET_RELPATHS:
        raise ValueError(f"Không hỗ trợ dataset '{dataset}'. Chỉ hỗ trợ: {list(DATASET_RELPATHS)}")

    if custom_csv:
        p = Path(custom_csv).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy file CSV đã chỉ định: {p}")
        return p

    rel = DATASET_RELPATHS[dataset]
    candidates = [
        PROJECT_ROOT / rel,
        PROJECT_ROOT.parent / rel,
        PROJECT_ROOT.parent.parent / rel,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    tried = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Không tìm thấy file dữ liệu cho '{dataset}'. Đã thử:\n  - {tried}\n"
        f"Hãy đặt thư mục Dataset/ đúng vị trí hoặc truyền --csv <đường_dẫn_csv>."
    )


@dataclass
class Config:
    """Cấu hình đầy đủ cho dữ liệu, mô hình E-DKT, hàm phạt DKT+, XAI M7 và Oracle M3."""

    # Dữ liệu
    dataset: str = "assist09"
    feature_blocks: Tuple[str, ...] = DEFAULT_FEATURE_BLOCKS
    extra_blocks: Dict[str, int] = field(default_factory=dict)
    min_user_records: int = 3
    max_seq_len: Optional[int] = None
    time_threshold: int = 400
    time_boundaries: Tuple[float, float, float] = (-0.8, -0.6, 0.0)
    val_ratio: float = 0.15

    # Kiến trúc & tối ưu E-DKT
    hidden_size: int = 200
    dropout: float = 0.4
    init_scale: float = 0.05
    batch_size: int = 30
    eval_batch_size: int = 32
    epochs: int = 25
    lr: float = 1e-3
    max_grad_norm: float = 4.0

    # Siêu tham số DKT+ (bộ chuẩn bài báo Yeung & Yeung, ACM L@S 2018)
    lambda_r: float = 0.1
    lambda_w1: float = 0.003
    lambda_w2: float = 3.0

    # Siêu tham số XAI M7 (hoán đổi nhất quán dẫn đường bởi độ nhạy)
    p_perturb: float = 0.5
    tau: float = 0.0
    warmup_epochs: int = 3

    # Siêu tham số mốc trần Oracle M3 (chỉ dùng tham chiếu khi biết trước cột bẫy)
    lambda_m3: float = 50.0

    @classmethod
    def for_dataset(cls, dataset: str = "assist09", epochs: int = 25) -> "Config":
        """Tạo cấu hình mặc định tương ứng với ASSISTments 2009 hoặc OLI Statics F2011."""
        if dataset == "assist09":
            return cls(
                dataset="assist09",
                max_seq_len=None,
                time_threshold=400,
                time_boundaries=(-0.8, -0.6, 0.0),
                batch_size=30,
                eval_batch_size=32,
                epochs=epochs,
            )
        if dataset == "oli2011":
            return cls(
                dataset="oli2011",
                feature_blocks=("skill_correct", "time_correct", "time_level", "attempt_level"),
                max_seq_len=1500,
                time_threshold=150,
                time_boundaries=(-1.2, -0.7, 0.75),
                batch_size=10,
                eval_batch_size=16,
                epochs=epochs,
            )
        raise ValueError(f"Không hỗ trợ dataset '{dataset}'. Chỉ hỗ trợ: assist09, oli2011")

    def with_extra_blocks(self, extra_blocks: Dict[str, int]) -> "Config":
        """Trả về bản sao Config có gắn thêm các khối đặc trưng bẫy (vd: n_rand, n_spur)."""
        new_extra = dict(self.extra_blocks)
        new_extra.update(extra_blocks)
        new_blocks = tuple(self.feature_blocks) + tuple(
            k for k in extra_blocks.keys() if k not in self.feature_blocks
        )
        return Config(
            dataset=self.dataset,
            feature_blocks=new_blocks,
            extra_blocks=new_extra,
            min_user_records=self.min_user_records,
            max_seq_len=self.max_seq_len,
            time_threshold=self.time_threshold,
            time_boundaries=self.time_boundaries,
            val_ratio=self.val_ratio,
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            init_scale=self.init_scale,
            batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size,
            epochs=self.epochs,
            lr=self.lr,
            max_grad_norm=self.max_grad_norm,
            lambda_r=self.lambda_r,
            lambda_w1=self.lambda_w1,
            lambda_w2=self.lambda_w2,
            p_perturb=self.p_perturb,
            tau=self.tau,
            warmup_epochs=self.warmup_epochs,
            lambda_m3=self.lambda_m3,
        )
