# Hướng dẫn chạy `2_AG_EDKT_Plus_PyTorch` (E-DKT + DKT+ + M7)

Mã nguồn tối giản, tự chứa 100% (chỉ cần thư viện chuẩn trong `requirements.txt` và file CSV dữ liệu).

## 1. Cấu trúc file

| File | Chức năng |
|---|---|
| `config.py` | Siêu tham số chuẩn (E-DKT, DKT+, M7, Oracle M3) và tự tìm đường dẫn CSV |
| `data.py` | Đọc & làm sạch ASSISTments 2009 / OLI Statics F2011 (0% rò rỉ dữ liệu), tạo đặc trưng chéo & DataLoader |
| `traps.py` | Toàn bộ 6 phương pháp tạo bẫy / dịch chuyển OOD (`step_trap`, `persist_trap`, `multi_trap`, `ood_school`, `ood_behavior`, `ood_school_tier`) |
| `model.py` | Kiến trúc `EDKTModel` (1 lớp LSTM, `hidden=200`, 5 khối đặc trưng giàu, không AE) |
| `losses.py` | Hàm phạt `DKTPlusLoss` (`0.1, 0.003, 3.0`, có `consistent_prev_skill`) và mốc trần `OracleM3Loss` |
| `xai_m7.py` | Thành phần XAI nội sinh **M7** (đo độ nhạy từng biến + hoán đổi đồng bộ liên khối cho 50% batch) |
| `evaluate.py` | Đánh giá `AUC / RMSE / R²`, lỗi ngược đơn điệu `mono_viol`, `waviness` và kiểm toán độc lập `Exact Block-SHAP` |
| `train.py` | Vòng lặp huấn luyện thống nhất cho `edkt`, `dkt_plus`, `m7`, `m7_random_dktp`, `ag_edkt_plus`, `oracle_m3` |
| `run_experiment.py` | CLI chạy `--self-test` và tất cả các kịch bản thực nghiệm |

## 2. Cài đặt môi trường (Windows PowerShell)

```powershell
cd 2_AG_EDKT_Plus_PyTorch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Nếu có GPU NVIDIA, hãy cài bản PyTorch hỗ trợ CUDA từ https://pytorch.org/get-started/locally/.

## 3. Đặt file dữ liệu (CSV)

Code tự động tìm file CSV trong thư mục `Dataset/` đặt cùng cấp hoặc bên ngoài thư mục dự án:

```text
Dataset/
├── 2009_skill_builder_data_corrected(ASSIST_2009).csv
└── OLI_2011F/
    └── AllData_transaction_2011F.csv
```

*(Hoặc truyền trực tiếp qua tham số `--csv <đường_dẫn_csv>` khi chạy.)*

## 4. Các lệnh chạy mẫu (PowerShell)

### Bước 1 — Kiểm tra nhanh toàn bộ pipeline (`--self-test`)
```powershell
python run_experiment.py --self-test
```

### Bước 2 — Chạy thử nhanh 1 fold trên bẫy bước `rho=0.80`
```powershell
python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.80 --folds 1 --models edkt dkt_plus ag_edkt_plus oracle_m3
```

### Bước 3 — Chạy đầy đủ các kịch bản chính

```powershell
# ASSISTments 2009 — Dữ liệu sạch (5 folds, 3 seeds)
python run_experiment.py --dataset assist09 --scenario clean --folds 5 --seeds 42 43 44 --models edkt dkt_plus m7 ag_edkt_plus

# ASSISTments 2009 — Bẫy bước rho=0.80
python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.80 --folds 5 --seeds 42 43 44 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3

# ASSISTments 2009 — Bẫy mạnh rho=0.95
python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.95 --folds 5 --seeds 42 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3

# ASSISTments 2009 — Bẫy trơn cố định theo học sinh (waviness = 0)
python run_experiment.py --dataset assist09 --scenario persist_trap --folds 5 --seeds 42 43 44 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3

# ASSISTments 2009 — Đa bẫy (2 cột bẫy bước song song)
python run_experiment.py --dataset assist09 --scenario multi_trap --folds 5 --seeds 42 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3

# ASSISTments 2009 — Dịch chuyển tự nhiên (Natural OOD)
python run_experiment.py --dataset assist09 --scenario ood_school --folds 5 --seeds 42
python run_experiment.py --dataset assist09 --scenario ood_behavior --folds 1 --seeds 42 43 44
python run_experiment.py --dataset assist09 --scenario ood_school_tier --folds 1 --seeds 42 43 44 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3

# OLI Statics F2011 — Kiểm tra chuyển giao zero-shot (5 folds)
python run_experiment.py --dataset oli2011 --scenario step_trap --rho 0.95 --folds 5 --seeds 42 --models edkt dkt_plus ag_edkt_plus oracle_m3
```

## 5. Lưu ý về kết quả JSON
- Sau mỗi lần chạy, bảng tổng hợp (`Test AUC`, `bSHAP(trap)`, `mono_viol`, `Thời gian`) được in trực tiếp ra terminal và lưu file JSON vào thư mục `results/` (thêm `--no-save` nếu chỉ muốn xem trên terminal).
- Số lượng mô hình có thể chọn linh hoạt qua `--models`: `edkt`, `dkt_plus`, `m7`, `m7_random_dktp`, `ag_edkt_plus`, `oracle_m3`.
