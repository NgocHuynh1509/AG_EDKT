# Kiến trúc mạng nền E-DKT (bản sạch không dùng Autoencoder đóng băng).
# Giữ nguyên 100% lúc suy luận (399,324 tham số sạch; 402,524 khi gắn n_rand + n_spur -> 0% chi phí thêm).

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class EDKTModel(nn.Module):
    """Mô hình E-DKT 1 lớp LSTM nhận các khối đặc trưng one-hot dạng dict."""

    def __init__(
        self,
        skill_num: int,
        feature_blocks: Sequence[str],
        block_dims: Dict[str, int],
        hidden_size: int = 200,
        dropout: float = 0.4,
        init_scale: float = 0.05,
    ):
        super().__init__()
        self.skill_num = int(skill_num)
        self.feature_blocks = list(feature_blocks)
        self.block_dims = dict(block_dims)

        # Tổng số chiều sau khi nối các khối one-hot (vd: 248 + 8 + 4 + 3 + 3 = 266 trên ASSIST09 sạch)
        input_dim = sum(self.block_dims[k] for k in self.feature_blocks)
        self.input_dropout = nn.Dropout(p=dropout)
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=1, batch_first=True)
        self.output_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, self.skill_num)
        self._init_weights(init_scale)

    def _init_weights(self, init_scale: float) -> None:
        for name, param in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(param)
            else:
                nn.init.uniform_(param, -init_scale, init_scale)

    def forward(
        self,
        blocks: Dict[str, torch.Tensor],
        lengths: Optional[torch.Tensor] = None,
        use_packed: bool = True,
    ) -> torch.Tensor:
        """Trả về raw logits kích thước [B, T, skill_num]."""
        x = torch.cat([blocks[k] for k in self.feature_blocks], dim=-1)
        x = self.input_dropout(x)
        max_len = x.size(1)

        if use_packed and lengths is not None:
            packed = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=max_len)
        else:
            out, _ = self.lstm(x)

        out = self.output_dropout(out)
        return self.head(out)

    @staticmethod
    def extract_target_logits(
        logits: torch.Tensor,
        target_skill: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Rút đúng 1 logit tương ứng kỹ năng mục tiêu tại các bước hợp lệ (mask=True)."""
        gathered = torch.gather(logits, dim=-1, index=target_skill.unsqueeze(-1)).squeeze(-1)
        return gathered[mask]
