import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import MultiHeadAttention


class DropPath(nn.Module):
    """
    CẢI TIẾN CAO CẤP: Stochastic Depth / DropPath.
    Ngẫu nhiên bỏ qua toàn bộ residual branch trong lúc train.
    Giúp regularize mạnh, đặc biệt hiệu quả với mạng sâu.
    """
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class PositionwiseFFN(nn.Module):
    """BASELINE: FFN thường với ReLU (Vaswani 2017)."""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class SwiGLU(nn.Module):
    """
    CẢI TIẾN: SwiGLU (Llama, PaLM).
    Công thức: W3(SiLU(W1·x) ⊙ W2·x)
    Mặc định d_ff có thể giảm để cân bằng số tham số với FFN thường.
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w3(self.dropout(F.silu(self.w1(x)) * self.w2(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1,
                 use_pre_ln=False, ffn_type="relu",
                 use_rel_pos=False, drop_path=0.0):
        super().__init__()
        self.use_pre_ln = use_pre_ln
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rel_pos=use_rel_pos)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, dropout)
        else:
            self.ffn = PositionwiseFFN(d_model, d_ff, dropout)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.drop_path1 = DropPath(drop_path)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x, src_mask):
        if self.use_pre_ln:
            # Pre-LN (cải tiến)
            x = x + self.drop_path1(self.dropout1(
                self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), mask=src_mask)))
            x = x + self.drop_path2(self.dropout2(self.ffn(self.norm2(x))))
        else:
            # Post-LN (baseline Vaswani)
            x = self.norm1(x + self.drop_path1(self.dropout1(
                self.self_attn(x, x, x, mask=src_mask))))
            x = self.norm2(x + self.drop_path2(self.dropout2(self.ffn(x))))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1,
                 use_pre_ln=False, ffn_type="relu",
                 use_rel_pos=False, drop_path=0.0):
        super().__init__()
        self.use_pre_ln = use_pre_ln
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rel_pos=use_rel_pos)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, use_rel_pos=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, dropout)
        else:
            self.ffn = PositionwiseFFN(d_model, d_ff, dropout)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.drop_path1 = DropPath(drop_path)
        self.drop_path2 = DropPath(drop_path)
        self.drop_path3 = DropPath(drop_path)

    def forward(self, x, memory, tgt_mask, memory_mask):
        if self.use_pre_ln:
            x = x + self.drop_path1(self.dropout1(
                self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), mask=tgt_mask)))
            x = x + self.drop_path2(self.dropout2(
                self.cross_attn(self.norm2(x), memory, memory, mask=memory_mask)))
            x = x + self.drop_path3(self.dropout3(self.ffn(self.norm3(x))))
        else:
            x = self.norm1(x + self.drop_path1(self.dropout1(
                self.self_attn(x, x, x, mask=tgt_mask))))
            x = self.norm2(x + self.drop_path2(self.dropout2(
                self.cross_attn(x, memory, memory, mask=memory_mask))))
            x = self.norm3(x + self.drop_path3(self.dropout3(self.ffn(x))))
        return x