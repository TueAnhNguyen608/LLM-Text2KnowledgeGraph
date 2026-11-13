import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import MultiHeadAttention

class SwiGLU(nn.Module):
    """CẢI TIẾN: SwiGLU Activation (Dùng trong Llama, Qwen)"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # SwiGLU sử dụng 3 lớp Linear thay vì 2
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # Công thức: (Swish(x * W1) * (x * W2)) * W3
        swish_out = F.silu(self.w1(x))  # Swish tương đương SiLU trong PyTorch
        return self.w3(self.dropout(swish_out * self.w2(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        
        # CẢI TIẾN 1: Pre-LN
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # CẢI TIẾN 3: SwiGLU thay vì FFN thường
        self.ffn = SwiGLU(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, x, src_mask):
        # 1. Self-Attention với Pre-LN và Residual Connection
        x_norm = self.norm1(x)
        attn_out = self.self_attn(x_norm, x_norm, x_norm, mask=src_mask)
        x = x + self.dropout1(attn_out)

        # 2. Feed-Forward với Pre-LN và Residual Connection
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout2(ffn_out)
        
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        
        # CẢI TIẾN 1: Pre-LN
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # CẢI TIẾN 3: SwiGLU
        self.ffn = SwiGLU(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x, memory, tgt_mask, memory_mask):
        # 1. Masked Self-Attention
        x_norm = self.norm1(x)
        attn1_out = self.self_attn(x_norm, x_norm, x_norm, mask=tgt_mask)
        x = x + self.dropout1(attn1_out)

        # 2. Cross-Attention
        x_norm = self.norm2(x)
        attn2_out = self.cross_attn(x_norm, memory, memory, mask=memory_mask)
        x = x + self.dropout2(attn2_out)

        # 3. Feed-Forward
        x_norm = self.norm3(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout3(ffn_out)
        
        return x