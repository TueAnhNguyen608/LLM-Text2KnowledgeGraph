import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    """Tính toán Scaled Dot-Product Attention"""
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, mask=None):
        # q, k, v có kích thước: (batch_size, n_heads, seq_len, d_k)
        d_k = q.size(-1)
        
        # 1. Tính tích vô hướng Q * K^T và chia cho căn bậc 2 của d_k
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        
        # 2. Áp dụng mask (nếu có)
        if mask is not None:
            # Mask có giá trị 0 ở những vị trí bị che (padding hoặc tương lai)
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        # 3. Tính trọng số attention bằng hàm softmax
        attn_weights = torch.softmax(scores, dim=-1)
        
        # 4. Nhân với Value
        output = torch.matmul(attn_weights, v)
        
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Cơ chế Multi-Head Attention"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model phải chia hết cho n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Các lớp chiếu tuyến tính cho Q, K, V và Output
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention()

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        # 1. Chiếu tuyến tính và chia thành nhiều head
        # Kích thước ban đầu: (batch_size, seq_len, d_model)
        # Kích thước sau khi view và transpose: (batch_size, n_heads, seq_len, d_k)
        q = self.w_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. Tính Scaled Dot-Product Attention cho tất cả các head cùng lúc
        out, _ = self.attention(q, k, v, mask=mask)
        
        # 3. Nối các head lại với nhau (Concatenation)
        # Kích thước sau khi transpose và view: (batch_size, seq_len, d_model)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 4. Chiếu tuyến tính lần cuối
        out = self.w_o(out)
        
        return out