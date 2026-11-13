import torch
import torch.nn as nn
import math

class RelativePositionBias(nn.Module):
    """
    CẢI TIẾN CAO CẤP: Relative Position Bias kiểu T5.
    Thay vì cộng positional encoding tuyệt đối vào embedding,
    ta thêm bias vào attention scores dựa trên khoảng cách tương đối.
    Hiệu quả với chuỗi dài (bộ ba tri thức thường dài).
    """
    def __init__(self, n_heads, max_distance=128, n_buckets=32):
        super().__init__()
        self.max_distance = max_distance
        self.n_buckets = n_buckets
        self.bias = nn.Embedding(n_buckets, n_heads)
        nn.init.zeros_(self.bias.weight)

    @staticmethod
    def _relative_position_bucket(relative_position, max_distance, n_buckets):
        """Chia khoảng cách thành bucket: bucket nhỏ cho gần, bucket lớn cho xa."""
        ret = torch.zeros_like(relative_position, dtype=torch.long)
        n = -relative_position
        n = torch.clamp(n, min=0)
        # Nửa bucket cho khoảng cách nhỏ, nửa cho khoảng cách lớn (log scale)
        num_buckets = n_buckets // 2
        ret += (n < num_buckets).long() * n
        n = torch.clamp(n - num_buckets, min=0)
        max_exact = num_buckets
        is_small = n < max_exact
        val_if_large = max_exact + (
            torch.log(n.float() / max_exact + 1e-6)
            / math.log(max_distance / max_exact)
            * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.clamp(val_if_large, max=num_buckets - 1)
        ret += (~is_small).long() * (val_if_large - ret)
        return ret

    def forward(self, seq_len_q, seq_len_k, device):
        """Trả về bias shape (1, n_heads, seq_len_q, seq_len_k)."""
        context_position = torch.arange(seq_len_q, device=device)[:, None]
        memory_position = torch.arange(seq_len_k, device=device)[None, :]
        relative_position = memory_position - context_position  # (q_len, k_len)
        rp_bucket = self._relative_position_bucket(
            relative_position, self.max_distance, self.n_buckets
        )
        values = self.bias(rp_bucket)  # (q_len, k_len, n_heads)
        values = values.permute(2, 0, 1).unsqueeze(0)  # (1, n_heads, q_len, k_len)
        return values


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, mask=None, rel_bias=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        # CẢI TIẾN: cộng relative position bias nếu có
        if rel_bias is not None:
            scores = scores + rel_bias

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)
        # Tránh NaN nếu cả hàng bị mask hết
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, use_rel_pos=False, max_distance=128):
        super().__init__()
        assert d_model % n_heads == 0, "d_model phải chia hết cho n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_rel_pos = use_rel_pos

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention()

        if use_rel_pos:
            self.rel_bias = RelativePositionBias(n_heads, max_distance=max_distance)

    def forward(self, q, k, v, mask=None):
        batch_size, q_len = q.size(0), q.size(1)
        k_len = k.size(1)

        q = self.w_q(q).view(batch_size, q_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, k_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, k_len, self.n_heads, self.d_k).transpose(1, 2)

        rel_bias = None
        if self.use_rel_pos:
            rel_bias = self.rel_bias(q_len, k_len, q.device)

        out, _ = self.attention(q, k, v, mask=mask, rel_bias=rel_bias)

        out = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        out = self.w_o(out)
        return out