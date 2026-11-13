import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Tạo ma trận positional encoding kích thước (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Công thức tính div_term (10000^(2i/d_model))
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Áp dụng hàm sin cho các cột chẵn, cos cho các cột lẻ
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Thêm chiều batch_size vào: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # Lưu pe vào buffer để nó không bị tính là tham số cần train
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x có kích thước (batch_size, seq_len, d_model)
        # Cộng positional encoding vào embedding của x
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)