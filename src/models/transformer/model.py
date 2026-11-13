import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .layers import EncoderLayer, DecoderLayer
from .positional import PositionalEncoding

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_enc_layers=6, n_dec_layers=6, d_ff=2048, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model

        # 1. Embeddings
        self.src_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # 2. Encoder và Decoder Layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_dec_layers)
        ])

        # 3. Output Projection
        self.fc_out = nn.Linear(d_model, vocab_size)

        # CẢI TIẾN: Weight Tying (Dùng chung trọng số giữa Embedding và Output)
        self.fc_out.weight = self.tgt_embedding.weight

    def generate_square_subsequent_mask(self, sz):
        """Tạo Causal Mask (tam giác dưới) để che các từ trong tương lai.
        Trả về ma trận Boolean (True ở vị trí được phép nhìn, False ở vị trí bị che)."""
        # Tạo ma trận tam giác dưới toàn số 1 (True)
        mask = torch.tril(torch.ones((sz, sz), dtype=torch.bool))
        return mask

    def create_mask(self, src, tgt):
        """Tạo toàn bộ mask cho Encoder và Decoder"""
        # 1. Padding mask cho src (che các token [PAD])
        src_mask = (src != self.pad_id).unsqueeze(1).unsqueeze(2) # (B, 1, 1, src_len)

        # 2. Causal mask cho tgt (dùng Boolean)
        tgt_seq_len = tgt.shape[1]
        tgt_causal_mask = self.generate_square_subsequent_mask(tgt_seq_len).to(tgt.device)

        # 3. Kết hợp Causal mask và Padding mask cho tgt
        tgt_padding_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2) # (B, 1, 1, tgt_len)
        tgt_mask = tgt_causal_mask & tgt_padding_mask

        # 4. Memory mask (che padding của src khi làm Cross-Attention)
        memory_mask = src_mask

        return src_mask, tgt_mask, memory_mask

    def encode(self, src, src_mask):
        # src: (batch, src_len)
        src_emb = self.pos_encoding(self.src_embedding(src) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32)))
        out = src_emb
        for layer in self.encoder_layers:
            out = layer(out, src_mask)
        return out

    def decode(self, tgt, memory, tgt_mask, memory_mask):
        # tgt: (batch, tgt_len)
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32)))
        out = tgt_emb
        for layer in self.decoder_layers:
            out = layer(out, memory, tgt_mask, memory_mask)
        return out

    def forward(self, src, tgt, src_mask, tgt_mask, memory_mask):
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, tgt_mask, memory_mask)
        return self.fc_out(out)