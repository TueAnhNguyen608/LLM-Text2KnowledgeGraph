import math
import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .layers import EncoderLayer, DecoderLayer
from .positional import PositionalEncoding


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self, vocab_size, d_model=512, n_heads=8,
        n_enc_layers=6, n_dec_layers=6, d_ff=2048,
        dropout=0.1, pad_id=0,
        # === CỜ CẢI TIẾN ===
        use_pre_ln=False,          # True = cải tiến, False = baseline
        ffn_type="relu",           # "relu" = baseline, "swiglu" = cải tiến
        use_rel_pos=False,         # True = dùng relative PE thay sinusoidal
        weight_tying=False,        # True = chia sẻ embedding ↔ output
        drop_path=0.0,             # >0 = stochastic depth
        d_ff_swiglu=None,          # d_ff riêng cho SwiGLU (cân bằng tham số)
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.use_rel_pos = use_rel_pos

        # Embeddings
        self.src_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        # Positional Encoding: sinusoidal chỉ khi KHÔNG dùng relative PE
        if not use_rel_pos:
            self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        else:
            self.pos_encoding = None

        # Chọn d_ff cho SwiGLU (nếu có)
        ffn_d_ff = d_ff
        if ffn_type == "swiglu" and d_ff_swiglu is not None:
            ffn_d_ff = d_ff_swiglu

        # DropPath schedule: tăng dần theo độ sâu layer
        n_layers = max(n_enc_layers, n_dec_layers)
        drop_path_rates = [drop_path * i / max(1, n_layers - 1)
                           for i in range(n_layers)]

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(
                d_model, n_heads, ffn_d_ff if ffn_type == "swiglu" else d_ff,
                dropout, use_pre_ln=use_pre_ln, ffn_type=ffn_type,
                use_rel_pos=use_rel_pos, drop_path=drop_path_rates[i]
            )
            for i in range(n_enc_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(
                d_model, n_heads, ffn_d_ff if ffn_type == "swiglu" else d_ff,
                dropout, use_pre_ln=use_pre_ln, ffn_type=ffn_type,
                use_rel_pos=use_rel_pos, drop_path=drop_path_rates[i]
            )
            for i in range(n_dec_layers)
        ])

        # Output projection
        if weight_tying:
            self.fc_out = nn.Linear(d_model, vocab_size, bias=False)
            self.fc_out.weight = self.tgt_embedding.weight
        else:
            self.fc_out = nn.Linear(d_model, vocab_size)

        # Khởi tạo Xavier cho ổn định
        self._init_weights()

    def _init_weights(self):
        # FIX: LayerNorm weight (gamma) phải = 1, không phải 0.
        # Khởi tạo gamma=0 làm LayerNorm triệt tiêu tín hiệu,
        # đặc biệt khiến Post-LN (baseline) không thể hội tụ.
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "norm" in name and "weight" in name:
                nn.init.ones_(p)        # LayerNorm gamma = 1
            elif p.dim() == 1:
                nn.init.zeros_(p)       # bias = 0

    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.tril(torch.ones((sz, sz), dtype=torch.bool, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, sz, sz)

    def create_mask(self, src, tgt):
        src_mask = (src != self.pad_id).unsqueeze(1).unsqueeze(2)          # (B,1,1,src_len)
        tgt_padding_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2)  # (B,1,1,tgt_len)
        tgt_causal_mask = self.generate_square_subsequent_mask(tgt.shape[1], tgt.device)
        tgt_mask = tgt_causal_mask & tgt_padding_mask                      # (B,1,tgt_len,tgt_len)
        memory_mask = src_mask
        return src_mask, tgt_mask, memory_mask

    def _embed(self, ids, embedding):
        x = embedding(ids) * math.sqrt(self.d_model)
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
        return x

    def encode(self, src, src_mask):
        x = self._embed(src, self.src_embedding)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, memory, tgt_mask, memory_mask):
        x = self._embed(tgt, self.tgt_embedding)
        for layer in self.decoder_layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return x

    def forward(self, src, tgt, src_mask, tgt_mask, memory_mask):
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, tgt_mask, memory_mask)
        return self.fc_out(out)