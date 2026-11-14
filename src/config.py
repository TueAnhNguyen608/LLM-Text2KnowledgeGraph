from dataclasses import dataclass, asdict

@dataclass
class ModelConfig:
    vocab_size: int = 12000
    d_model: int = 512
    n_heads: int = 8
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    pad_id: int = 0
    # Cờ cải tiến
    use_pre_ln: bool = False
    ffn_type: str = "relu"
    use_rel_pos: bool = False
    weight_tying: bool = False
    drop_path: float = 0.0
    d_ff_swiglu: int = None
    label_smoothing: float = 0.0


# BASELINE: Post-LN + ReLU + sinusoidal PE (Vaswani 2017)
# FIX: label_smoothing=0.1 (chuẩn paper gốc) để baseline hội tụ được.
BASELINE = ModelConfig(
    use_pre_ln=False, ffn_type="relu", use_rel_pos=False,
    weight_tying=False, drop_path=0.0, label_smoothing=0.1,
)

# Cải tiến từng bước (dùng cho ablation)
ABL_PRE_LN = ModelConfig(use_pre_ln=True)

ABL_PRE_LN_SWIGLU = ModelConfig(
    use_pre_ln=True, ffn_type="swiglu",
    d_ff_swiglu=int(2048 * 2 / 3),   # ≈1365, cân bằng tham số
)

ABL_FULL = ModelConfig(
    use_pre_ln=True, ffn_type="swiglu",
    d_ff_swiglu=int(2048 * 2 / 3),
    weight_tying=True, drop_path=0.1,
    use_rel_pos=False,               # relative PE tùy chọn
    label_smoothing=0.1,
)

# Bản "max" nếu muốn thử relative PE
ABL_MAX = ModelConfig(
    use_pre_ln=True, ffn_type="swiglu",
    d_ff_swiglu=int(2048 * 2 / 3),
    weight_tying=True, drop_path=0.1,
    use_rel_pos=True, label_smoothing=0.1,
)