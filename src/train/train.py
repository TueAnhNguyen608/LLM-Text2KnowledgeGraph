import os, sys, math, time, json, random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

# Thêm thư mục gốc (text_to_triples) vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.config import ModelConfig, BASELINE, ABL_PRE_LN, ABL_PRE_LN_SWIGLU, ABL_FULL, ABL_MAX

from src.data.dataset import Text2TriplesDataset, collate_fn
from src.models.transformer.model import Seq2SeqTransformer
from src.train.decode import greedy_decode, beam_search_decode
from src.train.evaluate import compute_metrics


class NoamLR(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, d_model, warmup_steps=1000, last_epoch=-1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(1, self.last_epoch)
        lr = (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return [lr for _ in self.base_lrs]


def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_model(cfg: ModelConfig, device):
    model = Seq2SeqTransformer(
        vocab_size=cfg.vocab_size, d_model=cfg.d_model, n_heads=cfg.n_heads,
        n_enc_layers=cfg.n_enc_layers, n_dec_layers=cfg.n_dec_layers,
        d_ff=cfg.d_ff, dropout=cfg.dropout, pad_id=cfg.pad_id,
        use_pre_ln=cfg.use_pre_ln, ffn_type=cfg.ffn_type,
        use_rel_pos=cfg.use_rel_pos, weight_tying=cfg.weight_tying,
        drop_path=cfg.drop_path, d_ff_swiglu=cfg.d_ff_swiglu,
    ).to(device)
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_config(cfg: ModelConfig, name: str, epochs=10, batch_size=32,
                     grad_accum=2, seed=42, out_dir="runs"):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    run_dir = os.path.join(out_dir, name)
    os.makedirs(run_dir, exist_ok=True)

    # Lưu config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)

    # Data
    train_ds = Text2TriplesDataset("data/processed/train.jsonl", "data/tokenizer/bpe_tokenizer.json")
    val_ds = Text2TriplesDataset("data/processed/val.jsonl", "data/tokenizer/bpe_tokenizer.json")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=lambda b: collate_fn(b, pad_id=cfg.pad_id),
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=lambda b: collate_fn(b, pad_id=cfg.pad_id),
                            num_workers=2, pin_memory=True)

    # Model
    model = build_model(cfg, device)
    print(f"[{name}] Số tham số: {count_params(model):,}")

    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id,
                                    label_smoothing=cfg.label_smoothing)
    val_criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id)
    optimizer = optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamLR(optimizer, d_model=cfg.d_model, warmup_steps=1000)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_val = float("inf")
    patience = 6
    bad_epochs = 0
    log = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        t0 = time.time()
        for batch_idx, (src, tgt) in enumerate(train_loader):
            src, tgt = src.to(device), tgt.to(device, non_blocking=True)
            tgt_in, tgt_exp = tgt[:, :-1], tgt[:, 1:]
            src_mask, tgt_mask, mem_mask = model.create_mask(src, tgt_in)

            with autocast(enabled=(device.type == "cuda")):
                logits = model(src, tgt_in, src_mask, tgt_mask, mem_mask)
                loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_exp.reshape(-1))
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            if (batch_idx + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            total_loss += loss.item() * grad_accum
            if batch_idx % 100 == 0:
                lr = scheduler.get_last_lr()[0]
                print(f"[{name}] Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} "
                      f"| Loss {loss.item()*grad_accum:.4f} | LR {lr:.6f}")

        train_loss = total_loss / len(train_loader)

        # Validate (dùng val_criterion không smoothing để so sánh chuẩn xác)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_in, tgt_exp = tgt[:, :-1], tgt[:, 1:]
                src_mask, tgt_mask, mem_mask = model.create_mask(src, tgt_in)
                with autocast(enabled=(device.type == "cuda")):
                    logits = model(src, tgt_in, src_mask, tgt_mask, mem_mask)
                    loss = val_criterion(logits.reshape(-1, cfg.vocab_size), tgt_exp.reshape(-1))
                val_loss += loss.item()
        val_loss /= len(val_loader)

        elapsed = time.time() - t0
        print(f"[{name}] Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f} | {elapsed:.1f}s")
        log.append({"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss})

        with open(os.path.join(run_dir, "log.json"), "w") as f:
            json.dump(log, f, indent=2)

        # Lưu checkpoint tốt nhất
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": vars(cfg),
                "epoch": epoch + 1,
                "val_loss": val_loss,
            }, os.path.join(run_dir, "best.pt"))
            print(f"[{name}] ✅ Lưu checkpoint tốt nhất (val_loss={val_loss:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{name}] Early stopping sau {epoch+1} epoch")
                break

    return os.path.join(run_dir, "best.pt"), best_val


def main():
    # Chạy lần lượt các config (ablation)
    configs = {
        "baseline": BASELINE,
        "pre_ln": ABL_PRE_LN,
        "pre_ln_swiglu": ABL_PRE_LN_SWIGLU,
        "full": ABL_FULL,
        # "max_rel_pos": ABL_MAX,   # bật nếu muốn thử relative PE
    }
    results = {}
    for name, cfg in configs.items():
        n_epochs = 15 if name == "baseline" else 10
        ckpt, best_val = train_one_config(cfg, name, epochs=n_epochs)
        results[name] = {"ckpt": ckpt, "best_val": best_val}

    with open("runs/summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Xong! Kết quả:", results)


if __name__ == "__main__":
    main()