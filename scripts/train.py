import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os
import math

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset import Text2TriplesDataset, collate_fn
from src.models.transformer.model import Seq2SeqTransformer

class NoamLR(optim.lr_scheduler._LRScheduler):
    """CẢI TIẾN: Noam Learning Rate Scheduler (Từ bài báo gốc của Vaswani)"""
    def __init__(self, optimizer, d_model, warmup_steps=4000, last_epoch=-1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(1, self.last_epoch)
        lr = (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return [lr for _ in self.base_lrs]

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang huấn luyện trên: {device}")

    # 1. Cấu hình siêu tham số
    vocab_size = 12000
    d_model = 512
    n_heads = 8
    n_enc_layers = 6
    n_dec_layers = 6
    d_ff = 2048
    batch_size = 16
    epochs = 2 

    # 2. Load dữ liệu
    print("Đang tải dữ liệu...")
    train_dataset = Text2TriplesDataset("data/processed/train.jsonl", "data/tokenizer/bpe_tokenizer.json")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, pad_id=0))

    # 3. Khởi tạo mô hình
    print("Đang khởi tạo mô hình...")
    model = Seq2SeqTransformer(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, 
        n_enc_layers=n_enc_layers, n_dec_layers=n_dec_layers, d_ff=d_ff
    ).to(device)

    # 4. Loss và Optimizer
    # CẢI TIẾN 2: Label Smoothing (Giúp mô hình không quá tự tin, giảm overfitting)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1) 
    optimizer = optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    
    # Gọi Scheduler (LR ban đầu = 1.0 là dummy, scheduler sẽ tự tính LR thật)
    scheduler = NoamLR(optimizer, d_model=d_model, warmup_steps=4000)

    # 5. Vòng lặp huấn luyện
    global_step = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (src, tgt) in enumerate(train_loader):
            src, tgt = src.to(device), tgt.to(device)

            tgt_input = tgt[:, :-1]
            tgt_expected = tgt[:, 1:]

            src_mask, tgt_mask, memory_mask = model.create_mask(src, tgt_input)

            optimizer.zero_grad()
            logits = model(src, tgt_input, src_mask, tgt_mask, memory_mask)

            loss = criterion(logits.reshape(-1, vocab_size), tgt_expected.reshape(-1))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step() # Cập nhật Learning Rate
            global_step += 1

            total_loss += loss.item()

            if batch_idx % 100 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | LR: {current_lr:.6f}")

        avg_loss = total_loss / len(train_loader)
        print(f"==> Kết thúc Epoch {epoch+1}, Loss trung bình: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pt")
        print(f"Đã lưu mô hình tại model_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    train()