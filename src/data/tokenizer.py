import os
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

def train_bpe_tokenizer(jsonl_path, vocab_size=12000, save_path="data/tokenizer/bpe_tokenizer.json"):
    print("Đang khởi tạo Tokenizer...")
    
    # --- DÒNG SỬA LỖI NẰM Ở ĐÂY ---
    # Tự động tạo thư mục data/tokenizer/ nếu nó chưa tồn tại
    os.makedirs(os.path.dirname(save_path), exist_ok=True) 
    # ------------------------------

    # Khởi tạo một BPE tokenizer trống
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    
    # Tách từ dựa trên khoảng trắng và dấu câu
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # Cấu hình Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"],
        min_frequency=2,
    )

    # Hàm generator để đọc dữ liệu (chỉ lấy phần 'source' là văn bản)
    def get_training_corpus():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                yield data["source"]

    print("Đang huấn luyện Tokenizer (có thể mất 1-2 phút)...")
    tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)

    # Lưu tokenizer
    tokenizer.save(save_path)
    print(f"Đã lưu tokenizer tại: {save_path}")

if __name__ == "__main__":
    # Huấn luyện CHỈ TRÊN TẬP TRAIN (theo đúng yêu cầu đề bài)
    train_bpe_tokenizer("data/processed/train.jsonl")