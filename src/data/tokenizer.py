import os
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

def train_bpe_tokenizer(jsonl_path, vocab_size=12000, save_path="data/tokenizer/bpe_tokenizer.json"):
    print("Đang khởi tạo Tokenizer...")
    # TỰ ĐỘNG TẠO THƯ MỤC NẾU CHƯA CÓ
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"],
        min_frequency=2,
    )

    def get_training_corpus():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                yield data["source"]

    print("Đang huấn luyện Tokenizer...")
    tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)
    tokenizer.save(save_path)
    print(f"Đã lưu tokenizer tại: {save_path}")

if __name__ == "__main__":
    train_bpe_tokenizer("data/processed/train.jsonl")