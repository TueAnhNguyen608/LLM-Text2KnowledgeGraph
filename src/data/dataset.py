import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
import json

class Text2TriplesDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer_path, max_src_len=128, max_tgt_len=256):
        self.data = []
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        # Cấu hình độ dài tối đa
        self.tokenizer.enable_truncation(max_length=max_src_len) 
        self.max_tgt_len = max_tgt_len

        # Lấy ID của các token đặc biệt
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.eos_id = self.tokenizer.token_to_id("[EOS]")
        self.bos_id = self.tokenizer.token_to_id("[BOS]")

        # Đọc dữ liệu
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        source_text = item["source"]
        target_text = item["target_serialized"]

        # 1. Encode văn bản đầu vào (Source)
        src_encoding = self.tokenizer.encode(source_text)
        src_ids = src_encoding.ids

        # 2. Encode văn bản đầu ra (Target - chứa các triples)
        # Cắt bớt nếu target quá dài để tránh tràn bộ nhớ
        tgt_encoding = self.tokenizer.encode(target_text)
        tgt_ids = tgt_encoding.ids
        
        # Thêm [BOS] vào đầu và [EOS] vào cuối (nếu tokenizer chưa tự thêm)
        tgt_ids = [self.bos_id] + tgt_ids[:self.max_tgt_len - 2] + [self.eos_id]

        return {
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long)
        }

def collate_fn(batch, pad_id=0):
    """Hàm này gom các câu có độ dài khác nhau thành 1 batch và thêm [PAD] cho bằng nhau"""
    src_batch = [item["src_ids"] for item in batch]
    tgt_batch = [item["tgt_ids"] for item in batch]

    # Tự động thêm [PAD] để các câu có cùng độ dài trong batch
    src_padded = torch.nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=pad_id)
    tgt_padded = torch.nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=pad_id)

    return src_padded, tgt_padded