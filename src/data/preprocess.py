import os
import pandas as pd
import json
import requests
import urllib3
from tqdm import tqdm

# Tắt cảnh báo SSL (chỉ dùng cho môi trường mạng có vấn đề chứng chỉ)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Tạo thư mục nếu chưa có
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)


def download_file(url, output_path):
    """Tải file với thanh tiến trình và bỏ qua kiểm tra SSL"""
    print(f"Đang tải: {url}")
    response = requests.get(url, stream=True, verify=False)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    with open(output_path, 'wb') as file, tqdm(
        desc=os.path.basename(output_path),
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)


# 1. Tải dữ liệu về thư mục data/raw
url_train = "https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/train/0000.parquet"
url_val = "https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/validation/0000.parquet"
url_test = "https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/test/0000.parquet"

path_train = "data/raw/train.parquet"
path_val = "data/raw/val.parquet"
path_test = "data/raw/test.parquet"

if not os.path.exists(path_train):
    download_file(url_train, path_train)
if not os.path.exists(path_val):
    download_file(url_val, path_val)
if not os.path.exists(path_test):
    download_file(url_test, path_test)

print("Tải xong! Đang đọc dữ liệu...")
train_df = pd.read_parquet(path_train)
val_df = pd.read_parquet(path_val)
test_df = pd.read_parquet(path_test)


def process_and_save(df, split_name):
    output_path = f"data/processed/{split_name}.jsonl"
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            # 1. Lấy văn bản làm source
            source = row['target'].strip()

            # 2. Xử lý triples
            raw_triples = row['input']
            triples_list = []
            serialized_parts = []

            for t_str in raw_triples:
                parts = [p.strip() for p in t_str.split("|")]
                if len(parts) == 3:
                    # Thay '_' bằng khoảng trắng và làm sạch dấu ngoặc kép thừa
                    subj = parts[0].replace("_", " ").strip('" ')
                    pred = parts[1].strip()
                    obj = parts[2].replace("_", " ").strip('" ')

                    triples_list.append({
                        "subject": subj, "predicate": pred, "object": obj
                    })
                    # Định dạng chuỗi: S | P | O
                    serialized_parts.append(f"{subj} | {pred} | {obj}")

            # Nối các triple bằng [SEP] (không thêm [EOS] vì dataset.py tự thêm)
            target_serialized = " [SEP] ".join(serialized_parts)

            # 3. Lưu dict ra jsonl
            data_dict = {
                "source": source,
                "target_serialized": target_serialized,
                "triples": triples_list,
                "category": row['category'],
                "num_triples": len(triples_list)
            }
            f.write(json.dumps(data_dict, ensure_ascii=False) + "\n")
            count += 1
    print(f"Đã lưu {count} mẫu vào {output_path}")


print("Đang xử lý Train...")
process_and_save(train_df, "train")
print("Đang xử lý Validation...")
process_and_save(val_df, "val")
print("Đang xử lý Test...")
process_and_save(test_df, "test")

print("Hoàn tất tiền xử lý dữ liệu!")