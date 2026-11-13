import os, sys, json, torch
from torch.utils.data import DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tokenizers import Tokenizer
from src.data.dataset import Text2TriplesDataset, collate_fn
from src.models.transformer.model import Seq2SeqTransformer
from src.train.decode import greedy_decode, beam_search_decode
from src.train.evaluate import compute_metrics, evaluate_by_num_triples


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = Seq2SeqTransformer(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_enc_layers=cfg["n_enc_layers"], n_dec_layers=cfg["n_dec_layers"],
        d_ff=cfg["d_ff"], dropout=cfg["dropout"], pad_id=cfg["pad_id"],
        use_pre_ln=cfg["use_pre_ln"], ffn_type=cfg["ffn_type"],
        use_rel_pos=cfg["use_rel_pos"], weight_tying=cfg["weight_tying"],
        drop_path=cfg["drop_path"], d_ff_swiglu=cfg["d_ff_swiglu"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def run_eval(ckpt_path, method="beam", beam_size=5, lp=0.6):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file("data/tokenizer/bpe_tokenizer.json")
    model, cfg = load_model(ckpt_path, device)

    test_ds = Text2TriplesDataset("data/processed/test.jsonl", "data/tokenizer/bpe_tokenizer.json")
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False,
                             collate_fn=lambda b: collate_fn(b, pad_id=cfg["pad_id"]))

    all_preds, all_golds, num_triples = [], [], []
    for src, tgt in test_loader:
        src = src.to(device)
        if method == "greedy":
            out = greedy_decode(model, src, tokenizer, device=device)
            preds = [tokenizer.decode(seq.tolist()) for seq in out]
        else:
            preds = []
            for i in range(src.size(0)):
                seqs = beam_search_decode(model, src[i:i+1], tokenizer,
                                          beam_size=beam_size, length_penalty=lp,
                                          device=device)
                preds.append(tokenizer.decode(seqs[0]))
        golds = [tokenizer.decode(seq.tolist()) for seq in tgt]
        all_preds.extend(preds)
        all_golds.extend(golds)

    # Đếm số bộ ba gold mỗi văn bản
    for g in all_golds:
        n = g.count("[SEP]") + 1 if "|" in g else 0
        num_triples.append(n)

    overall = compute_metrics(all_preds, all_golds)
    by_num = evaluate_by_num_triples(all_preds, all_golds, num_triples)
    print("=== OVERALL ===")
    print(json.dumps(overall, indent=2, ensure_ascii=False))
    print("=== BY NUM TRIPLES ===")
    print(json.dumps(by_num, indent=2, ensure_ascii=False))
    return overall, by_num


if __name__ == "__main__":
    for name in ["baseline", "pre_ln", "pre_ln_swiglu", "full"]:
        ckpt = f"runs/{name}/best.pt"
        if not os.path.exists(ckpt):
            print(f"Skip {name} (no ckpt)")
            continue
        print(f"\n===== {name} =====")
        run_eval(ckpt, method="beam", beam_size=5, lp=0.6)