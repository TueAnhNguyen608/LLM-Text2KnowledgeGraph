import torch


@torch.no_grad()
def greedy_decode(model, src, tokenizer, max_len=256, device="cuda"):
    model.eval()
    pad_id = model.pad_id
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    src = src.to(device)
    src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
    memory = model.encode(src, src_mask)

    ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=device)

    for _ in range(max_len):
        tgt_mask = model.generate_square_subsequent_mask(ys.size(1), device)
        tgt_pad = (ys != pad_id).unsqueeze(1).unsqueeze(2)
        tgt_mask = tgt_mask & tgt_pad

        out = model.decode(ys, memory, tgt_mask, src_mask)
        logits = model.fc_out(out[:, -1, :])
        next_tok = logits.argmax(dim=-1, keepdim=True)

        # Giữ nguyên [EOS] cho các câu đã kết thúc trong batch
        next_tok = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_tok, eos_id),
            next_tok,
        )
        ys = torch.cat([ys, next_tok], dim=1)
        finished |= (next_tok.squeeze(1) == eos_id)
        if finished.all():
            break

    return ys


@torch.no_grad()
def beam_search_decode(model, src, tokenizer, beam_size=5,
                       max_len=256, length_penalty=0.6, device="cuda"):
    """
    Beam Search với chuẩn hóa độ dài Wu et al. (2016).
    Trả về list các chuỗi token ID (đã bỏ [BOS]).
    """
    model.eval()
    pad_id = model.pad_id
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    src = src.to(device)
    B = src.size(0)
    src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
    memory = model.encode(src, src_mask)

    memory = memory.repeat_interleave(beam_size, dim=0)
    src_mask_b = src_mask.repeat_interleave(beam_size, dim=0)

    ys = torch.full((B * beam_size, 1), bos_id, dtype=torch.long, device=device)
    beam_scores = torch.zeros((B, beam_size), device=device)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view(-1)

    final_seqs = [[] for _ in range(B)]
    final_scores = [[] for _ in range(B)]

    for _ in range(max_len):
        tgt_mask = model.generate_square_subsequent_mask(ys.size(1), device)
        tgt_pad = (ys != pad_id).unsqueeze(1).unsqueeze(2)
        tgt_mask = tgt_mask & tgt_pad

        out = model.decode(ys, memory, tgt_mask, src_mask_b)
        logits = model.fc_out(out[:, -1, :])
        log_probs = torch.log_softmax(logits, dim=-1)

        vocab_size = log_probs.size(-1)
        scores = beam_scores.view(B, beam_size, 1) + log_probs.view(B, beam_size, vocab_size)
        scores = scores.view(B, beam_size * vocab_size)

        topk_scores, topk_idx = torch.topk(scores, beam_size, dim=-1)
        beam_scores = topk_scores.view(-1)
        token_idx = topk_idx % vocab_size
        beam_idx = topk_idx // vocab_size

        ys = ys.view(B, beam_size, -1)
        ys = ys[torch.arange(B, device=device).unsqueeze(1), beam_idx]
        ys = ys.reshape(B * beam_size, -1)
        ys = torch.cat([ys, token_idx.view(-1, 1)], dim=1)

        for b in range(B):
            for k in range(beam_size):
                idx = b * beam_size + k
                if ys[idx, -1].item() == eos_id:
                    if len(final_seqs[b]) < beam_size:
                        seq = ys[idx, 1:].tolist()
                        lp = ((5.0 + len(seq)) / 6.0) ** length_penalty
                        score = beam_scores[idx].item() / lp
                        final_seqs[b].append(seq)
                        final_scores[b].append(score)
                    beam_scores[idx] = -1e9

        if all(len(s) >= beam_size for s in final_seqs):
            break

    best = []
    for b in range(B):
        if len(final_scores[b]) == 0:
            best.append(ys[b * beam_size].tolist()[1:])
        else:
            best_idx = max(range(len(final_scores[b])), key=lambda j: final_scores[b][j])
            best.append(final_seqs[b][best_idx])
    return best