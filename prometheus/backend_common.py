"""Hyperparameters and data handling shared by both backends, so they train on identical batches."""
import math
import random

RANK, SCALE, LR, EPOCHS, TRAIN_BATCH = 16, 2.0, 1e-4, 2, 4
MAX_NEW = {"algebra": 1024, "code": 512}


def encode_pairs(ids, tok, pairs):
    """[(prompt + completion + end token, prompt length)]; loss is taken on the completion only."""
    out = []
    for p, c in pairs:
        head = ids(p)
        out.append((head + tok.encode(c, add_special_tokens=False) + [tok.eos_token_id], len(head)))
    return out


def batches(lengths, seed):
    """Length-sorted batches in shuffled order, reshuffled every epoch. A short final batch is kept."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups, r, plan = [order[s:s + TRAIN_BATCH] for s in range(0, len(order), TRAIN_BATCH)], random.Random(seed), []
    for _ in range(EPOCHS):
        r.shuffle(groups)
        plan += [list(g) for g in groups]
    return plan


def lr_at(it, total):
    """5% linear warmup, then cosine decay to a tenth of the peak."""
    warm = max(1, total // 20)
    if it < warm:
        return LR * (it + 1) / warm
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))))
