"""PyTorch backend for NVIDIA GPUs, with the same interface as backend_mlx.

ponytail: plain transformers generate(), so each batch waits for its longest sample. If sampling
dominates cost in the main runs, replace generate() with vLLM behind the same method.
"""
import gc
import os
import math
import tempfile
import time

import numpy as np

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no Hub kernel lookups: plain sdpa, and no rate limits across parallel pods
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend_common import EPOCHS, LR, MAX_NEW, RANK, SCALE, TRAIN_BATCH, batches, encode_pairs, lr_at

ADAPTER_FILE = "adapter_model.safetensors"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BF16 = DEV == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
DTYPE = torch.bfloat16 if BF16 else torch.float16


def describe():
    return {"backend": "torch", "device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "dtype": str(DTYPE), "torch": torch.__version__}


def free():
    gc.collect()  # drop any weights held only by reference cycles before the next model loads
    if DEV == "cuda":
        torch.cuda.empty_cache()


def completion_loss(causal, x, mask, labels, chunk=512):
    """Mean cross-entropy over completion tokens, the same value as transformers' built-in loss.

    The vocabulary has about 152k entries, so logits for a whole batch take gigabytes. Here logits exist
    only for completion tokens, `chunk` at a time, and are recomputed in the backward pass.
    """
    h = causal.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
    keep = labels[:, 1:] != -100
    h, y = h[keep], labels[:, 1:][keep]
    part = lambda hs, ys: torch.nn.functional.cross_entropy(causal.lm_head(hs).float(), ys, reduction="sum")
    return sum(checkpoint(part, h[s:s + chunk], y[s:s + chunk], use_reentrant=False) for s in range(0, len(y), chunk)) / len(y)


def preflight(repo, tokens=1536):
    """Train on one batch as long as any the pilot can produce, so a memory problem shows up in the first minutes."""
    m = Model(repo)
    word = m.tok.encode(" solve", add_special_tokens=False)[0]
    with tempfile.TemporaryDirectory() as tmp:
        info = m.train([("x", m.tok.decode([word] * tokens))] * TRAIN_BATCH, tmp)
    del m
    free()
    return {k: info[k] for k in ("seconds", "tokens_trained", "peak_memory_gb")}


class Model:
    def __init__(self, repo, adapter=None):
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPE, attn_implementation="sdpa", use_kernels=False).to(DEV)
        self.eos = sorted({self.tok.eos_token_id, *np.atleast_1d(self.model.generation_config.eos_token_id).tolist()})
        self.adapter = adapter
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
        # the checkpoint's own top_p/top_k/repetition penalty would make sampling differ from the MLX path
        self.model.generation_config = type(self.model.generation_config)(eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id)

    def _ids(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True, return_dict=False)

    @torch.inference_mode()
    def generate(self, problems, temp=0.0, seed=0, batch=64, guard=lambda: None):
        torch.manual_seed(seed)
        self.model.eval()
        ids = [self._ids(p.prompt) for p in problems]
        # similar problems finish at similar lengths, so batch by skill, level, then prompt length
        order = sorted(range(len(problems)), key=lambda i: (problems[i].skill, problems[i].level, len(ids[i])))
        texts, trunc, n_out, t0 = [None] * len(problems), [False] * len(problems), 0, time.time()
        groups = [[i for i in order if problems[i].skill == s] for s in dict.fromkeys(problems[i].skill for i in order)]
        todo = [g[s:s + batch] for g in groups for s in range(0, len(g), batch)]
        while todo:
            guard()
            idx = todo.pop(0)
            cap, width = MAX_NEW[problems[idx[0]].skill], max(len(ids[i]) for i in idx)
            x = torch.tensor([[self.tok.pad_token_id] * (width - len(ids[i])) + ids[i] for i in idx], device=DEV)
            m = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in idx], device=DEV)
            kw = {"do_sample": True, "temperature": temp, "top_k": 0, "top_p": 1.0} if temp else {"do_sample": False}
            try:
                out = self.model.generate(input_ids=x, attention_mask=m, max_new_tokens=cap, **kw)[:, width:].tolist()
            except torch.OutOfMemoryError:
                if len(idx) == 1:
                    raise
                h = len(idx) // 2
                todo[:0] = [idx[:h], idx[h:]]
                out = None
            if out is None:
                torch.cuda.empty_cache()
                continue
            for i, o in zip(idx, out):
                end = next((j for j, t in enumerate(o) if t in self.eos), None)
                trunc[i], o = end is None, o[:end]
                n_out += len(o)
                texts[i] = self.tok.decode(o, skip_special_tokens=True)
        dt = time.time() - t0
        return texts, trunc, {"seconds": round(dt, 1), "tokens_in": sum(map(len, ids)), "tokens_out": n_out, "out_tok_per_s": round(n_out / dt, 1)}

    def train(self, pairs, out_dir, seed=0, guard=lambda: None):
        assert self.adapter is None, "train() must start from the base model"
        torch.manual_seed(seed)
        data = encode_pairs(self._ids, self.tok, pairs)
        model = get_peft_model(self.model, LoraConfig(r=RANK, lora_alpha=SCALE * RANK, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        causal = model.get_base_model()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        scaler = torch.amp.GradScaler(DEV, enabled=not BF16)
        plan = batches([len(d) for d, _ in data], seed)
        model.train()
        log, t0 = [], time.time()
        for it, idx in enumerate(plan):
            guard()
            width = max(len(data[i][0]) for i in idx)
            x = torch.tensor([data[i][0] + [self.tok.pad_token_id] * (width - len(data[i][0])) for i in idx], device=DEV)
            y = torch.tensor([[-100] * data[i][1] + data[i][0][data[i][1]:] + [-100] * (width - len(data[i][0])) for i in idx], device=DEV)
            for g in opt.param_groups:
                g["lr"] = lr_at(it, len(plan))
            with torch.autocast(DEV, dtype=DTYPE):
                loss = completion_loss(causal, x, (torch.arange(width, device=DEV)[None] < torch.tensor([[len(data[i][0])] for i in idx], device=DEV)).long(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, math.inf)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if it % max(1, len(plan) // 20) == 0 or it == len(plan) - 1:
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"non-finite loss at step {it}")
                log.append({"iteration": it + 1, "train_loss": round(loss.item(), 4), "grad_norm": round(gnorm.item(), 4)})
        model.save_pretrained(str(out_dir))
        norm = math.sqrt(sum((p.float() ** 2).sum().item() for n, p in model.named_parameters() if "lora_B" in n))
        return {"seconds": round(time.time() - t0, 1), "examples": len(data), "iters": len(plan), "lr": LR, "epochs": EPOCHS, "batch": TRAIN_BATCH,
                "tokens_trained": EPOCHS * sum(len(d) - o for d, o in data), "lora_b_norm": round(norm, 3),
                "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if DEV == "cuda" else None, "loss": log}
