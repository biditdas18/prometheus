"""MLX backend for Apple silicon: batched sampling and LoRA training from the frozen base."""
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from .backend_common import EPOCHS, LR, MAX_NEW, RANK, SCALE, TRAIN_BATCH, batches, encode_pairs, lr_at

ADAPTER_FILE = "adapters.safetensors"


def describe():
    return {"backend": "mlx", "device": mx.device_info()["device_name"], "dtype": "as released (bfloat16)", "mlx": mx.__version__}


def free():
    mx.clear_cache()


class Model:
    def __init__(self, repo, adapter=None):
        self.adapter = adapter
        self.model, self.tok = load(repo, adapter_path=str(adapter) if adapter else None)

    def _ids(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True, return_dict=False)

    def generate(self, problems, temp=0.0, seed=0, batch=64, guard=lambda: None):
        """One completion per problem. Returns texts, truncation flags and usage."""
        mx.random.seed(seed)
        self.model.eval()
        order = sorted(range(len(problems)), key=lambda i: problems[i].skill)
        texts, trunc, n_out, n_in, t0 = [None] * len(problems), [False] * len(problems), 0, 0, time.time()
        for s in range(0, len(order), 4 * batch):
            guard()
            idx = order[s:s + 4 * batch]
            prompts = [self._ids(problems[i].prompt) for i in idx]
            caps = [MAX_NEW[problems[i].skill] for i in idx]
            r = batch_generate(self.model, self.tok, prompts, max_tokens=caps, return_token_ids=True,
                               sampler=make_sampler(temp=temp), completion_batch_size=batch)
            for i, text, ids, cap in zip(idx, r.texts, r.token_ids, caps):
                texts[i], trunc[i] = text, len(ids) >= cap
                n_out += len(ids)
            n_in += sum(map(len, prompts))
            mx.clear_cache()
        dt = time.time() - t0
        return texts, trunc, {"seconds": round(dt, 1), "tokens_in": n_in, "tokens_out": n_out, "out_tok_per_s": round(n_out / dt, 1)}

    def train(self, pairs, out_dir, seed=0, guard=lambda: None):
        assert self.adapter is None, "train() must start from the base model"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mx.random.seed(seed)
        self.model.freeze()
        cfg = {"fine_tune_type": "lora", "num_layers": len(self.model.layers), "lora_parameters": {"rank": RANK, "scale": SCALE, "dropout": 0.0}}
        linear_to_lora_layers(self.model, cfg["num_layers"], cfg["lora_parameters"])
        data = encode_pairs(self._ids, self.tok, pairs)
        plan = batches([len(d) for d, _ in data], seed)
        opt = optim.AdamW(learning_rate=LR, weight_decay=0.01, bias_correction=True)  # off by default in MLX, on in PyTorch

        def loss_fn(model, x, y, mask):
            return (nn.losses.cross_entropy(model(x).astype(mx.float32), y) * mask).sum() / mask.sum()

        vg = nn.value_and_grad(self.model, loss_fn)
        state = [self.model.state, opt.state, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, y, mask):
            loss, grad = vg(self.model, x, y, mask)
            opt.update(self.model, grad)
            return loss, mx.sqrt(sum((g.astype(mx.float32) ** 2).sum() for _, g in tree_flatten(grad)))

        block = type(self.model.layers[0])
        plain = block.__call__
        grad_checkpoint(self.model.layers[0])  # patches the class, so undo it afterwards
        log, t0 = [], time.time()
        try:
            self.model.train()
            for it, idx in enumerate(plan):
                guard()
                width = 1 + 32 * math.ceil((max(len(data[i][0]) for i in idx) - 1) / 32)  # few shapes, few recompiles
                rows = [data[i][0] + [0] * (width - len(data[i][0])) for i in idx]
                mask = [[float(data[i][1] <= j + 1 < len(data[i][0])) for j in range(width - 1)] for i in idx]
                ids = mx.array(rows)
                opt.learning_rate = lr_at(it, len(plan))
                loss, gnorm = step(ids[:, :-1], ids[:, 1:], mx.array(mask))
                mx.eval(state, loss, gnorm)
                if mx.get_cache_memory() > 2e9:
                    mx.clear_cache()
                if it % max(1, len(plan) // 20) == 0 or it == len(plan) - 1:
                    if not math.isfinite(loss.item()):
                        raise RuntimeError(f"non-finite loss at step {it}")
                    log.append({"iteration": it + 1, "train_loss": round(loss.item(), 4), "grad_norm": round(gnorm.item(), 4)})
        finally:
            block.__call__ = plain
        weights = dict(tree_flatten(self.model.trainable_parameters()))
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg))
        mx.save_safetensors(str(out_dir / ADAPTER_FILE), weights)
        norm = math.sqrt(sum(float((v.astype(mx.float32) ** 2).sum()) for k, v in weights.items() if "lora_b" in k))
        return {"seconds": round(time.time() - t0, 1), "examples": len(data), "iters": len(plan), "lr": LR, "epochs": EPOCHS, "batch": TRAIN_BATCH,
                "tokens_trained": EPOCHS * sum(len(d) - o for d, o in data), "lora_b_norm": round(norm, 3),
                "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 1), "loss": log}
