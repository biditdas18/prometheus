# External anchor subsets

Fixed subsets of two public test splits, used only as a pre and post check. They are never trained on and never used for curriculum, acceptance or rollback.

| File | Source | Licence | Selection |
|---|---|---|---|
| `gsm8k.jsonl` | `openai/gsm8k`, config `main`, test split (1,319 items) | MIT | 200 items, `random.Random("prometheus/anchor/gsm8k").sample` over the first 500 rows |
| `mbpp.jsonl` | `google-research-datasets/mbpp`, config `full`, test split (500 items) | CC BY 4.0 | shuffled with `random.Random("prometheus/anchor/mbpp")`; the first 200 whose reference solution passes the harness in `prometheus/anchors.py` |

Built on December 22, 2026 by `prometheus.anchors.build` from rows fetched with the Hugging Face datasets-server API. Runs read the first N items of each file.
