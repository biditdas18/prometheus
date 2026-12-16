import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


def test_chunked_loss_matches_transformers_loss_and_gradients():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from prometheus.backend_torch import completion_loss
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2)).float()
    x = torch.randint(0, 97, (3, 20))
    lens = torch.tensor([20, 13, 9])
    mask = (torch.arange(20)[None] < lens[:, None]).long()
    y = torch.where((torch.arange(20)[None] >= 5) & mask.bool(), x, -100)
    grads = []
    for f in (lambda: m(input_ids=x, attention_mask=mask, labels=y).loss, lambda: completion_loss(m, x, mask, y, chunk=7)):
        m.zero_grad()
        loss = f()
        loss.backward()
        grads.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters()])))
    assert abs(grads[0][0] - grads[1][0]) < 1e-5
    assert torch.allclose(grads[0][1], grads[1][1], atol=1e-5)
