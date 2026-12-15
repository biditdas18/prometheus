import pytest
from prometheus import ledger
from prometheus.pilot import bootstrap, select


def test_chain_detects_edits(tmp_path):
    p = tmp_path / "l.jsonl"
    for i in range(3):
        ledger.append(p, "e", i=i, cells={1: 0.5})
    ledger.verify(p)
    lines = p.read_text().splitlines()
    for bad in ([lines[0].replace('"i": 0', '"i": 9'), *lines[1:]], [lines[0], lines[2]], [lines[1], lines[0], lines[2]]):
        p.write_text("\n".join(bad) + "\n")
        with pytest.raises(ValueError):
            ledger.verify(p)


def test_select_and_bootstrap():
    row = lambda i, ok, t, tr=False: {"id": i, "ok": ok, "fmt": True, "truncated": tr, "text": t}
    kept = select([row("a", True, "x  y"), row("a", True, "x y"), row("a", False, "z"), row("b", True, "q", True), row("c", True, "1"), row("c", True, "2"), row("c", True, "3")])
    assert sorted(r["id"] for r in kept) == ["a", "c", "c"]
    m, lo, hi = bootstrap([1, 0, 0, -1, 1] * 40)
    assert lo < m < hi and m == 0.2
