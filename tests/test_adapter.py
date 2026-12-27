"""The private notebook must work with no GitHub credentials or source checkout."""
import json
from collections import Counter
from pathlib import Path

from evaluate import split_of
from scripts.build_adapter import manifest


def test_standalone_sources_and_training_manifest(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    expected = manifest()
    cells = json.loads((root/"notebooks/Patram-Adapter.ipynb").read_text(encoding="utf8"))["cells"]
    monkeypatch.chdir(tmp_path)
    namespace = {"Path":Path}
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "adapter", "exec")
            assert "git','clone" not in source and "github.com/" not in source
            if source.startswith(("Path(", "import base64, zlib")):
                exec(source, namespace)
    assert Path("gst_train_val.json").read_text(encoding="utf8") == expected
    for p in ("scripts/adapter_data.py","scripts/tune_decoder.py","benchmarks/cord.py",
              "zse/prompts.py","zse/parsing.py","data_gen/make_invoices.py","data_gen/stress.py"):
        assert Path(p).read_text(encoding="utf8") == (root/p).read_text(encoding="utf-8-sig")
    counts = Counter()
    for row in json.loads(expected):
        counts[split_of(row["spec"]["doc_id"][:8],0)] += len(row["views"])
    assert counts == {"train":328, "cal":112}


def test_frozen_base_receives_no_updates():
    import pytest
    torch = pytest.importorskip("torch")
    from scripts.tune_decoder import LowRank
    base = torch.nn.Linear(5, 3).requires_grad_(False)
    layer = LowRank(base, rank=2)
    x = torch.randn(8,5)
    original = base(x).detach().clone()
    assert torch.equal(layer(x),original)
    opt = torch.optim.AdamW(layer.parameters(),lr=.01)
    layer(x).square().sum().backward()
    assert layer.up.weight.grad.norm() > 0
    opt.step()
    assert torch.equal(base(x),original) and not torch.equal(layer(x),original)

def test_decoder_discovery_and_real_gradient_flow():
    import pytest
    torch = pytest.importorskip("torch")
    from torch import nn
    from scripts.tune_decoder import attach, LowRank

    class Linear4bit(nn.Linear):
        # Stand-in for the class hierarchy only. Real quantization is checked on Kaggle.
        pass

    class Block(nn.Module):
        def __init__(self, projections):
            super().__init__()
            self.self_attn = nn.ModuleDict({k:Linear4bit(8, 8) for k in projections})
            self.mlp = nn.Linear(8,8)
        def forward(self,x):
            y = sum(p(x) for p in self.self_attn.values())
            return x + .1*self.mlp(y)

    for names,count in [(("qkv_proj","o_proj"),1), (("W_pack","out"),1),
                        (("query_key_value","dense"),1), (("q_proj","k_proj","v_proj"),2),
                        (("unfamiliar","out"),2)]:
        model = nn.Module()
        model.vision = nn.ModuleList([nn.Linear(128,128)])
        model.language_model = nn.Module()
        stack = model.language_model.layers = nn.ModuleList([Block(names) for _ in range(10)])
        def run():
            x = torch.ones(1,3,8)
            for block in stack:
                x = block(x)
            return x
        original = run().detach()
        parameters = attach(model)
        assert len(parameters)==2*8*count
        assert all(k.startswith("language_model.layers.") for k in parameters)
        assert all(not p.requires_grad for p in model.vision.parameters())
        assert torch.equal(run(),original)
        opt = torch.optim.AdamW(parameters.values(),lr=.001)
        run().square().mean().backward()
        assert all(p.grad is not None for p in parameters.values())
        opt.step()
        assert not torch.equal(run(),original)
        for layer in model.modules():
            if isinstance(layer, LowRank):
                layer.enabled = False
        assert torch.equal(run(),original)
