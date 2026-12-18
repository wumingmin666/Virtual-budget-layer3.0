from types import SimpleNamespace

import pytest

from vbl_policies.greedy_gain.policy import GreedyGainPolicy
from vbl_policies.knapsack_finish.policy import allocate
from vbl_policies.live_finish.policy import LiveFinishPolicy


def test_candidates_on_trained_grid():
    model = SimpleNamespace(interval=16, cap=64)
    factory = LiveFinishPolicy(model, quantum=16, allocation_step=32)
    assert factory.quantum == 16 and factory.allocation_step == 32
    with pytest.raises(ValueError, match="grid"):
        LiveFinishPolicy(model, allocation_step=24)
    with pytest.raises(ValueError, match="legacy"):
        GreedyGainPolicy(model, window=16, allocation_step=32)
    batch = SimpleNamespace(budget=49, members=[SimpleNamespace(query_id="A", hard_cap=64)])
    assert allocate(batch, [(0.2, 0.3, 0.6, 0.9)], 16, 32) == {"A": 32}


@pytest.mark.parametrize("cap,interval", [(512, 16), (2048, 32)])
@pytest.mark.parametrize(
    "method",
    ["greedy_finish", "knapsack_finish", "greedy_gain", "live_finish", "live_gain", "live_correct"],
)
def test_grid_head_roundtrip(method, cap, interval, tmp_path):
    from importlib import import_module

    torch = pytest.importorskip("torch")
    head = import_module(f"vbl_policies.{method}.predictor.model").head
    windows = cap // interval
    size = {"live_finish": windows, "live_correct": 2 * windows + 1}.get(method, windows + 1)

    def build():
        if method.startswith("live"):
            return head(8, windows, 4, 0.0)
        return head("mlp", 8, size, hidden_dim=4, dropout=0.0)

    net = build()
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    x = torch.ones((3, 8))
    logits = net(x)
    assert logits.shape == (3, size)
    logits.square().mean().backward()
    opt.step()
    path = tmp_path / "head.pt"
    torch.save(net.state_dict(), path)
    other = build()
    other.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(net(x), other(x))
