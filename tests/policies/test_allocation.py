from itertools import product
from random import Random

import pytest

from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyContext
from vbl_policies.common.optimization import completion_curve, knapsack
from vbl_policies.greedy_finish import GreedyFinishPolicy, index
from vbl_policies.greedy_gain import allocate


def test_exact_discrete_solver():
    assert knapsack({"a": {0: 0, 4: 0.7}, "b": {0: 0, 3: 0.5}, "c": {0: 0, 3: 0.5}}, 6) == {
        "a": 0,
        "b": 3,
        "c": 3,
    }
    rng = Random(5)
    for _ in range(100):
        curves = {
            str(i): {0: 0, 1: rng.randrange(-2, 5), 3: rng.randrange(-2, 6)} for i in range(4)
        }
        budget = rng.randrange(13)
        choices = product(*curves.values())

        def key(h, curves=curves):
            return sum(curves[k][v] for k, v in zip(curves, h, strict=True)), -sum(h), h

        target = max((x for x in choices if sum(x) <= budget), key=key)
        assert tuple(knapsack(curves, budget).values()) == target
    for bad in ({1: 1}, {0: 0, 2: float("inf")}, {0: 0, -1: 2}):
        with pytest.raises(ValueError):
            knapsack({"a": bad}, 1)


def test_window_gain():
    curves = {"a": (0, 0.6, 0.55, 0.9), "b": (0, 0.1, 0.3, 0.31)}
    assert allocate(curves, 80, 16) == {"a": 48, "b": 32}
    assert allocate(curves, 64, 16) == {"a": 16, "b": 48}
    curves["b"] = (0, 0.40, 0.50, 0.56)
    assert allocate(curves, 64, 16) == {"a": 48, "b": 16}
    assert allocate(curves, 48, 16) == {"a": 16, "b": 32}
    assert allocate(curves, 39, 16) == {"a": 16, "b": 16}
    assert allocate({"a": (0, 0.2, 0.2)}, 32, 16) == {"a": 16}
    assert allocate(dict.fromkeys("ba", (0, 0.2, 0.3)), 48, 16) == {"b": 32, "a": 16}
    with pytest.raises(ValueError):
        allocate(curves, 31, 16)


def test_conditioning_and_greedy_finish():
    assert completion_curve((0.5, 0.75), 16, 16, 16) == {0: 0, 16: 0.5}
    assert completion_curve((0.5, 0.75), 16, 7, 8) == {0: 0}
    assert completion_curve((1.0, 1.0), 16, 16, 16) == {0: 0}
    with pytest.raises(ValueError):
        completion_curve((0.25,), 16, 0, 32)
    assert index({0: 0, 16: 0.5}, 16, 16)[0] > index({0: 0, 32: 0.75}, 32, 16)[0]


def test_priority_fallback_and_short_grant():
    policy = GreedyFinishPolicy
    with VBLRuntime(FakeBackend()) as rt:
        rt.create_pool(PoolSpec("p", 16))
        for q in ("b", "a"):
            rt.add_query(QuerySpec(q, "p", 16), FakeRequest())
        ctx = PolicyContext(rt.snapshot("p"), (), {}, {})
        choose = policy({"a": (0.8,), "b": (0.1,)}, quantum=4, capacity=1)
        assert choose.decide(ctx).operations == (Grant("a", 4),)
        fallback = policy({"a": (0,), "b": (0,)}, quantum=4, capacity=1).decide(ctx)
        assert fallback.operations == (Grant("b", 4),)
        assert fallback.diagnostics["fallback"]
