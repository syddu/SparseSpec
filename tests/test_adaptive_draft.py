"""Tests of serve/scheduler/adaptive_draft.py (no engine needed).

Run with ``python -m pytest tests/test_adaptive_draft.py``.
"""
import importlib.util
import math
import random
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "adaptive_draft", Path(__file__).resolve().parents[1] / "serve/scheduler/adaptive_draft.py"
)
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)

COST = {  # seconds, the L40S fit of the GRASS project (any positive numbers would do)
    "coef": {"forwards": 6.127e-3, "n_draft": 4.80e-5, "n_verify": 2.49e-5, "kv_draft": 1.194e-7, "kv_verify": 2.279e-7},
    "plain": {"n_normal": 1.213e-5, "kv_normal": 1.571e-7},
}


class Req:
    def __init__(self, request_id=0):
        self.request_id = request_id
        self.grass_acc = 0.0
        self.grass_rej = 0.0


def reference(c, plain, k_min, k_max, a, n, ctx, min_budget=192, ratio=0.05):
    """The rule written out directly, as in the module's description."""
    f = c["coef"]
    p = c.get("plain") or {"n_normal": f["n_verify"], "kv_normal": f["kv_verify"]}
    share = f["forwards"] / n
    options = {}
    if plain:
        options[0] = share + p["n_normal"] + p["kv_normal"] * ctx
    for k in range(k_min, k_max + 1):
        passes = k + 1 if n == 1 else k + 2
        time = share * passes + k * (f["n_draft"] + f["kv_draft"] * max(min_budget, ratio * ctx)) + f["n_verify"] + f["kv_verify"] * ctx
        options[k] = time / sum(a ** j for j in range(k + 1))
    return min(options, key=lambda k: (options[k], k))


def test_parse():
    assert ad.parse("", 8) is None
    assert ad.parse("2-8", 8) == dict(k_min=2, k_max=8, plain=False)
    assert ad.parse("2-8+plain", 8) == dict(k_min=2, k_max=8, plain=True)
    assert ad.parse("2-6+plain,half_life=16,weight=8,default_k=4", 8) == dict(
        k_min=2, k_max=6, plain=True, half_life=16.0, weight=8.0, default_k=4)
    assert ad.parse("2-8+plain,force=0/6/3", 8)["force"] == [0, 6, 3]
    for bad in ("2-9", "0-8", "5-4", "2-8,force=0/6", "2-8,force=9", "2-8,speed=3"):
        with pytest.raises(ValueError):
            ad.parse(bad, 8)


def test_without_cost_or_evidence_the_engine_default_is_kept():
    r = Req()
    c = ad.Controller(8, plain=True, cost=None)
    c.observe(r, 6, 3)
    assert c.choose(r, 4, 3000) == 6          # no cost file: draft 6 whatever was seen
    c = ad.Controller(8, plain=True, cost=COST, min_budget=192)
    assert c.acceptance(r) is None
    assert c.choose(Req(), 1, 3000) == 6      # cost known, but no round finished on this GPU yet
    assert ad.Controller(4, cost=COST).choose(Req(), 8, 100) == 4   # default never above the engine's stride


def test_estimate_follows_the_description():
    c = ad.Controller(8, cost=COST, half_life=32, weight=32)
    r, other = Req(), Req()
    c.observe(other, 6, 6)       # another request: 6 accepted, no rejection
    c.observe(other, 6, 2)       # 2 accepted, then a rejection
    assert (c.run_accepted, c.run_rejected) == (8, 1)
    average = 8 / 9
    assert c.acceptance(r) == pytest.approx(average)          # no history: the run's average
    c.observe(r, 8, 8)
    c.observe(r, 8, 5)
    d = 0.5 ** (1 / 32)
    acc, rej = d * 8 + 5, d * 0 + 1
    assert (r.grass_acc, r.grass_rej) == (pytest.approx(acc), pytest.approx(rej))
    average = 21 / 23
    assert c.acceptance(r) == pytest.approx((acc + 32 * average) / (acc + rej + 32))
    # half-life: after 32 further rounds an old round counts half
    r2 = Req()
    c.observe(r2, 6, 6)
    for _ in range(32):
        c.observe(r2, 6, 0)
    assert r2.grass_acc == pytest.approx(3.0)


@pytest.mark.parametrize("plain,with_plain_cost", [(False, True), (True, True), (True, False)])
def test_choice_is_the_cheapest_time_per_token(plain, with_plain_cost):
    cost = COST if with_plain_cost else {"coef": COST["coef"]}
    rng = random.Random(1)
    seen = set()
    for _ in range(4000):
        c = ad.Controller(8, k_min=2, k_max=8, plain=plain, cost=cost, min_budget=192)
        r = Req()
        # give the run and the request some history
        c.run_accepted, c.run_rejected = rng.randint(1, 5000), rng.randint(1, 600)
        r.grass_acc, r.grass_rej = rng.uniform(0, 150), rng.uniform(0, 30)
        n, ctx = rng.choice([1, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128]), rng.randint(50, 9000)
        a = c.acceptance(r)
        k = c.choose(r, n, ctx)
        assert k == reference(cost, plain, 2, 8, a, n, ctx), (a, n, ctx)
        seen.add(k)
    assert (0 in seen) == plain and len(seen) >= 4


def test_direct_decoding_is_chosen_where_the_measurements_say_so():
    """L40S grid (GRASS project): direct decoding was as fast or faster at up to about 8 requests per
    GPU, speculation clearly faster at 32. With typical acceptance the rule agrees at the ends."""
    c = ad.Controller(8, plain=True, cost=COST, min_budget=192)
    c.run_accepted, c.run_rejected = 9300, 700     # a = 0.93
    assert c.choose(Req(), 1, 4000) == 0
    assert c.choose(Req(), 2, 4000) == 0
    assert c.choose(Req(), 32, 4000) >= 6
    assert c.choose(Req(), 128, 4000) == 8
    # without a measured direct step the bound makes direct decoding rarer, never more frequent
    b = ad.Controller(8, plain=True, cost={"coef": COST["coef"]}, min_budget=192)
    b.run_accepted, b.run_rejected = 9300, 700
    for n in (1, 2, 3, 4, 6, 8, 16):
        for ctx in (300, 1000, 4000, 8000):
            if b.choose(Req(), n, ctx) == 0:
                assert c.choose(Req(), n, ctx) == 0


def test_force_cycles_through_the_list():
    c = ad.Controller(8, plain=True, cost=None, force=[0, 6, 3])
    r0, r1 = Req(0), Req(1)
    assert [c.choose(r0, 4, 100) for _ in range(5)] == [0, 6, 3, 0, 6]
    assert [c.choose(r1, 4, 100) for _ in range(4)] == [6, 3, 0, 6]
    assert c.chosen[0] == 3 and c.chosen[6] == 4 and c.chosen[3] == 2


def test_from_env(tmp_path):
    import json
    assert ad.from_env(8, environ={}) is None
    path = tmp_path / "cost.json"
    path.write_text(json.dumps(COST))
    c = ad.from_env(8, min_budget=192, environ={"GRASS_ADAPTIVE_DRAFT": "2-8+plain", "GRASS_ADAPTIVE_COST": str(path)})
    assert c.plain and c.k_min == 2 and c.k_max == 8 and c.fixed == COST["coef"]["forwards"] and c.min_budget == 192
    assert ad.from_env(8, environ={"GRASS_ADAPTIVE_DRAFT": "2-8"}).cost is None


MODEL = {  # the shared-term costs (fit_live_cost.py), seconds; an L40S fit of the GRASS project
    "model": {"forwards": 6.0e-3, "q": 2.7e-5, "kv": 1.5e-7, "qkv": 1.5e-8},
    "plain_measured": True,
}


def reference_model(c, plain, k_min, k_max, a, n, ctx, default_k=6, min_budget=192, ratio=0.05):
    """The rule with shared-term costs, written out directly."""
    m = c["model"]
    share = m["forwards"] / n
    step = lambda q, kv: q * m["q"] + kv * (m["kv"] + q * m["qkv"])
    options = {}
    if plain:
        options[0] = share + (step(1, ctx) if c["plain_measured"] else m["q"] + ctx * (m["kv"] + (default_k + 1) * m["qkv"]))
    for k in range(k_min, k_max + 1):
        passes = k + 1 if n == 1 else k + 2
        time = share * passes + k * step(1, min(ctx, max(min_budget, ratio * ctx))) + step(k + 1, ctx)
        options[k] = time / sum(a ** j for j in range(k + 1))
    return min(options, key=lambda k: (options[k], k))


def test_shared_term_costs_match_the_rule_written_out():
    rnd = random.Random(7)
    for measured in (True, False):
        cost = dict(MODEL, plain_measured=measured)
        chosen = set()
        for _ in range(4000):
            plain = rnd.random() < 0.7
            c = ad.Controller(8, k_min=2, plain=plain, cost=cost, min_budget=192, budget_ratio=0.05)
            r = Req()
            acc, rej = rnd.uniform(0, 400), rnd.uniform(0.01, 40)
            r.grass_acc, r.grass_rej = acc, rej
            c.run_accepted, c.run_rejected = 10 * acc, 10 * rej
            a = c.acceptance(r)
            n, ctx = rnd.choice([1, 2, 3, 4, 6, 8, 16, 64, 128]), rnd.choice([50, 150, 600, 2000, 5000, 8000])
            k = c.choose(r, n, ctx)
            assert k == reference_model(cost, plain, 2, 8, a, n, ctx)
            chosen.add(k)
        assert len(chosen) >= 4


def test_unmeasured_direct_step_is_never_cheaper_than_a_measured_one():
    r = Req()
    r.grass_acc, r.grass_rej = 93.0, 7.0
    for n in (1, 2, 4, 8, 32):
        for ctx in (200, 2000, 8000):
            picks = []
            for measured in (True, False):
                c = ad.Controller(8, plain=True, cost=dict(MODEL, plain_measured=measured))
                c.run_accepted, c.run_rejected = 930.0, 70.0
                picks.append(c.choose(r, n, ctx))
            assert not (picks[1] == 0 and picks[0] != 0)
    # alone on the GPU with a long context, a measured direct step wins
    c = ad.Controller(8, plain=True, cost=MODEL)
    c.run_accepted, c.run_rejected = 930.0, 70.0
    assert c.choose(r, 1, 4000) == 0
