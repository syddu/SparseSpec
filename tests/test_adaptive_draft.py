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
        # while the direct step is not measured, every verification reads the context at the cost
        # measured for default_k drafts
        verification = step(k + 1, ctx) if c["plain_measured"] else (k + 1) * m["q"] + ctx * (m["kv"] + (default_k + 1) * m["qkv"])
        time = share * passes + k * step(1, min(ctx, max(min_budget, ratio * ctx))) + verification
        options[k] = time / sum(a ** j for j in range(k + 1))
    return min(options, key=lambda k: (options[k], k))


def test_shared_term_costs_match_the_rule_written_out():
    rnd = random.Random(7)
    for measured in (True, False):
        cost = dict(MODEL, plain_measured=measured)
        chosen = set()
        for _ in range(4000):
            plain = rnd.random() < 0.7
            # explore_rate=0: the choice by cost alone (the direct steps taken to measure their cost
            # are tested further down)
            c = ad.Controller(8, k_min=2, plain=plain, cost=cost, min_budget=192, budget_ratio=0.05, explore_rate=0)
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
                c = ad.Controller(8, plain=True, cost=dict(MODEL, plain_measured=measured), explore_rate=0)
                c.run_accepted, c.run_rejected = 930.0, 70.0
                picks.append(c.choose(r, n, ctx))
            assert not (picks[1] == 0 and picks[0] != 0)
    # alone on the GPU with a long context, a measured direct step wins
    c = ad.Controller(8, plain=True, cost=MODEL)
    c.run_accepted, c.run_rejected = 930.0, 70.0
    assert c.choose(r, 1, 4000) == 0


def drive(c, n, passes, ctx=3000):
    """A plain model of the engine loop: n requests, each at a round boundary after k + 2 forward
    passes of a round of k drafts (k + 1 alone) and after 1 pass of a direct step. Returns the
    number of direct steps taken in each pass."""
    reqs = [Req(i) for i in range(n)]
    for r in reqs:
        r.grass_acc, r.grass_rej = 93.0, 7.0
    c.run_accepted, c.run_rejected = 930.0, 70.0
    due = [i % 8 for i in range(n)]          # requests start their rounds spread over the passes
    direct = []
    for t in range(passes):
        d = 0
        for i, r in enumerate(reqs):
            if due[i] > t:
                continue
            k = c.choose(r, n, ctx)
            d += k == 0
            due[i] = t + (1 if k == 0 else k + (1 if n == 1 else 2))
        direct.append(d)
    return direct


@pytest.mark.parametrize("n", [1, 8, 16, 64, 128])
def test_unmeasured_direct_step_is_measured_at_a_bounded_rate(n):
    cost = dict(MODEL, plain_measured=False)
    c = ad.Controller(8, plain=True, cost=cost, explore_target=600)
    quiet = ad.Controller(8, plain=True, cost=cost, explore_rate=0)
    wanted = sum(drive(quiet, n, 3000))      # direct steps the costs alone ask for (none while unmeasured)
    assert wanted == 0
    direct = drive(c, n, 3000)
    assert c.explored == 600 and c.explore_left == 0
    assert sum(direct) == 600                # exactly the target, then no more
    last = max(t for t, d in enumerate(direct) if d)
    # about half a direct step per forward pass while it lasts: 600 steps take about 1,200 passes
    assert 900 <= last <= 1500, last
    assert max(direct) <= 3                  # spread out, never the whole batch at once
    assert c.chosen[0] == 600


def test_measuring_steps_where_the_costs_ask_for_direct_steps_anyway():
    # With 2 requests and a long context the direct step wins even at its upper bound, so the run
    # contains direct steps without any help; the steps taken on purpose stay within their target.
    cost = dict(MODEL, plain_measured=False)
    c = ad.Controller(8, plain=True, cost=cost, explore_target=600)
    direct = drive(c, 2, 3000)
    assert c.explored <= 600 and sum(direct) >= 600


def test_no_direct_steps_on_purpose_when_not_needed_or_not_allowed():
    for kwargs, cost in (
        (dict(plain=True), dict(MODEL, plain_measured=True)),          # already measured
        (dict(plain=False), dict(MODEL, plain_measured=False)),        # direct decoding not allowed
        (dict(plain=True), COST),                                      # costs in the old layout
        (dict(plain=True), dict(MODEL, plain_measured=False, check={"direct_steps": 4000})),  # the file has them
    ):
        c = ad.Controller(8, cost=cost, **kwargs)
        drive(c, 64, 400)
        assert c.explored == 0, (kwargs, cost.get("plain_measured"))
    # the steps a cost file already contains count towards the target
    c = ad.Controller(8, plain=True, cost=dict(MODEL, plain_measured=False, check={"direct_steps": 3900}))
    drive(c, 8, 2000)
    assert c.explored == 100
    # without any cost file nothing is known: draft 6 as S3R, no direct steps
    c = ad.Controller(8, plain=True, cost=None)
    assert sum(drive(c, 8, 400)) == 0 and c.chosen[6] > 0 and sum(c.chosen) == c.chosen[6]


def test_after_the_measuring_steps_the_choice_is_the_one_by_cost():
    cost = dict(MODEL, plain_measured=False)
    c = ad.Controller(8, plain=True, cost=cost, explore_target=50)
    drive(c, 8, 600)
    assert c.explore_left == 0
    quiet = ad.Controller(8, plain=True, cost=cost, explore_rate=0)
    quiet.run_accepted, quiet.run_rejected = c.run_accepted, c.run_rejected
    rnd = random.Random(3)
    for _ in range(500):
        r = Req()
        r.grass_acc, r.grass_rej = rnd.uniform(0, 400), rnd.uniform(0.01, 40)
        n, ctx = rnd.choice([1, 2, 8, 64]), rnd.choice([150, 2000, 8000])
        assert c.choose(r, n, ctx) == quiet.choose(r, n, ctx)


def test_parse_explore_settings():
    assert ad.parse("2-8+plain,explore_rate=0.25,explore_target=1000", 8) == dict(
        k_min=2, k_max=8, plain=True, explore_rate=0.25, explore_target=1000)


def test_unmeasured_costs_do_not_depend_on_how_the_read_cost_is_split():
    # A run of plain S3R fixes kv + 7 * qkv but not kv and qkv. Three fits that agree on the sum must
    # give the same choices while the direct step is not measured.
    rnd = random.Random(11)
    fits = [dict(model=dict(MODEL["model"], kv=kv, qkv=(2.55e-7 - kv) / 7), plain_measured=False)
            for kv in (0.0, 1.5e-7, 2.55e-7)]
    for _ in range(300):
        acc, rej = rnd.uniform(0, 400), rnd.uniform(0.01, 40)
        n, ctx = rnd.choice([1, 2, 8, 64, 128]), rnd.choice([600, 2000, 5000, 8000])
        picks = set()
        for cost in fits:
            c = ad.Controller(8, plain=False, cost=cost, min_budget=0, budget_ratio=0.0)   # no sparse read: only the full reads differ
            r = Req()
            r.grass_acc, r.grass_rej = acc, rej
            c.run_accepted, c.run_rejected = 10 * acc, 10 * rej
            picks.add(c.choose(r, n, ctx))
        assert len(picks) == 1
