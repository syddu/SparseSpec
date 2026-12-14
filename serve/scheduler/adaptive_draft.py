"""GRASS: adaptive draft length, one draft length per request and round (``GRASS_ADAPTIVE_DRAFT``).

A round of a request is k draft steps, one verification and one waiting step. At the start of each
round the controller picks the k with the lowest expected GPU time per generated token:

    time(k)   = fixed / n * passes(k) + k * draft_step(ctx) + verification(ctx)
    tokens(k) = 1 + a + a^2 + ... + a^k
    k         = argmin time(k) / tokens(k)

* ``fixed`` is the part of a forward pass that does not depend on the requests in it. All ``n``
  running requests share a pass, so one request is charged ``fixed / n`` of each pass it takes part in.
  ``passes(k)`` is k + 2 (k drafts, verification, waiting step); a request alone on the GPU waits
  without a forward pass, so k + 1.
* ``draft_step`` and ``verification`` grow with the context ``ctx`` of the request (the draft reads a
  sparse part of it, the verification all of it).
* ``a`` is the chance that one drafted token is accepted. It is estimated per request from that
  request's own rounds, where older rounds count less (half-life ``half_life`` rounds):

      accepted <- decay * accepted + (drafted tokens accepted in the round)
      rejected <- decay * rejected + (1 if the round ended with a rejection else 0)
      a         = (accepted + weight * average) / (accepted + rejected + weight)

  ``average`` is the same ratio over all rounds finished so far on this GPU in this run, without
  decay. It stands in for ``weight`` guesses of a request that has no history yet.
* k = 0 means direct decoding for one step: one token, one pass, full attention, no draft. It is a
  candidate only with ``+plain`` in the setting. A direct step tells nothing about acceptance, so the
  estimate of the request stays as it is.

Nothing is supplied from outside the run except the cost of the engine's own steps
(``GRASS_ADAPTIVE_COST``, a file fitted from the timings of an earlier run on the same GPU). While
there is no cost file, or no round has finished on this GPU yet, every round drafts ``default_k``
tokens, which is what the engine does without this module.

A cost file with a ``model`` entry gives the step costs in three terms that every kind of step
shares: per query token, per KV token read, and per KV token read times query tokens. The
verification of k drafts has k + 1 query tokens over the whole context, a direct step one. While
no earlier run contained direct steps (``plain_measured`` false) the read of the context costs the
same in every verification and in a direct step, namely what it costs in a verification of
``default_k`` drafts: that is what a run of plain S3R measures, and it keeps the engine drafting.

Learning the cost of a direct step. The timings of a run that only drafts do not tell what a direct
step costs. So while that cost is not measured and direct decoding is allowed (``+plain``), the
controller takes direct steps on purpose: about ``explore_rate`` of them per forward pass on this
GPU (0.5), spread over whichever requests reach a round boundary, until ``explore_target`` direct
steps (4,000) were taken since the last cost fit. The fit after the run (fit_live_cost.py) then
contains them, and the next run uses the measured cost and takes no more such steps. 4,000 steps
are under 1% of the tokens of a rollout share.

Only ``json``, ``math`` and ``os`` are imported, so the controller is tested without the engine.
"""

import json
import math
import os


class Controller:
    def __init__(self, spec_stride, k_min=2, k_max=None, plain=False, half_life=32.0, weight=32.0,
                 default_k=6, cost=None, min_budget=128, budget_ratio=0.05, force=None,
                 explore_rate=0.5, explore_target=4000):
        k_max = spec_stride if k_max is None else k_max
        if not 1 <= k_min <= k_max <= spec_stride:
            raise ValueError(f"adaptive draft length: need 1 <= {k_min} <= {k_max} <= spec_stride ({spec_stride})")
        self.spec_stride = spec_stride
        self.k_min, self.k_max, self.plain = int(k_min), int(k_max), bool(plain)
        self.decay = 0.5 ** (1.0 / half_life)
        self.weight = float(weight)
        self.default_k = min(max(int(default_k), self.k_min), self.k_max)
        self.min_budget, self.budget_ratio = float(min_budget), float(budget_ratio)
        self.cost = None
        self.model = None
        if cost is not None and cost.get("model"):
            # Costs in terms shared by every kind of step (fit_live_cost.py): a step of one request
            # with q query tokens that reads kv KV tokens costs  q * c_q + kv * (c_kv + q * c_qkv).
            m = cost["model"]
            self.fixed = float(m["forwards"])
            self.model = (float(m["q"]), float(m["kv"]), float(m["qkv"]))
            # False while no run with direct steps has been timed: the direct step is then costed
            # like the read of a verification of default_k drafts (an upper bound), so the engine
            # stays with drafting, as S3R does, until the direct step has been measured.
            self.plain_measured = bool(cost.get("plain_measured", False))
            self.cost = cost
        elif cost is not None:
            c, p = cost["coef"], cost.get("plain")
            self.fixed = float(c["forwards"])
            self.d0, self.d1 = float(c["n_draft"]), float(c["kv_draft"])
            self.v0, self.v1 = float(c["n_verify"]), float(c["kv_verify"])
            # Without a measured direct step its cost is taken as that of a verification, which is the
            # same kind of pass with more query tokens: an upper bound, so direct decoding is chosen
            # less often than it could be, never more.
            self.p0, self.p1 = (float(p["n_normal"]), float(p["kv_normal"])) if p else (self.v0, self.v1)
            self.cost = cost
        # Direct steps taken on purpose while their cost is not measured (see the module text):
        # explore_rate per forward pass, until explore_target were taken, counting those the cost
        # file already saw (its "check": "direct_steps").
        self.explore_rate, self.explore_target = float(explore_rate), int(explore_target)
        known = int(((cost or {}).get("check") or {}).get("direct_steps", 0))
        self.explore_left = 0
        if self.plain and self.model is not None and not self.plain_measured and self.explore_rate > 0:
            self.explore_left = max(0, self.explore_target - known)
        self.explore_credit = 0.0
        self.explored = 0
        # test only: a fixed list of choices, taken in turn by each request ("0,6,0,3")
        self.force = list(force) if force else None
        # all rounds of this run on this GPU
        self.run_accepted = 0
        self.run_rejected = 0
        # what was chosen, for the run's summary: index k (0 = direct step)
        self.chosen = [0] * (spec_stride + 1)

    def observe(self, request, drafted, accepted):
        """A verified round of ``request``: ``accepted`` of ``drafted`` draft tokens were kept."""
        rejected = 1 if accepted < drafted else 0
        request.grass_acc = self.decay * request.grass_acc + accepted
        request.grass_rej = self.decay * request.grass_rej + rejected
        self.run_accepted += accepted
        self.run_rejected += rejected

    def acceptance(self, request):
        """The estimate ``a`` of ``request``, or None while no round has finished on this GPU."""
        seen = self.run_accepted + self.run_rejected
        if seen <= 0:
            return None
        average = self.run_accepted / seen
        return (request.grass_acc + self.weight * average) / (request.grass_acc + request.grass_rej + self.weight)

    def choose(self, request, n_active, ctx):
        """Draft length of the round ``request`` is about to start; 0 = one step of direct decoding."""
        k = self._choose(request, n_active, ctx)
        self.chosen[k] += 1
        return k

    def _choose(self, request, n_active, ctx):
        if self.force is not None:
            i = request.grass_force_pos = getattr(request, "grass_force_pos", -1) + 1
            return self.force[(i + getattr(request, "request_id", 0)) % len(self.force)]
        a = self.acceptance(request) if self.cost is not None else None
        if a is None:
            return self.default_k
        if self.explore_left > 0:
            # A request reaches a round boundary once per round: every default_k + 2 passes when
            # it drafts, every pass after a direct step. With n requests that is the share of a
            # forward pass this call stands for.
            passes = 1 if getattr(request, "grass_explored_last", False) else self.default_k + 2
            self.explore_credit = min(self.explore_credit + self.explore_rate * passes / max(n_active, 1), 2.0)
            request.grass_explored_last = self.explore_credit >= 1.0
            if request.grass_explored_last:
                self.explore_credit -= 1.0
                self.explore_left -= 1
                self.explored += 1
                return 0
        alone = n_active <= 1
        share = self.fixed / max(n_active, 1)
        if self.model is not None:
            cq, ckv, cqkv = self.model
            sparse = min(ctx, max(self.min_budget, self.budget_ratio * ctx))
            draft_step = cq + (ckv + cqkv) * sparse
            # Timings of rounds that all draft default_k tokens give the cost of reading the
            # context in such a verification, but not how it splits into the part per KV token
            # and the part per KV token and query token. Until a run with direct steps has
            # settled that (plain_measured), every full read of the context is costed like that
            # verification: the same for every draft length, and an upper bound for a direct step.
            full_read = None if self.plain_measured else ckv + (self.default_k + 1) * cqkv
            plain_step = cq + (ckv + cqkv if full_read is None else full_read) * ctx
        else:
            cq = cqkv = 0.0
            draft_step = self.d0 + self.d1 * max(self.min_budget, self.budget_ratio * ctx)
            plain_step = self.p0 + self.p1 * ctx
        best_k, best = -1, math.inf
        if self.plain:
            best_k, best = 0, share + plain_step
        tokens, p = 1.0, 1.0
        for k in range(1, self.k_max + 1):
            p *= a
            tokens += p
            if k < self.k_min:
                continue
            if self.model is not None:
                verification = (k + 1) * cq + (ckv + (k + 1) * cqkv if full_read is None else full_read) * ctx
            else:
                verification = self.v0 + self.v1 * ctx
            t = (share * (k + 1 if alone else k + 2) + k * draft_step + verification) / tokens
            if t < best:
                best_k, best = k, t
        return best_k


def parse(text, spec_stride):
    """``"2-8"`` or ``"2-8+plain"``, optionally followed by ``,name=value`` settings (half_life, weight,
    default_k, explore_rate, explore_target, force=0/6/0/3). Returns keyword arguments for ``Controller``, or None for an empty text."""
    text = (text or "").strip()
    if not text:
        return None
    parts = [x.strip() for x in text.split(",")]
    rng, plain = parts[0], False
    if rng.endswith("+plain"):
        rng, plain = rng[: -len("+plain")], True
    lo, hi = (int(x) for x in rng.split("-"))
    out = dict(k_min=lo, k_max=hi, plain=plain)
    for part in parts[1:]:
        name, value = part.split("=")
        if name in ("half_life", "weight", "explore_rate"):
            out[name] = float(value)
        elif name == "explore_target":
            out[name] = int(value)
        elif name == "default_k":
            out[name] = int(value)
        elif name == "force":
            out[name] = [int(x) for x in value.split("/")]
            if any(k != 0 and not lo <= k <= hi for k in out[name]) or (0 in out[name] and not plain):
                raise ValueError(f"GRASS_ADAPTIVE_DRAFT force={value}: choices must be within {rng}{'+plain' if plain else ''}")
        else:
            raise ValueError(f"GRASS_ADAPTIVE_DRAFT: unknown setting {name!r}")
    if not 1 <= lo <= hi <= spec_stride:
        raise ValueError(f"GRASS_ADAPTIVE_DRAFT {text!r}: need 1 <= min <= max <= spec_stride ({spec_stride})")
    return out


def from_env(spec_stride, min_budget=128, budget_ratio=0.05, environ=None):
    """The controller named by ``GRASS_ADAPTIVE_DRAFT`` (and ``GRASS_ADAPTIVE_COST``), or None."""
    environ = os.environ if environ is None else environ
    kwargs = parse(environ.get("GRASS_ADAPTIVE_DRAFT", ""), spec_stride)
    if kwargs is None:
        return None
    cost, path = None, environ.get("GRASS_ADAPTIVE_COST", "").strip()
    if path:
        with open(path) as f:
            cost = json.load(f)
    return Controller(spec_stride, cost=cost, min_budget=min_budget, budget_ratio=budget_ratio, **kwargs)
