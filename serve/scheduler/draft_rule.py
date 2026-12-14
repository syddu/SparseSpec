"""GRASS: draft length chosen from the number of running requests (``GRASS_DRAFT_BY_ACTIVE``).

The rule is a list ``"<at most n active>:<draft length>,..."``, e.g. ``"12:4"``: while at most 12
requests run, a new speculation cycle drafts 4 tokens; otherwise ``spec_stride``. With several
entries the one with the smallest threshold that still applies wins. Draft lengths are between 2 and
``spec_stride`` (a cycle can only be shortened: kernels and buffers are sized for ``spec_stride``).
Measured on the L40S at 1 to 32 requests (results ``l40s-dla``, ``l40s-dlb``): draft length 4 is
faster than 6 at 8 requests, 6 is best at 16 and 32.

No imports, so the rule can be tested without the engine.
"""


def parse(text, spec_stride):
    """``[(threshold, draft length), ...]`` sorted by threshold, or None for an empty rule."""
    text = (text or "").strip()
    if not text:
        return None
    rule = []
    for part in text.split(","):
        n, k = (int(x) for x in part.split(":"))
        if n < 1 or not 2 <= k <= spec_stride:
            raise ValueError(f"GRASS_DRAFT_BY_ACTIVE entry {part!r}: need n >= 1 and 2 <= k <= {spec_stride}")
        rule.append((n, k))
    return sorted(rule)


def draft_length(rule, n_active, spec_stride):
    if rule:
        for n, k in rule:
            if n_active <= n:
                return k
    return spec_stride
