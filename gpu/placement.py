"""Weight-only placement bounds in bytes. Device runtime costs are separate."""


def choose(per_slot, shared, requested=None, budgets=None):
    """Choose one common ID boundary for every layer. Shared weights live on HIP."""
    if per_slot <= 0 or shared < 0:
        raise ValueError("invalid packed sizes")
    lo, hi = 1, 255
    if budgets is not None:
        cuda, hip = budgets
        lo = max(lo, 256 - (hip - shared) // per_slot)
        hi = min(hi, cuda // per_slot)
        if lo > hi:
            raise ValueError("no placement fits both weight budgets")
    if requested is None:
        cut = 96 if budgets is None else min(hi, max(lo, 128))
    elif not lo <= requested <= hi:
        raise ValueError(f"cut must be in [{lo}, {hi}]")
    else:
        cut = requested
    return cut, (per_slot * cut, per_slot * (256-cut) + shared)
