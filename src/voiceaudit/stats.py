"""Small statistics used in evaluation and monitoring."""
from math import sqrt


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; behaves well for small n and rates near 0 or 1."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def cusum_alarm(flags: list[bool], baseline: float, shifted: float, threshold: float = 5.0) -> int | None:
    """Bernoulli CUSUM: index at which the violation rate looks to have risen from
    `baseline` to `shifted`, or None. `flags` are calls in time order."""
    from math import log
    up = log(shifted / baseline)
    down = log((1 - shifted) / (1 - baseline))
    total = 0.0
    for i, flag in enumerate(flags):
        total = max(0.0, total + (up if flag else down))
        if total >= threshold:
            return i
    return None
