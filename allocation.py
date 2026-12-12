"""Cutoff information and pair-level follow-up probabilities for the router."""
from math import fsum
from estimators import dot
from tasks import problem, spec, SIGMA


def envelope(seed, i, weights):
    """Squared norm bound using the actions, without running either search."""
    key, z = spec(seed, i)
    features = problem(key)[-1]
    def choice(sign):
        w = [x + sign * SIGMA * u for x, u in zip(weights, z, strict=True)]
        return dot(w, features) > 0
    if choice(1) == choice(-1):
        return 0.0
    return dot(z, z) / (2 * SIGMA)**2


def allocate(bounds, *, exact=False):
    """Minimize sum b_i / p_i on a grid, or insure every uncertain pair.

    b_i bounds ||g_i||^2. The gain from raising k/16 to (k+1)/16
    is 16 b_i / (k (k+1)), decreasing in k. For ties distribute
    increments evenly and use ID order. Each coin remains independent.
    """
    if not bounds or any(not 0 <= b < float('inf') for b in bounds):
        raise ValueError('nonempty finite nonnegative bounds required')
    if exact:
        return [1.0 if b else 1/8 for b in bounds]
    units = [2] * len(bounds)
    for _ in range(6 * len(bounds)):
        i = max((i for i, k in enumerate(units) if k < 16),
                key=lambda i: (bounds[i] / (units[i] * (units[i]+1)), -units[i], -i))
        units[i] += 1
    return [u/16 for u in units]


def risk(gradients, probs, population):
    """Conditional trace of the covariance, independent inclusion coins."""
    return fsum(dot(g, g) * (1/p - 1) for g, p in
                zip(gradients, probs, strict=True)) / population**2
