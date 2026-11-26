"""Deterministic row-distribution propagation with explicit stopping status.

The measured time is the first t>=0 for which the chosen distance is strictly
below epsilon. It is for one supplied starting distribution, not a formal
worst-case mixing time. Truncated trajectories never receive an invented time.
"""
from dataclasses import dataclass

import numpy as np

from .diagnostics import (
    diagnose_chain, integer_parameter, real_array, real_scalar, validate_stochastic,
)
from .eigen_analysis import stationary_distribution


def validate_distribution(distribution, n, atol=1e-12):
    atol = real_scalar(atol, "atol", 0)
    distribution = real_array(distribution, "distribution")
    if distribution.shape != (n,):
        raise ValueError(f"distribution must be a one-dimensional vector of length {n}")
    if np.any(distribution < 0) or np.any(distribution > 1):
        raise ValueError("distribution entries must lie between 0 and 1")
    if not np.isclose(distribution.sum(),1,atol=atol,rtol=0):
        raise ValueError("distribution must sum to 1")
    return distribution


def l1_distance(p, q):
    p = real_array(p, "p")
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("p must be a nonempty distribution vector")
    p = validate_distribution(p,len(p))
    q = validate_distribution(q,len(p))
    return float(np.abs(p-q).sum())


def total_variation_distance(p, q):
    return .5*l1_distance(p,q)


@dataclass(frozen=True)
class SimulationResult:
    distributions: np.ndarray
    distances: np.ndarray
    stationary: np.ndarray
    convergence_time: int | None
    status: str
    iterations: int
    metric: str
    epsilon: float


def simulate(matrix, p0, epsilon=.001, max_steps=100000, metric="l1"):
    """Record p(t) and its distance from equilibrium through the stopping step."""
    matrix = validate_stochastic(matrix)
    p0 = validate_distribution(p0, len(matrix))
    epsilon = real_scalar(epsilon, "epsilon", 0)
    if epsilon == 0:
        raise ValueError("epsilon must be strictly positive")
    max_steps = integer_parameter(max_steps, "max_steps", 0)
    if metric not in ("l1", "tv"):
        raise ValueError("metric must be 'l1' or 'tv'")
    diagnostics = diagnose_chain(matrix)
    if not diagnostics.ergodic:
        raise ValueError(f"main simulation requires an ergodic chain (irreducible={diagnostics.irreducible}, period={diagnostics.period}); inspect diagnostics separately")
    pi = stationary_distribution(matrix)
    distance_scale = 1.0 if metric == "l1" else 0.5
    current = p0
    distributions = [current]
    # L1 adds the size of the probability differences room by room. TV is half L1.
    distances = [distance_scale * float(np.abs(current - pi).sum())]
    step = 0
    # Check t=0 before multiplying, and keep going if the distance equals epsilon.
    while distances[-1] >= epsilon and step < max_steps:
        current = current @ matrix  # p(t + 1) = p(t)P. The @ operator multiplies matrices and vectors.
        if not np.all(np.isfinite(current)):
            raise ArithmeticError("nonfinite probability encountered during propagation")
        # Do not renormalize each update: retain the actual p(t)P trajectory.
        # Diagnose excessive mass drift rather than presenting a false result.
        if abs(current.sum() - 1) > 1e-8 or np.min(current) < 0:
            raise ArithmeticError("probability conservation failed during propagation")
        step += 1
        distributions.append(current)
        distances.append(distance_scale * float(np.abs(current - pi).sum()))

    converged = distances[-1] < epsilon
    return SimulationResult(
        distributions=np.array(distributions),
        distances=np.array(distances),
        stationary=pi,
        convergence_time=step if converged else None,
        status="converged" if converged else "iteration_limit",
        iterations=step,
        metric=metric,
        epsilon=epsilon,
    )


def measure_convergence_time(matrix, p0, **kwargs):
    """Return first-passage time, or None when the configured limit is reached."""
    return simulate(matrix,p0,**kwargs).convergence_time
