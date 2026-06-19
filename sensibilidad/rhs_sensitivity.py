"""RHS ranging — allowable changes to the right-hand side bᵢ.

Given an optimal solution, determines how much each constraint's
RHS can change without the basis changing (while keeping feasibility).

Theory:
  Current basic solution: x_B = B⁻¹ b
  If b changes by Δ in position i: x_B' = B⁻¹ (b + Δ·eᵢ) = x_B + Δ·B⁻¹[:,i]
  Feasibility requires: x_B' ≥ 0

  For each basic variable k:
    x_Bk + Δ·(B⁻¹)ₖᵢ ≥ 0

  This gives:
    If (B⁻¹)ₖᵢ > 0: Δ ≥ -x_Bk / (B⁻¹)ₖᵢ  (lower bound)
    If (B⁻¹)ₖᵢ < 0: Δ ≤ -x_Bk / (B⁻¹)ₖᵢ  (upper bound)

  The shadow price πᵢ tells us how Z changes per unit change in bᵢ.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sensibilidad.model import SolvedProblem, RHSRange

_INF = float("inf")


def analyze_rhs_ranges(solved: SolvedProblem) -> list[RHSRange]:
    """Compute allowable ranges for all right-hand side values.

    Args:
        solved: Solved LP problem (must be optimal).

    Returns:
        List of RHSRange for each constraint.
    """
    if not solved.is_optimal:
        return []

    m = solved.B_inv.shape[0]
    b = solved.problem.b
    xb = solved.basic_values

    ranges: list[RHSRange] = []

    for i in range(m):
        # Column i of B⁻¹
        col_i = solved.B_inv[:, i]

        lb_delta = -_INF
        ub_delta = _INF

        for k in range(m):
            b_inv_ki = col_i[k]

            if abs(b_inv_ki) < 1e-12:
                continue

            ratio = -xb[k] / b_inv_ki

            if b_inv_ki > 0:
                # Δ ≥ ratio
                if ratio > lb_delta:
                    lb_delta = ratio
            else:  # b_inv_ki < 0
                # Δ ≤ ratio  (ratio is positive since xb[k] ≥ 0 and b_inv_ki < 0)
                if ratio < ub_delta:
                    ub_delta = ratio

        allow_decrease = -lb_delta if lb_delta > -_INF / 2 else _INF
        allow_increase = ub_delta if ub_delta < _INF / 2 else _INF

        lower = b[i] - allow_decrease if allow_decrease < _INF / 2 else -_INF
        upper = b[i] + allow_increase if allow_increase < _INF / 2 else _INF

        shadow_price = solved.pi[i] if i < len(solved.pi) else 0.0

        ranges.append(RHSRange(
            constraint_index=i,
            current_rhs=b[i],
            shadow_price=shadow_price,
            allow_decrease=allow_decrease,
            allow_increase=allow_increase,
            lower_bound=lower,
            upper_bound=upper,
        ))

    return ranges
