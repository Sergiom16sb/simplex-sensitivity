"""Objective coefficient ranging — allowable changes to cⱼ.

Given an optimal solution, determines how much each objective
coefficient can change without the basis changing.

Theory (maximization):
  - For a NON-BASIC variable xⱼ with reduced cost r̄ⱼ ≤ 0:
      If cⱼ changes by Δ: new r̄ⱼ = r̄ⱼ + Δ
      To keep optimality: r̄ⱼ + Δ ≤ 0 → Δ ≤ -r̄ⱼ
      So: allow_increase = -r̄ⱼ, allow_decrease = ∞

  - For a BASIC variable x_Bᵢ:
      If c_Bᵢ changes by Δ: π changes, so ALL reduced costs change.
      New reduced cost for non-basic xⱼ: r̄ⱼ' = cⱼ - (π + Δ·eᵢᵀB⁻¹)Aⱼ
                                           = r̄ⱼ - Δ·dᵢⱼ
        where dᵢⱼ = (B⁻¹ Aⱼ)ᵢ = row i of the constraint columns in the tableau
      For all non-basic j: r̄ⱼ' ≤ 0 → r̄ⱼ - Δ·dᵢⱼ ≤ 0
        If dᵢⱼ > 0: Δ ≥ r̄ⱼ / dᵢⱼ (lower bound)
        If dᵢⱼ < 0: Δ ≤ r̄ⱼ / dᵢⱼ (upper bound)
      This gives lower and upper bounds for Δ.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sensibilidad.model import SolvedProblem, ObjRange

_INF = float("inf")


def analyze_obj_ranges(solved: SolvedProblem) -> list[ObjRange]:
    """Compute allowable ranges for all objective coefficients.

    Works on the ORIGINAL variables only (not slack/excess/artificial).

    Args:
        solved: Solved LP problem (must be optimal).

    Returns:
        List of ObjRange for each original variable.
    """
    if not solved.is_optimal:
        return []

    m = solved.B_inv.shape[0]
    n_orig = solved.n_original
    basis_set = set(solved.basis_indices)
    var_names = solved.problem.var_names or [f"x{i+1}" for i in range(n_orig)]

    ranges: list[ObjRange] = []

    # Full constraint matrix (augmented)
    A_full = solved.A_full
    c_full = solved.c_full

    # Precompute the "tableau" constraint columns for non-basic variables:
    # dⱼ = B⁻¹ Aⱼ (column j of the constraint body in the optimal tableau)
    # We'll compute on demand for each basic variable analysis.

    for j in range(n_orig):
        var_name = var_names[j]
        c_j = solved.problem.c[j]

        if j in basis_set:
            # Variable is BASIC in the optimal solution
            # Find which row of the basis it occupies
            row_in_basis = solved.basis_indices.index(j)

            # Compute bounds from all non-basic variables
            lb_delta = -_INF  # how much c can decrease
            ub_delta = _INF   # how much c can increase

            for k in solved.non_basic_indices:
                if solved.n_artificial > 0 and k >= A_full.shape[1] - solved.n_artificial:
                    continue  # Skip artificial columns still in the system

                r_k = solved.reduced_costs[k]

                # d_ik = (B⁻¹ A_k)_i = row_in_basis of B⁻¹ A_k
                a_k = A_full[:, k]
                d_k = solved.B_inv @ a_k
                d_ik = d_k[row_in_basis]

                if abs(d_ik) < 1e-12:
                    continue  # No effect from this column

                bound = r_k / d_ik

                if d_ik > 0:
                    # r̄_k - Δ·d_ik ≤ 0 → Δ ≥ r_k / d_ik (lower bound)
                    if bound > lb_delta:
                        lb_delta = bound
                else:  # d_ik < 0
                    # r̄_k - Δ·d_ik ≤ 0 → Δ ≤ r_k / d_ik (since d_ik < 0, bound is negative)
                    if bound < ub_delta:
                        ub_delta = bound

            # The current objective value changes: Z' = Z + Δ·x_Bᵢ
            # But the bounds are on Δ
            allow_decrease = -lb_delta if lb_delta > -_INF / 2 else _INF
            allow_increase = ub_delta if ub_delta < _INF / 2 else _INF

            upper = c_j + allow_increase if allow_increase < _INF / 2 else _INF
            lower = c_j - allow_decrease if allow_decrease < _INF / 2 else -_INF

            ranges.append(ObjRange(
                var_index=j,
                var_name=var_name,
                current_coef=c_j,
                allow_decrease=allow_decrease,
                allow_increase=allow_increase,
                lower_bound=lower,
                upper_bound=upper,
                is_basic=True,
            ))

        else:
            # Variable is NON-BASIC: its reduced cost r̄ⱼ tells the story
            r_j = solved.reduced_costs[j]

            # For max, r̄ⱼ ≤ 0. If cⱼ changes by Δ:
            # new r̄ⱼ = r̄ⱼ + Δ
            # Condition: r̄ⱼ + Δ ≤ 0 → Δ ≤ -r̄ⱼ
            allow_increase = -r_j  # How much cⱼ can increase
            allow_decrease = _INF  # Can decrease without bound

            upper = c_j + allow_increase if allow_increase < _INF / 2 else _INF
            lower = -_INF

            ranges.append(ObjRange(
                var_index=j,
                var_name=var_name,
                current_coef=c_j,
                allow_decrease=allow_decrease,
                allow_increase=allow_increase,
                lower_bound=lower,
                upper_bound=upper,
                is_basic=False,
            ))

    return ranges
