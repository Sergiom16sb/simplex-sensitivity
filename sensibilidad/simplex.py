"""Compact two-phase Simplex solver.

Converts an LPProblem to standard form, solves it with the
two-phase revised simplex method, and returns a SolvedProblem
with all information needed for sensitivity analysis.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sensibilidad.model import (
    LPProblem,
    SolvedProblem,
    ConstraintSense,
)


_EPS = 1e-9


def _build_augmented_system(
    problem: LPProblem,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int], list[int], int, int, int]:
    """Build the Phase-I augmented system.

    For each constraint:
      <= → add slack variable  (+1, coefficient 0 in obj)
      >= → add excess variable (-1) + artificial variable (+1)
      =  → add artificial variable (+1)

    Returns:
        A_full: Full constraint matrix (m x n_total).
        c_full: Full objective vector (n_total,) — Phase I costs.
        slack_cols: Column indices of slack variables.
        excess_cols: Column indices of excess variables.
        artificial_cols: Column indices of artificial variables.
        n_slack: Number of slack variables.
        n_excess: Number of excess variables.
    """
    m, n_orig = problem.A.shape
    senses = problem.senses

    slack_cols: list[int] = []
    excess_cols: list[int] = []
    artificial_cols: list[int] = []

    A_full = problem.A.copy()
    n_total = n_orig

    # Phase I objective: 0 for original + slack + excess, -1 for artificial
    # (Maximize -sum(artificials) equivalent to minimizing sum of artificials)
    c_phase1_list: list[float] = [0.0] * n_orig  # Original vars have 0 in Phase I

    for i, sense in enumerate(senses):
        if sense == ConstraintSense.LE:
            # Slack variable: +1
            col = np.zeros(m)
            col[i] = 1.0
            A_full = np.hstack([A_full, col.reshape(-1, 1)])
            slack_cols.append(n_total)
            c_phase1_list.append(0.0)
            n_total += 1

        elif sense == ConstraintSense.GE:
            # Excess variable: -1
            col_excess = np.zeros(m)
            col_excess[i] = -1.0
            A_full = np.hstack([A_full, col_excess.reshape(-1, 1)])
            excess_cols.append(n_total)
            c_phase1_list.append(0.0)
            n_total += 1

            # Artificial variable: +1
            col_art = np.zeros(m)
            col_art[i] = 1.0
            A_full = np.hstack([A_full, col_art.reshape(-1, 1)])
            artificial_cols.append(n_total)
            c_phase1_list.append(-1.0)  # Phase I: maximize -sum(artificials)
            n_total += 1

        elif sense == ConstraintSense.EQ:
            # Artificial variable: +1
            col_art = np.zeros(m)
            col_art[i] = 1.0
            A_full = np.hstack([A_full, col_art.reshape(-1, 1)])
            artificial_cols.append(n_total)
            c_phase1_list.append(-1.0)
            n_total += 1

    c_phase1 = np.array(c_phase1_list, dtype=np.float64)

    return (
        A_full,
        c_phase1,
        slack_cols,
        excess_cols,
        artificial_cols,
        len(slack_cols),
        len(excess_cols),
    )


def _get_artificial_indices(
    A_full: NDArray[np.float64],
    artificial_cols: list[int],
    n_orig: int,
    n_slack: int,
) -> list[int]:
    """Get indices of artificial columns for Phase I initial basis."""
    if not artificial_cols:
        return []
    # Artificial columns are at the end. Find their positions.
    return artificial_cols


def solve_lp(problem: LPProblem, verbose: bool = False) -> SolvedProblem:
    """Solve an LP using the two-phase revised simplex method.

    Args:
        problem: The LP problem to solve.
        verbose: Print iteration info.

    Returns:
        SolvedProblem with full sensitivity analysis data.
    """
    m, n_orig = problem.A.shape

    # --- Build augmented system ---
    (
        A_full,
        c_phase1,
        slack_cols,
        excess_cols,
        artificial_cols,
        n_slack,
        n_excess,
    ) = _build_augmented_system(problem)

    n_total = A_full.shape[1]
    n_artificial = len(artificial_cols)

    if verbose:
        print(f"\nAugmented system: {m} constraints, {n_total} columns")
        print(f"  Original: {n_orig}, Slack: {n_slack}, Excess: {n_excess}, Artificial: {n_artificial}")

    # --- Phase I: Find initial feasible basis ---
    # If we have artificial variables, we need Phase I.
    # Build initial basis: for <= constraints, use slack; for >=/eq, use artificials.

    basis_indices: list[int] = []
    art_idx = 0
    slack_idx = 0
    excess_idx = 0

    for i, sense in enumerate(problem.senses):
        if sense == ConstraintSense.LE:
            basis_indices.append(slack_cols[slack_idx])
            slack_idx += 1
        elif sense == ConstraintSense.GE:
            basis_indices.append(artificial_cols[art_idx])
            excess_idx += 1
            art_idx += 1
        elif sense == ConstraintSense.EQ:
            basis_indices.append(artificial_cols[art_idx])
            art_idx += 1

    if verbose:
        print(f"  Initial basis: {basis_indices}")

    basis: list[int] = list(basis_indices)

    if n_artificial > 0:
        # Phase I: maximize c_phase1 (which has -1 for artificials, 0 elsewhere)
        sol, pi, basis, B_inv = _core_simplex(
            c_phase1, A_full, problem.b, basis, maximize=True,
            verbose=verbose and verbose > 1,
        )

        # If _core_simplex returned empty (unbounded or infeasible Phase I)
        if len(sol) == 0:
            return SolvedProblem(
                problem=problem,
                status="infeasible",
                optimal_value=0.0,
                basis_indices=[],
                basic_values=np.array([]),
                non_basic_indices=[],
                B_inv=np.array([]),
                pi=np.array([]),
                reduced_costs=np.array([]),
                full_solution=np.array([]),
                A_full=A_full,
                c_full=np.zeros(n_total),
                n_original=n_orig,
                n_slack=n_slack,
                n_excess=n_excess,
                n_artificial=n_artificial,
            )

        # Check if Phase I succeeded (sum of artificials ≈ 0)
        phase1_value = np.dot(c_phase1, sol)
        if abs(phase1_value) > _EPS:
            return SolvedProblem(
                problem=problem,
                status="infeasible",
                optimal_value=0.0,
                basis_indices=[],
                basic_values=np.array([]),
                non_basic_indices=[],
                B_inv=np.array([]),
                pi=np.array([]),
                reduced_costs=np.array([]),
                full_solution=np.array([]),
                A_full=A_full,
                c_full=np.zeros(n_total),
                n_original=n_orig,
                n_slack=n_slack,
                n_excess=n_excess,
                n_artificial=n_artificial,
            )

        # Drop artificials from basis — they should be non-basic at optimum
        basis = [idx for idx in basis if idx not in artificial_cols]

        # If we lost a basis slot, fill with remaining non-basic columns
        if len(basis) < m:
            for j in range(n_total):
                if j not in basis and j not in artificial_cols:
                    basis.append(j)
                    if len(basis) == m:
                        break

        # Recompute B_inv for Phase II
        B_mat = A_full[:, basis]
        try:
            B_inv = np.linalg.inv(B_mat)
        except np.linalg.LinAlgError:
            return SolvedProblem(
                problem=problem,
                status="infeasible",
                optimal_value=0.0,
                basis_indices=[],
                basic_values=np.array([]),
                non_basic_indices=[],
                B_inv=np.array([]),
                pi=np.array([]),
                reduced_costs=np.array([]),
                full_solution=np.array([]),
                A_full=A_full,
                c_full=np.zeros(n_total),
                n_original=n_orig,
                n_slack=n_slack,
                n_excess=n_excess,
                n_artificial=n_artificial,
            )

    else:
        # No Phase I needed — initial basis (slacks) is feasible
        B_mat = A_full[:, basis]
        B_inv = np.linalg.inv(B_mat)

    # --- Phase II: Solve the original problem ---
    c_phase2 = np.zeros(n_total)
    c_phase2[:n_orig] = problem.c.copy()

    if not problem.is_maximize:
        c_phase2 = -c_phase2

    sol, pi, basis, B_inv = _core_simplex(
        c_phase2, A_full, problem.b, basis, B_inv_init=B_inv, maximize=True,
        verbose=verbose,
    )

    if len(sol) == 0:
        return SolvedProblem(
            problem=problem,
            status="unbounded",
            optimal_value=0.0,
            basis_indices=[],
            basic_values=np.array([]),
            non_basic_indices=[],
            B_inv=np.array([]),
            pi=np.array([]),
            reduced_costs=np.array([]),
            full_solution=np.array([]),
            A_full=A_full,
            c_full=np.zeros(n_total),
            n_original=n_orig,
            n_slack=n_slack,
            n_excess=n_excess,
            n_artificial=n_artificial,
        )

    optimal_value = np.dot(c_phase2, sol)

    # Build reduced costs
    reduced_costs = c_phase2 - pi @ A_full

    # Determine non-basic indices
    basis_set = set(basis)
    non_basic_indices = [j for j in range(n_total) if j not in basis_set]

    # Basic values
    basic_values = sol[basis]

    return SolvedProblem(
        problem=problem,
        status="optimal",
        optimal_value=optimal_value,
        basis_indices=basis,
        basic_values=basic_values,
        non_basic_indices=non_basic_indices,
        B_inv=B_inv,
        pi=pi,
        reduced_costs=reduced_costs,
        full_solution=sol,
        A_full=A_full,
        c_full=c_phase2,
        n_original=n_orig,
        n_slack=n_slack,
        n_excess=n_excess,
        n_artificial=n_artificial,
    )


def _core_simplex(
    c: NDArray[np.float64],
    A: NDArray[np.float64],
    b: NDArray[np.float64],
    basis_init: list[int],
    B_inv_init: NDArray[np.float64] | None = None,
    maximize: bool = True,
    verbose: bool = False,
    max_iter: int = 1000,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int], NDArray[np.float64]]:
    """Core revised simplex algorithm.

    Args:
        c: Objective vector (n,).
        A: Constraint matrix (m, n).
        b: Right-hand side (m,).
        basis_init: Initial basis indices.
        B_inv_init: Optional initial basis inverse.
        maximize: Whether to maximize (True) or minimize (False).
        verbose: Print iteration details.

    Returns:
        (solution, pi, basis_indices, B_inv)
    """
    m, n = A.shape
    basis = list(basis_init)
    B_inv = np.eye(m) if B_inv_init is None else B_inv_init.copy()
    iteration = 0

    # For minimization, negate c so we always maximize
    c_eff = c if maximize else -c

    while iteration < max_iter:
        iteration += 1

        # Dual variables: π = c_Bᵀ B⁻¹
        c_B = c_eff[basis]
        pi = B_inv.T @ c_B

        # Reduced costs: c̄ⱼ = cⱼ - πᵀ Aⱼ
        reduced = c_eff - pi @ A

        # Check optimality: all reduced costs ≤ _EPS (for max)
        entering = -1
        max_red = 0.0
        for j in range(n):
            if reduced[j] > _EPS and reduced[j] > max_red:
                max_red = reduced[j]
                entering = j

        if entering == -1:
            # Optimal
            xb = B_inv @ b
            sol = np.zeros(n)
            sol[basis] = xb
            if verbose:
                print(f"  Optimal after {iteration} iterations.")
            return sol, pi, basis, B_inv

        if verbose:
            print(f"  Iter {iteration}: entering x{entering} (r̄={reduced[entering]:.4f})")

        # Direction: d = B⁻¹ A_entering
        d = B_inv @ A[:, entering]

        # Ratio test
        xb = B_inv @ b
        leaving = -1
        min_ratio = float("inf")

        for i in range(m):
            if d[i] > _EPS:
                ratio = xb[i] / d[i]
                if ratio < min_ratio:
                    min_ratio = ratio
                    leaving = i

        if leaving == -1:
            # Unbounded
            if verbose:
                print(f"  UNBOUNDED at iteration {iteration}")
            return np.array([]), np.array([]), [], np.array([])

        if verbose:
            leaving_name = basis[leaving]
            print(f"         leaving x{leaving_name} (ratio={min_ratio:.4f})")

        # Update basis
        basis[leaving] = entering

        # Update basis inverse (eta matrix method)
        eta = np.copy(d)
        pivot = d[leaving]
        eta[leaving] = -1.0
        eta = -eta / pivot
        eta[leaving] = 1.0 / pivot

        E = np.eye(m)
        E[:, leaving] = eta
        B_inv = E @ B_inv

    if verbose:
        print("  Max iterations reached.")

    # Return current solution even if not converged
    xb = B_inv @ b
    sol = np.zeros(n)
    sol[basis] = xb
    return sol, pi, basis, B_inv
