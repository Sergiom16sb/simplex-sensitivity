"""Formatted report generation for sensitivity analysis.

Produces nicely formatted tables and summaries using tabulate.
"""

from __future__ import annotations

import numpy as np
from tabulate import tabulate

from sensibilidad.model import (
    SolvedProblem,
    ObjRange,
    RHSRange,
    NewVariableResult,
    NewConstraintResult,
)


def print_summary(solved: SolvedProblem) -> None:
    """Print a compact summary of the optimal solution."""
    if not solved.is_optimal:
        print(f"\nStatus: {solved.status.upper()}")
        return

    problem = solved.problem
    var_names = problem.var_names or [f"x{i+1}" for i in range(problem.n_vars)]

    print("\n" + "=" * 60)
    print("  OPTIMAL SOLUTION — SUMMARY")
    print("=" * 60)

    sense_str = "MAX" if problem.is_maximize else "MIN"
    print(f"  Z* = {solved.optimal_value:.4f} ({sense_str})")
    print(f"  Status: {solved.status}")
    print()

    # Decision variables
    print("  Decision variables:")
    for i in range(problem.n_vars):
        val = solved.full_solution[i]
        status = "BASIC" if i in solved.basis_indices else "non-basic"
        rc = solved.reduced_costs[i]
        print(f"    {var_names[i]:>6s} = {val:8.4f}  [{status},  r̄ = {rc:+8.4f}]")

    print()
    print("  Slack / Excess variables:")
    slack_num = 0
    excess_num = 0
    for idx, sense in enumerate(problem.senses):
        if sense.value == "<=":
            slack_num += 1
            col = solved.n_original + slack_num - 1
            val = solved.full_solution[col] if col < len(solved.full_solution) else 0
            print(f"    s{slack_num:>2d} (constraint {idx+1}) = {val:8.4f}")
        elif sense.value == ">=":
            excess_num += 1
            col = solved.n_original + solved.n_slack + excess_num - 1
            val = solved.full_solution[col] if col < len(solved.full_solution) else 0
            print(f"    e{excess_num:>2d} (constraint {idx+1}) = {val:8.4f}")

    print()
    print("  Shadow prices (dual variables):")
    for i in range(len(solved.pi)):
        print(f"    y{i+1} (constraint {i+1}) = {solved.pi[i]:8.4f}")


def print_obj_ranges(obj_ranges: list[ObjRange]) -> None:
    """Print the objective coefficient ranging table."""
    if not obj_ranges:
        print("\nNo objective range data available.")
        return

    print("\n" + "-" * 70)
    print("  SENSITIVITY ANALYSIS — Objective Coefficients (cⱼ)")
    print("-" * 70)

    table = []
    for r in obj_ranges:
        lower_str = f"{r.lower_bound:.2f}" if r.lower_bound > -1e20 else "-∞"
        upper_str = f"{r.upper_bound:.2f}" if r.upper_bound < 1e20 else "+∞"
        dec_str = f"{r.allow_decrease:.2f}" if r.allow_decrease < 1e20 else "∞"
        inc_str = f"{r.allow_increase:.2f}" if r.allow_increase < 1e20 else "∞"

        table.append([
            r.var_name,
            f"{r.current_coef:.2f}",
            "basic" if r.is_basic else "non-basic",
            dec_str,
            inc_str,
            f"[{lower_str} , {upper_str}]",
        ])

    print(tabulate(
        table,
        headers=["Var", "Current cⱼ", "Status", "Allow ↓", "Allow ↑", "Allowable range"],
        tablefmt="grid",
        numalign="center",
        stralign="center",
    ))


def print_rhs_ranges(rhs_ranges: list[RHSRange]) -> None:
    """Print the RHS ranging table."""
    if not rhs_ranges:
        print("\nNo RHS range data available.")
        return

    print("\n" + "-" * 75)
    print("  SENSITIVITY ANALYSIS — Right-Hand Side (bᵢ)")
    print("-" * 75)

    table = []
    for r in rhs_ranges:
        lower_str = f"{r.lower_bound:.2f}" if r.lower_bound > -1e20 else "-∞"
        upper_str = f"{r.upper_bound:.2f}" if r.upper_bound < 1e20 else "+∞"
        dec_str = f"{r.allow_decrease:.2f}" if r.allow_decrease < 1e20 else "∞"
        inc_str = f"{r.allow_increase:.2f}" if r.allow_increase < 1e20 else "∞"

        table.append([
            f"b{r.constraint_index+1}",
            f"{r.current_rhs:.2f}",
            f"{r.shadow_price:.4f}",
            dec_str,
            inc_str,
            f"[{lower_str} , {upper_str}]",
        ])

    print(tabulate(
        table,
        headers=["RHS", "Current bᵢ", "Shadow πᵢ", "Allow ↓", "Allow ↑", "Allowable range"],
        tablefmt="grid",
        numalign="center",
        stralign="center",
    ))


def print_new_variable_result(result: NewVariableResult) -> None:
    """Print the evaluation of a new variable."""
    print("\n" + "-" * 60)
    print(f"  NEW VARIABLE: {result.request.name}")
    print("-" * 60)

    print(f"  Objective coefficient (c_new):  {result.request.obj_coef:.4f}")
    print(f"  Dual contribution (πᵀ A_new):   {result.dual_contribution:.4f}")
    print(f"  Reduced cost (r̄_new):           {result.reduced_cost:+8.4f}")

    if result.enters_basis:
        print(f"\n  ► {result.request.name} SHOULD enter the basis (profitable).")
        print(f"    The current solution can be improved by producing it.")
    else:
        print(f"\n  ► {result.request.name} should NOT enter the basis.")
        print(f"    The current solution remains optimal.")


def print_new_constraint_result(result: NewConstraintResult) -> None:
    """Print the evaluation of a new constraint."""
    print("\n" + "-" * 60)
    print(f"  NEW CONSTRAINT: {result.name}")
    print("-" * 60)

    print(f"  LHS (A_new @ x_current):  {result.left_hand_side:.4f}")
    print(f"  RHS (b_new):              {result.right_hand_side:.4f}")

    if result.is_satisfied:
        print(f"\n  ✓ The current solution SATISFIES the new constraint.")
        print(f"    No change needed — the solution remains optimal.")
    else:
        print(f"\n  ✗ The current solution VIOLATES the new constraint.")
        print(f"    Violation: {result.violation:.4f}")
        print(f"    Re-optimization needed (dual simplex).")


def print_full_report(
    solved: SolvedProblem,
    obj_ranges: list[ObjRange] | None = None,
    rhs_ranges: list[RHSRange] | None = None,
    new_var_results: list[NewVariableResult] | None = None,
    new_constr_results: list[NewConstraintResult] | None = None,
) -> None:
    """Print the complete sensitivity analysis report."""
    print_summary(solved)

    if obj_ranges:
        print_obj_ranges(obj_ranges)

    if rhs_ranges:
        print_rhs_ranges(rhs_ranges)

    if new_var_results:
        for r in new_var_results:
            print_new_variable_result(r)

    if new_constr_results:
        for r in new_constr_results:
            print_new_constraint_result(r)
