"""Evaluate the effect of adding a new variable or new constraint.

For a new variable:
  r̄_new = c_new - πᵀ A_new
  If r̄_new > 0 (max problem): the variable should enter the basis.
  
For a new constraint:
  Check if the current solution satisfies it.
  If not, re-optimization is needed (dual simplex).
"""

from __future__ import annotations

import numpy as np

from sensibilidad.model import (
    SolvedProblem,
    NewVariableRequest,
    NewVariableResult,
    NewConstraintResult,
)


def evaluate_new_variable(
    solved: SolvedProblem,
    request: NewVariableRequest,
) -> NewVariableResult:
    """Evaluate whether a proposed new variable should enter the basis.

    Args:
        solved: Solved LP problem.
        request: Description of the new variable.

    Returns:
        NewVariableResult with reduced cost and profitability analysis.
    """
    if not solved.is_optimal:
        return NewVariableResult(
            request=request,
            reduced_cost=0.0,
            enters_basis=False,
            current_value=0.0,
            dual_contribution=0.0,
            profitable=False,
        )

    # Reduced cost: r̄_new = c_new - πᵀ A_new
    pi = solved.pi
    a_new = request.coefs

    dual_contrib = pi @ a_new
    reduced_cost = request.obj_coef - dual_contrib

    # For maximization: reduced_cost > 0 → enters basis
    is_max = solved.problem.is_maximize
    enters_basis = reduced_cost > 1e-9 if is_max else reduced_cost < -1e-9

    return NewVariableResult(
        request=request,
        reduced_cost=reduced_cost,
        enters_basis=enters_basis,
        current_value=0.0,
        dual_contribution=dual_contrib,
        profitable=enters_basis,
    )


def evaluate_new_constraint(
    solved: SolvedProblem,
    a_new: np.ndarray,
    b_new: float,
    sense: str = "<=",
    name: str = "New constraint",
) -> NewConstraintResult:
    """Evaluate whether a new constraint cuts the current optimal solution.

    The current solution is extracted from the full solution vector,
    considering only the ORIGINAL decision variables.

    Args:
        solved: Solved LP problem.
        a_new: Coefficients of the new constraint (length = n_original).
        b_new: Right-hand side of the new constraint.
        sense: Constraint sense ('<=', '>=', '=').
        name: Name/description for the result.

    Returns:
        NewConstraintResult with satisfaction/violation info.
    """
    if not solved.is_optimal:
        return NewConstraintResult(
            name=name,
            left_hand_side=0.0,
            right_hand_side=b_new,
            is_satisfied=False,
            violation=0.0,
        )

    # Get current values of original variables
    x_current = solved.full_solution[: solved.n_original]

    # Evaluate left-hand side
    lhs = a_new @ x_current

    # Check feasibility
    if sense == "<=":
        is_satisfied = lhs <= b_new + 1e-9
        violation = max(0.0, lhs - b_new)
    elif sense == ">=":
        is_satisfied = lhs >= b_new - 1e-9
        violation = max(0.0, b_new - lhs)
    else:  # "="
        is_satisfied = abs(lhs - b_new) <= 1e-9
        violation = abs(lhs - b_new)

    return NewConstraintResult(
        name=name,
        left_hand_side=lhs,
        right_hand_side=b_new,
        is_satisfied=is_satisfied,
        violation=violation,
    )
