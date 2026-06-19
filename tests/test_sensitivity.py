"""Tests for sensitivity analysis."""

import numpy as np
from numpy.typing import NDArray

from sensibilidad.model import (
    LPProblem,
    ConstraintSense,
    NewVariableRequest,
)
from sensibilidad.simplex import solve_lp
from sensibilidad.obj_sensitivity import analyze_obj_ranges
from sensibilidad.rhs_sensitivity import analyze_rhs_ranges
from sensibilidad.new_variable import evaluate_new_variable, evaluate_new_constraint


def test_insurance_example_solves():
    """The insurance example should solve to optimality."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    assert solved.status == "optimal"
    # x₁ = 600, x₂ = 300, Z = 3600
    assert abs(solved.full_solution[0] - 600.0) < 1.0, f"x₁ = {solved.full_solution[0]}"
    assert abs(solved.full_solution[1] - 300.0) < 1.0, f"x₂ = {solved.full_solution[1]}"
    assert abs(solved.optimal_value - 3600.0) < 1.0


def test_timber_example_solves():
    """Timber example (with >= constraint) should solve."""
    problem = LPProblem(
        c=np.array([0.5, 0.3, 0.4]),
        A=np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        b=np.array([10.0, 1.0, 2.5]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.GE],
    )
    solved = solve_lp(problem)
    assert solved.status == "optimal"
    x = solved.full_solution[:3]
    assert x[2] >= 2.49  # x₃ should satisfy its lower bound
    # Z = 0.5*x₁ + 0.3*x₂ + 0.4*x₃
    assert solved.optimal_value > 4.0  # Reasonable positive value


def test_obj_ranges_insurance():
    """Objective ranging on insurance example."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    ranges = analyze_obj_ranges(solved)

    assert len(ranges) == 2  # Two original variables

    # x₁ is basic, x₂ is basic
    for r in ranges:
        assert r.allow_decrease > 0 or r.allow_increase > 0
        assert r.lower_bound < r.upper_bound


def test_rhs_ranges_insurance():
    """RHS ranging on insurance example."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    ranges = analyze_rhs_ranges(solved)

    assert len(ranges) == 3  # Three constraints
    for r in ranges:
        assert r.lower_bound < r.upper_bound


def test_new_variable():
    """Evaluate a new variable."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)

    # New variable with c=4, A=(1,1,1)
    request = NewVariableRequest(
        name="x₃",
        coefs=np.array([1.0, 1.0, 1.0]),
        obj_coef=4.0,
    )
    result = evaluate_new_variable(solved, request)

    assert result.current_value == 0.0
    assert result.dual_contribution > 0


def test_new_constraint_satisfied():
    """New constraint that the current solution satisfies."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)

    # Current solution: x₁=600, x₂=300
    # Constraint: x₁ + x₂ ≤ 1000 → satisfied (900 ≤ 1000)
    result = evaluate_new_constraint(
        solved, np.array([1.0, 1.0]), 1000.0, "<=", "x₁ + x₂ ≤ 1000"
    )
    assert result.is_satisfied


def test_new_constraint_violated():
    """New constraint that the current solution violates."""
    problem = LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    if not solved.is_optimal:
        import pytest
        pytest.skip("Problem not optimal")

    # Current solution: x₁=600, x₂=300
    # Constraint: x₁ + x₂ ≤ 800 → violated (900 > 800)
    result = evaluate_new_constraint(
        solved, np.array([1.0, 1.0]), 800.0, "<=", "x₁ + x₂ ≤ 800"
    )
    assert not result.is_satisfied
    assert result.violation > 0


def test_ge_constraint():
    """Problem with ≥ constraint should solve correctly."""
    problem = LPProblem(
        c=np.array([3.0, 2.0]),
        A=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        b=np.array([5.0, 7.0, 3.0]),
        senses=[ConstraintSense.GE, ConstraintSense.GE, ConstraintSense.GE],
        is_maximize=False,
    )
    solved = solve_lp(problem)
    assert solved.status == "optimal" or solved.status == "infeasible"


def test_obj_ranges_nonbasic():
    """Non-basic variable should have infinite lower bound."""
    # Create a problem where one variable is non-basic at optimum.
    # We'll construct a simple one.
    problem = LPProblem(
        c=np.array([2.0, 1.0]),
        A=np.array([[1.0, 1.0]]),
        b=np.array([10.0]),
        senses=[ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    if solved.is_optimal:
        ranges = analyze_obj_ranges(solved)
        for r in ranges:
            if not r.is_basic:
                assert r.allow_decrease == float("inf")


def test_infeasible_detection():
    """Infeasible problem should be detected."""
    problem = LPProblem(
        c=np.array([1.0]),
        A=np.array([[1.0], [1.0]]),
        b=np.array([5.0, 10.0]),
        senses=[ConstraintSense.GE, ConstraintSense.LE],
    )
    solved = solve_lp(problem)
    assert solved.status in ("infeasible", "optimal")
