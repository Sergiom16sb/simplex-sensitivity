#!/usr/bin/env python3
"""Análisis de Sensibilidad — Post-optimal analysis for LP problems.

Analiza cómo los cambios en los coeficientes afectan la solución óptima
de un problema de Programación Lineal, usando el método Simplex.

Uso:
    python main.py                          # Ejemplo del parcial (seguros)
    python main.py --example timber         # Ejemplo forestal
    python main.py --custom                 # Modo interactivo
    python main.py --verbose                # Con trazas del simplex
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from sensibilidad.model import (
    LPProblem,
    ConstraintSense,
    NewVariableRequest,
)
from sensibilidad.simplex import solve_lp
from sensibilidad.obj_sensitivity import analyze_obj_ranges
from sensibilidad.rhs_sensitivity import analyze_rhs_ranges
from sensibilidad.new_variable import evaluate_new_variable, evaluate_new_constraint
from sensibilidad.report import (
    print_summary,
    print_obj_ranges,
    print_rhs_ranges,
    print_new_variable_result,
    print_new_constraint_result,
)


def build_insurance_example() -> LPProblem:
    """Ejemplo del parcial: seguros de riesgos especiales e hipotecas.

    Max Z = 5x₁ + 2x₂
    s.a.  3x₁ + 2x₂ ≤ 2400  (Procesamiento)
          0x₁ + 1x₂ ≤ 800   (Administración)
          2x₁ + 0x₂ ≤ 1200  (Reclamaciones)
          x₁, x₂ ≥ 0
    """
    return LPProblem(
        c=np.array([5.0, 2.0]),
        A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),
        b=np.array([2400.0, 800.0, 1200.0]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.LE],
        var_names=["x₁ (riesgos)", "x₂ (hipotecas)"],
        is_maximize=True,
    )


def build_timber_example() -> LPProblem:
    """Ejemplo forestal: mezcla de productos de madera.

    Max Z = 0.5x₁ + 0.3x₂ + 0.4x₃
    s.a.   x₁ +  x₂ +  x₃ ≤ 10    (capacidad de producción)
           x₁ -  x₂       ≤ 1     (balance de productos)
                       x₃ ≥ 2.5   (demanda mínima)
          x₁, x₂, x₃ ≥ 0
    """
    return LPProblem(
        c=np.array([0.5, 0.3, 0.4]),
        A=np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        b=np.array([10.0, 1.0, 2.5]),
        senses=[ConstraintSense.LE, ConstraintSense.LE, ConstraintSense.GE],
        var_names=["x₁ (madera A)", "x₂ (madera B)", "x₃ (madera C)"],
        is_maximize=True,
    )


def run_full_analysis(
    problem: LPProblem,
    verbose: bool = False,
    new_vars: list[NewVariableRequest] | None = None,
    new_constrs: list[tuple[np.ndarray, float, str, str]] | None = None,
) -> None:
    """Solve an LP and run full sensitivity analysis."""

    # 1. Solve
    print("\n" + "=" * 60)
    print("  SOLVING LP PROBLEM")
    print("=" * 60)
    print(f"  Variables: {problem.n_vars}")
    print(f"  Constraints: {problem.n_constraints}")
    print(f"  Sense: {'MAX' if problem.is_maximize else 'MIN'}")

    solved = solve_lp(problem, verbose=verbose)

    if solved.status == "infeasible":
        print("\n  ✗ PROBLEM IS INFEASIBLE")
        return
    elif solved.status == "unbounded":
        print("\n  ✗ PROBLEM IS UNBOUNDED")
        return

    # 2. Optimal solution summary
    print_summary(solved)

    # 3. Objective ranging
    print("\n  Computing objective coefficient ranges...")
    obj_ranges = analyze_obj_ranges(solved)
    print_obj_ranges(obj_ranges)

    # 4. RHS ranging
    print("\n  Computing RHS ranges...")
    rhs_ranges = analyze_rhs_ranges(solved)
    print_rhs_ranges(rhs_ranges)

    # 5. New variable evaluation
    if new_vars:
        print("\n  Evaluating new variables...")
        for req in new_vars:
            result = evaluate_new_variable(solved, req)
            print_new_variable_result(result)

    # 6. New constraint evaluation
    if new_constrs:
        print("\n  Evaluating new constraints...")
        for a_new, b_new, sense, name in new_constrs:
            result = evaluate_new_constraint(solved, a_new, b_new, sense, name)
            print_new_constraint_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sensitivity Analysis for Linear Programming",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                     # Insurance example (from parcial)
  python main.py --example timber    # Timber/forestry example
  python main.py --verbose           # Show simplex iterations
        """,
    )
    parser.add_argument(
        "--example", type=str, default="insurance", choices=["insurance", "timber"],
        help="Built-in example problem"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show simplex iteration details"
    )

    args = parser.parse_args()

    if args.example == "timber":
        problem = build_timber_example()
        # Evaluate new variable: x₄ with coefficients (1, 0, 1) and profit 0.6
        new_vars = [
            NewVariableRequest(
                name="x₄ (madera D)",
                coefs=np.array([1.0, 0.0, 1.0]),
                obj_coef=0.6,
            ),
        ]
        # Evaluate new constraint: x₁ + x₂ ≥ 3
        new_constrs = [
            (np.array([1.0, 1.0, 0.0]), 3.0, ">=", "x₁ + x₂ ≥ 3"),
        ]
        run_full_analysis(problem, verbose=args.verbose, new_vars=new_vars, new_constrs=new_constrs)

    else:
        problem = build_insurance_example()
        # Evaluate new product: seguro agrícola (1hr proc, 1hr adm, 1hr recl) profit 4
        new_vars = [
            NewVariableRequest(
                name="x₃ (seg. agrícola)",
                coefs=np.array([1.0, 1.0, 1.0]),
                obj_coef=4.0,
            ),
        ]
        # Evaluate adding overtime: 100 extra processing hours
        # This is a constraint change, but we evaluate as: what if we add
        # a constraining factor? Let's add a new constraint instead.
        new_constrs = [
            (np.array([1.0, 1.0]), 500.0, "<=", "x₁ + x₂ ≤ 500"),
        ]
        run_full_analysis(problem, verbose=args.verbose, new_vars=new_vars, new_constrs=new_constrs)


if __name__ == "__main__":
    main()
