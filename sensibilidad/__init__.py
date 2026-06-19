"""Análisis de Sensibilidad (Post-Óptimo) para Programación Lineal.

Una vez resuelto un problema PL con el método Simplex, permite analizar:
  1. Rangos de coeficientes de la función objetivo (cⱼ)
  2. Rangos de términos independientes (bᵢ)
  3. Efecto de agregar una nueva variable
  4. Efecto de agregar una nueva restricción

Basado en los contenidos de Investigación de Operaciones — Conf 3.
"""

from sensibilidad.model import LPProblem, SolvedProblem, ConstraintSense, VariableStatus
from sensibilidad.simplex import solve_lp
from sensibilidad.obj_sensitivity import analyze_obj_ranges
from sensibilidad.rhs_sensitivity import analyze_rhs_ranges
from sensibilidad.new_variable import evaluate_new_variable, evaluate_new_constraint
from sensibilidad.report import print_full_report, print_summary

__all__ = [
    "LPProblem",
    "SolvedProblem",
    "ConstraintSense",
    "VariableStatus",
    "solve_lp",
    "analyze_obj_ranges",
    "analyze_rhs_ranges",
    "evaluate_new_variable",
    "evaluate_new_constraint",
    "print_full_report",
    "print_summary",
]
