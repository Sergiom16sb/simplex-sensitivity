"""Data models for Linear Programming and sensitivity analysis.

Defines the core types used across the sensitivity analysis pipeline:
  - LPProblem: a linear program in standard inequality form
  - ConstraintSense: direction of each constraint (<=, >=, =)
  - SolvedProblem: the post-simplex state — holds everything needed
    for post-optimal / sensitivity analysis
  - VariableStatus: whether a variable is basic, non-basic, or artificial
  - ObjRange / RHSRange: results of ranging analysis
  - NewVariable / NewConstraint: results of structural changes
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ConstraintSense(Enum):
    """Sense of each constraint row (before adding slack/excess)."""
    LE = "<="   # ⩽ — add slack variable
    GE = ">="   # ⩾ — add excess variable
    EQ = "="    # =  — add artificial variable


class VariableStatus(Enum):
    """Classification of a variable in the optimal solution."""
    BASIC = "basic"           # in the basis, > 0 (or = 0 if degenerate)
    NONBASIC = "non-basic"    # not in the basis, = 0
    ARTIFICIAL = "artificial" # artificial variable (Phase I)
    SLACK = "slack"           # slack variable (from <= constraint)
    EXCESS = "excess"         # excess variable (from >= constraint)


@dataclass(frozen=True)
class LPProblem:
    """Linear Programming problem in standard form.

    All constraints are treated as ≤ after preprocessing.
    The solver internally converts ≥ and =.

    Attributes:
        c: Objective coefficients (n,).
        A: Constraint matrix (m, n).
        b: Right-hand side vector (m,).
        senses: Sense of each constraint (m,).
        var_names: Optional variable names (n,).
        is_maximize: True for maximization, False for minimization.
    """

    c: NDArray[np.float64]
    A: NDArray[np.float64]
    b: NDArray[np.float64]
    senses: list[ConstraintSense]
    var_names: Optional[list[str]] = None
    is_maximize: bool = True

    def __post_init__(self) -> None:
        assert self.c.ndim == 1, "c must be 1D"
        assert self.A.ndim == 2, "A must be 2D"
        assert self.b.ndim == 1, "b must be 1D"
        assert self.A.shape[0] == self.b.shape[0], "A rows must match b"
        assert self.A.shape[1] == self.c.shape[0], "A cols must match c"
        assert len(self.senses) == self.A.shape[0], "senses must match A rows"
        if self.var_names is not None:
            assert len(self.var_names) == self.c.shape[0], "var_names must match c"

    @property
    def n_vars(self) -> int:
        return self.c.shape[0]

    @property
    def n_constraints(self) -> int:
        return self.A.shape[0]

    def __repr__(self) -> str:
        sense_str = "MAX" if self.is_maximize else "MIN"
        lines = [f"LPProblem ({sense_str}): {self.n_vars} vars, {self.n_constraints} constraints"]
        lines.append(f"  c = {self.c}")
        lines.append(f"  A = {self.A}")
        lines.append(f"  b = {self.b}")
        return "\n".join(lines)


@dataclass
class SolvedProblem:
    """Complete state of an LP after solving to optimality.

    This is the core data structure for sensitivity analysis.
    It holds the final basis information from the simplex solver.

    Attributes:
        problem: The original LP problem.
        status: 'optimal', 'infeasible', 'unbounded'.
        optimal_value: Z* — optimal objective value.
        
        # Basis information
        basis_indices: Indices of basic variables (in the augmented system).
        basic_values: x_B — values of basic variables.
        non_basic_indices: Indices of non-basic variables.
        
        # Inverse basis
        B_inv: B⁻¹ — inverse of the optimal basis matrix.
        
        # Dual variables / shadow prices
        pi: π — π = c_Bᵀ B⁻¹.
        
        # Reduced costs
        reduced_costs: c̄ — full vector of reduced costs.
        
        # Full solution vector (including slack/excess/artificial)
        full_solution: Solution values for ALL columns in augmented system.
        
        # Augmented matrix info
        A_full: Full augmented constraint matrix [A | S | E | A_art].
        c_full: Full objective vector for augmented system.
        n_original: Number of original decision variables.
        n_slack: Number of slack variables added.
        n_excess: Number of excess variables added.
        n_artificial: Number of artificial variables added.
    """

    problem: LPProblem
    status: str  # 'optimal' | 'infeasible' | 'unbounded'
    optimal_value: float

    basis_indices: list[int]
    basic_values: NDArray[np.float64]
    non_basic_indices: list[int]

    B_inv: NDArray[np.float64]
    pi: NDArray[np.float64]
    reduced_costs: NDArray[np.float64]
    full_solution: NDArray[np.float64]

    A_full: NDArray[np.float64]
    c_full: NDArray[np.float64]
    n_original: int
    n_slack: int
    n_excess: int
    n_artificial: int

    # Optional: ranging results (populated later by analysis functions)
    obj_ranges: Optional[list[ObjRange]] = None
    rhs_ranges: Optional[list[RHSRange]] = None

    @property
    def is_optimal(self) -> bool:
        return self.status == "optimal"

    @property
    def n_total_cols(self) -> int:
        return self.A_full.shape[1]

    @property
    def variable_names(self) -> list[str]:
        """Return names for all columns in the augmented system."""
        names: list[str] = []
        # Original variables
        if self.problem.var_names is not None:
            names.extend(self.problem.var_names)
        else:
            names.extend([f"x{i+1}" for i in range(self.n_original)])

        # Slack variables (from <= constraints)
        slack_count = 0
        for sense in self.problem.senses:
            if sense == ConstraintSense.LE:
                slack_count += 1
                names.append(f"s{slack_count}")

        # Excess variables (from >= constraints)
        excess_count = 0
        for sense in self.problem.senses:
            if sense == ConstraintSense.GE:
                excess_count += 1
                names.append(f"e{excess_count}")

        # Artificial variables (from >= or = constraints)
        art_count = 0
        for sense in self.problem.senses:
            if sense in (ConstraintSense.GE, ConstraintSense.EQ):
                art_count += 1
                names.append(f"a{art_count}")

        return names

    def variable_name(self, col_idx: int) -> str:
        """Name of a column by its index in the augmented system."""
        return self.variable_names[col_idx]


@dataclass
class ObjRange:
    """Allowable range for an objective function coefficient.

    Attributes:
        var_index: Index of the variable (in original var list).
        var_name: Name of the variable.
        current_coef: Current value of cⱼ.
        allow_decrease: How much cⱼ can decrease.
        allow_increase: How much cⱼ can increase.
        lower_bound: Lower bound of allowable range.
        upper_bound: Upper bound of allowable range.
        is_basic: Whether the variable is basic in the optimal solution.
    """

    var_index: int
    var_name: str
    current_coef: float
    allow_decrease: float
    allow_increase: float
    lower_bound: float
    upper_bound: float
    is_basic: bool


@dataclass
class RHSRange:
    """Allowable range for a right-hand side value.

    Attributes:
        constraint_index: Index of the constraint (row).
        current_rhs: Current value of bᵢ.
        shadow_price: Dual variable / shadow price for this constraint.
        allow_decrease: How much bᵢ can decrease.
        allow_increase: How much bᵢ can increase.
        lower_bound: Lower bound of allowable range.
        upper_bound: Upper bound of allowable range.
    """

    constraint_index: int
    current_rhs: float
    shadow_price: float
    allow_decrease: float
    allow_increase: float
    lower_bound: float
    upper_bound: float


@dataclass
class NewVariableRequest:
    """A proposed new variable (new product/activity) to evaluate.

    Attributes:
        name: Name of the new variable.
        coefs: Coefficients in each constraint (A_new vector, length m).
        obj_coef: Objective coefficient (c_new).
    """

    name: str
    coefs: NDArray[np.float64]
    obj_coef: float


@dataclass
class NewVariableResult:
    """Result of evaluating whether to add a new variable.

    Attributes:
        request: The original new variable proposal.
        reduced_cost: c̄_new — reduced cost of the new variable.
        enters_basis: True if reduced_cost > 0 (for max), meaning it should enter.
        current_value: Value of the new variable in the current solution (0).
        dual_contribution: πᵀ A_new — worth of resources consumed.
        profitable: Whether the new variable is profitable (enters basis).
    """

    request: NewVariableRequest
    reduced_cost: float
    enters_basis: bool
    current_value: float
    dual_contribution: float
    profitable: bool


@dataclass
class NewConstraintResult:
    """Result of evaluating whether a new constraint cuts the current solution.

    Attributes:
        name: Name/description of the new constraint.
        left_hand_side: A_new @ current_solution.
        right_hand_side: b_new.
        is_satisfied: True if current solution satisfies the constraint.
        violation: How much the constraint is violated (if not satisfied).
    """

    name: str
    left_hand_side: float
    right_hand_side: float
    is_satisfied: bool
    violation: float
