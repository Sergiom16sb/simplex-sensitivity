# Sensitivity Analysis for Linear Programming

A Python library for **post-optimal analysis** of Linear Programming problems. Once an LP is solved with the Simplex method, this toolkit answers:

> *"What happens to the optimal solution if the data changes?"*

Without re-solving the entire problem from scratch.

Built for the Operations Research course — relies on **NumPy** for linear algebra and **tabulate** for formatted reports.

---

## Table of Contents

- [The Algorithm at a Glance](#the-algorithm-at-a-glance)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Quick Start](#quick-start)
- [CLI Usage](#cli-usage)
- [Library Usage](#library-usage)
  - [Solving an LP](#solving-an-lp)
  - [Objective Coefficient Ranging](#objective-coefficient-ranging)
  - [RHS Ranging](#rhs-ranging)
  - [New Variable Evaluation](#new-variable-evaluation)
  - [New Constraint Evaluation](#new-constraint-evaluation)
- [Running Tests](#running-tests)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Dependencies](#dependencies)

---

## The Algorithm at a Glance

### What is Sensitivity Analysis?

After solving a Linear Program, the **optimal tableau** contains all the information needed to analyze how changes affect the solution. The key pieces are:

| Symbol | Meaning |
|---|---|
| `B` | Optimal basis matrix |
| `B⁻¹` | Basis inverse |
| `x_B = B⁻¹ b` | Basic solution values |
| `π = c_Bᵀ B⁻¹` | Shadow prices (dual variables) |
| `r̄ⱼ = cⱼ − πᵀ Aⱼ` | Reduced costs |
| `A`, `b`, `c` | Original problem data |

### The Four Questions

#### 1️⃣ Objective Coefficient Ranges (cⱼ)

*How much can a coefficient change without the optimal basis changing?*

- **Non-basic variable** (xⱼ = 0, r̄ⱼ ≤ 0):
  ```
  Δ ≤ −r̄ⱼ              (for maximization)
  cⱼ ∈ (−∞, cⱼ + |r̄ⱼ|]
  ```

- **Basic variable** (xⱼ > 0):
  Changes to cⱼ propagate to π, which affects ALL reduced costs. Bounds come from ensuring no reduced cost becomes positive:
  ```
  For each non-basic k:  r̄ₖ − Δ · (B⁻¹Aₖ)ᵢ ≤ 0
  ```

#### 2️⃣ Right-Hand Side Ranges (bᵢ)

*How much can a constraint's RHS change while keeping feasibility?*

The perturbed basic solution: `x_B' = x_B + Δ · B⁻¹[:,i]`

Feasibility requires `x_B' ≥ 0`, giving bounds for Δ from each basic variable:

```
If (B⁻¹)ₖᵢ > 0:  Δ ≥ −x_Bk / (B⁻¹)ₖᵢ    (lower bound)
If (B⁻¹)ₖᵢ < 0:  Δ ≤ −x_Bk / (B⁻¹)ₖᵢ    (upper bound)
```

#### 3️⃣ Adding a New Variable

*Should we introduce a new product/activity?*

Compute its reduced cost: `r̄_new = c_new − πᵀ A_new`

- If `r̄_new ≤ 0` (max problem) → not profitable, current solution remains optimal
- If `r̄_new > 0` → profitable, the new variable enters the basis

#### 4️⃣ Adding a New Constraint

*Does the current solution still satisfy a new constraint?*

Evaluate the current solution in the new constraint:
- If satisfied → solution remains optimal
- If violated → re-optimization needed (dual simplex)

---

## Project Structure

```
sensibilidad/
├── main.py                            # CLI entry point with examples
├── pyproject.toml                     # Project configuration (uv)
├── README.md                          # You are here
│
├── sensibilidad/                      # Library package
│   ├── __init__.py                    # Public API exports
│   ├── model.py                       # LPProblem, SolvedProblem, ObjRange, RHSRange, etc.
│   ├── simplex.py                     # Two-phase revised simplex solver
│   ├── obj_sensitivity.py             # Objective coefficient ranging
│   ├── rhs_sensitivity.py             # RHS ranging
│   ├── new_variable.py                # New variable & new constraint evaluation
│   └── report.py                      # Formatted report tables
│
├── tests/
│   └── test_sensitivity.py            # 10 unit tests
│
└── .venv/                             # Virtual environment (uv)
```

---

## Setup

### Prerequisites

- **Python ≥ 3.14**
- **uv** (fast Python package manager)

### Installation

```bash
# 1. Navigate to the project directory
cd /home/sergio/Documents/Escuela/Investigacion\ operaciones/sensibilidad

# 2. Create virtual environment and install dependencies
uv sync

# 3. Optional: activate the virtual environment
source .venv/bin/activate
```

That's it.

---

## Quick Start

```bash
# Run the insurance example (from the parcial)
uv run python main.py

# Run the timber/forestry example (with ≥ constraints)
uv run python main.py --example timber

# Show simplex solver iterations
uv run python main.py --verbose
```

### Example Output

```
============================================================
  OPTIMAL SOLUTION — SUMMARY
============================================================
  Z* = 3600.0000 (MAX)
  Status: optimal

  Decision variables:
    x₁ (riesgos) = 600.0000  [BASIC,  r̄ =  +0.0000]
    x₂ (hipotecas) = 300.0000  [BASIC,  r̄ =  +0.0000]

  Shadow prices (dual variables):
    y1 (constraint 1) =   1.0000
    y2 (constraint 2) =   0.0000
    y3 (constraint 3) =   1.0000

----------------------------------------------------------------------
  SENSITIVITY ANALYSIS — Objective Coefficients (cⱼ)
----------------------------------------------------------------------
+----------------+--------------+----------+-----------+-----------+-------------------+
|      Var       |  Current cⱼ  |  Status  |  Allow ↓  |  Allow ↑  |  Allowable range  |
+================+==============+==========+===========+===========+===================+
|  x₁ (riesgos)  |      5       |  basic   |     2     |     ∞     |    [3.00 , +∞]    |
| x₂ (hipotecas) |      2       |  basic   |     2     |   1.33    |   [0.00 , 3.33]   |
+----------------+--------------+----------+-----------+-----------+-------------------+

---------------------------------------------------------------------------
  SENSITIVITY ANALYSIS — Right-Hand Side (bᵢ)
---------------------------------------------------------------------------
+-------+--------------+-------------+-----------+-----------+---------------------+
|  RHS  |  Current bᵢ  |  Shadow πᵢ  |  Allow ↓  |  Allow ↑  |   Allowable range   |
+=======+==============+=============+===========+===========+=====================+
|  b1   |     2400     |      1      |    600    |  1000.00  | [1800.00 , 3400.00] |
|  b2   |     800      |      0      |    500    |     ∞     |    [300.00 , +∞]    |
|  b3   |     1200     |      1      |  666.67   |  400.00   | [533.33 , 1600.00]  |
+-------+--------------+-------------+-----------+-----------+---------------------+

  NEW VARIABLE: x₃ (seg. agrícola)
  ------------------------------------------------------------
  Reduced cost (r̄_new):            +2.0000
  ► SHOULD enter the basis (profitable).

  NEW CONSTRAINT: x₁ + x₂ ≤ 500
  ------------------------------------------------------------
  LHS (A_new @ x_current):  900.0000
  RHS (b_new):              500.0000
  ✗ VIOLATED (by 400.0000). Re-optimization needed.
```

---

## CLI Usage

```bash
python main.py [OPTIONS]
```

| Option | Description |
|---|---|
| `--example` | Choose example: `insurance` (default) or `timber` |
| `--verbose` | Show simplex solver iteration details |

### Examples

```bash
# Insurance example (from the parcial)
uv run python main.py

# Forestry example with ≥ constraints
uv run python main.py --example timber

# See simplex iterations step-by-step
uv run python main.py --verbose
```

---

## Library Usage

Import the library directly into your own Python scripts.

### Solving an LP

```python
import numpy as np
from sensibilidad.model import LPProblem, ConstraintSense
from sensibilidad.simplex import solve_lp

# Define a maximization problem
problem = LPProblem(
    c=np.array([5.0, 2.0]),                          # Objective coefficients
    A=np.array([[3.0, 2.0], [0.0, 1.0], [2.0, 0.0]]),  # Constraint matrix
    b=np.array([2400.0, 800.0, 1200.0]),             # RHS
    senses=[ConstraintSense.LE] * 3,                  # All ≤ constraints
    var_names=["x₁ (riesgos)", "x₂ (hipotecas)"],
    is_maximize=True,
)

# Solve
solved = solve_lp(problem)

if solved.is_optimal:
    print(f"Z* = {solved.optimal_value}")
    print(f"x  = {solved.full_solution[:2]}")
    print(f"π  = {solved.pi}")
```

### Objective Coefficient Ranging

```python
from sensibilidad.obj_sensitivity import analyze_obj_ranges

ranges = analyze_obj_ranges(solved)

for r in ranges:
    print(f"{r.var_name}: cⱼ ∈ [{r.lower_bound:.2f}, {r.upper_bound:.2f}]")
    print(f"  Allow ↓ {r.allow_decrease:.2f}, Allow ↑ {r.allow_increase:.2f}")
```

### RHS Ranging

```python
from sensibilidad.rhs_sensitivity import analyze_rhs_ranges

ranges = analyze_rhs_ranges(solved)

for r in ranges:
    print(f"Constraint {r.constraint_index + 1}: "
          f"bᵢ ∈ [{r.lower_bound:.2f}, {r.upper_bound:.2f}]")
    print(f"  Shadow price: {r.shadow_price:.4f}")
```

### New Variable Evaluation

```python
from sensibilidad.new_variable import evaluate_new_variable
from sensibilidad.model import NewVariableRequest

# Propose a new product
request = NewVariableRequest(
    name="x₃ (seguro agrícola)",
    coefs=np.array([1.0, 1.0, 1.0]),  # Resource consumption
    obj_coef=4.0,                       # Profit per unit
)

result = evaluate_new_variable(solved, request)

if result.enters_basis:
    print(f"{result.request.name} is PROFITABLE (r̄ = {result.reduced_cost:+.2f})")
else:
    print(f"{result.request.name} is NOT profitable")
```

### New Constraint Evaluation

```python
from sensibilidad.new_variable import evaluate_new_constraint

result = evaluate_new_constraint(
    solved,
    a_new=np.array([1.0, 1.0]),   # Coefficients
    b_new=500.0,                    # RHS
    sense="<=",
    name="x₁ + x₂ ≤ 500",
)

if result.is_satisfied:
    print("✓ Solution satisfies the new constraint")
else:
    print(f"✗ Violated by {result.violation:.2f}")
```

---

## Running Tests

```bash
uv run pytest tests/ -v
```

All **10 tests** cover:

| Test | What it verifies |
|---|---|
| `test_insurance_example_solves` | Insurance LP → optimal, x₁=600, x₂=300, Z=3600 |
| `test_timber_example_solves` | LP with ≥ constraints solves correctly |
| `test_obj_ranges_insurance` | Objective ranging produces valid bounds |
| `test_rhs_ranges_insurance` | RHS ranging produces valid bounds |
| `test_new_variable` | Reduced cost calculation for new variable |
| `test_new_constraint_satisfied` | Uncut constraint detection |
| `test_new_constraint_violated` | Violated constraint detection |
| `test_ge_constraint` | Minimization problem with ≥ constraints |
| `test_obj_ranges_nonbasic` | Non-basic variables have infinite lower bound |
| `test_infeasible_detection` | Infeasible problem detection |

```bash
uv run pytest tests/ -v --tb=short
```

---

## API Reference

### `LPProblem`

Represents a Linear Programming problem.

| Field | Type | Description |
|---|---|---|
| `c` | `NDArray[float64]` | Objective coefficients `(n,)` |
| `A` | `NDArray[float64]` | Constraint matrix `(m, n)` |
| `b` | `NDArray[float64]` | Right-hand side `(m,)` |
| `senses` | `list[ConstraintSense]` | Constraint directions (`LE`, `GE`, `EQ`) |
| `var_names` | `list[str] \| None` | Optional variable names |
| `is_maximize` | `bool` | `True` for max, `False` for min |

### `SolvedProblem`

Full solver output — the core data structure for sensitivity analysis.

| Field | Type | Description |
|---|---|---|
| `status` | `str` | `"optimal"`, `"infeasible"`, or `"unbounded"` |
| `optimal_value` | `float` | Z* |
| `basis_indices` | `list[int]` | Indices of basic variables |
| `basic_values` | `NDArray` | x_B values |
| `B_inv` | `NDArray` | Basis inverse |
| `pi` | `NDArray` | Shadow prices |
| `reduced_costs` | `NDArray` | Full reduced cost vector |
| `full_solution` | `NDArray` | Solution for ALL columns |

### Key Functions

| Function | Input | Output | Description |
|---|---|---|---|
| `solve_lp(problem)` | `LPProblem` | `SolvedProblem` | Two-phase revised simplex solver |
| `analyze_obj_ranges(solved)` | `SolvedProblem` | `list[ObjRange]` | Allowable ranges for cⱼ |
| `analyze_rhs_ranges(solved)` | `SolvedProblem` | `list[RHSRange]` | Allowable ranges for bᵢ |
| `evaluate_new_variable(solved, req)` | `SolvedProblem`, `NewVariableRequest` | `NewVariableResult` | Reduced cost analysis |
| `evaluate_new_constraint(solved, ...)` | `SolvedProblem` + constraint data | `NewConstraintResult` | Feasibility check |
| `print_summary(solved)` | `SolvedProblem` | stdout | Optimal solution summary |
| `print_obj_ranges(ranges)` | `list[ObjRange]` | stdout | cⱼ range table |
| `print_rhs_ranges(ranges)` | `list[RHSRange]` | stdout | bᵢ range table |
| `print_full_report(solved, ...)` | `SolvedProblem` + opt data | stdout | Complete report |

### Data Classes

| Class | Key Fields |
|---|---|
| `ObjRange` | `var_name`, `current_coef`, `allow_decrease`, `allow_increase`, `lower_bound`, `upper_bound`, `is_basic` |
| `RHSRange` | `constraint_index`, `current_rhs`, `shadow_price`, `allow_decrease`, `allow_increase`, `lower_bound`, `upper_bound` |
| `NewVariableRequest` | `name`, `coefs` (array), `obj_coef` |
| `NewVariableResult` | `request`, `reduced_cost`, `enters_basis`, `profitable` |
| `NewConstraintResult` | `name`, `left_hand_side`, `right_hand_side`, `is_satisfied`, `violation` |

### Enums

| Enum | Values |
|---|---|
| `ConstraintSense` | `LE` (≤), `GE` (≥), `EQ` (=) |

---

## Examples

### Insurance Problem (from the course parcial)

```
Max Z = 5x₁ + 2x₂
s.t.   3x₁ + 2x₂ ≤ 2400   (Processing)
        0x₁ + 1x₂ ≤ 800    (Administration)
        2x₁ + 0x₂ ≤ 1200   (Claims)
        x₁, x₂ ≥ 0
```

**Solution**: x₁ = 600, x₂ = 300, Z = 3600

**Sensitivity highlights**:
- c₁ (risk insurance profit) can drop to 3 without changing the basis
- b₁ (processing hours) can vary between 1800 and 3400
- A new agricultural insurance (c=4, consuming 1 hour of each resource) has a reduced cost of +2 — it IS profitable
- Adding a constraint `x₁ + x₂ ≤ 500` would cut the current solution

### Timber Problem

```
Max Z = 0.5x₁ + 0.3x₂ + 0.4x₃
s.t.   x₁ + x₂ + x₃ ≤ 10   (Production capacity)
       x₁ − x₂        ≤ 1    (Product balance)
                x₃    ≥ 2.5  (Minimum demand)
       x₁, x₂, x₃ ≥ 0
```

This example demonstrates ≥ constraints and excess/artificial variable handling.

---

## Dependencies

| Package | Version | Required? | Purpose |
|---|---|---|---|
| `numpy` | ≥ 2.x | ✅ Yes | Matrix operations, linear algebra |
| `tabulate` | ≥ 0.10.0 | ✅ Yes | Pretty-printed tables |
| `pytest` | ≥ 9.1.1 | ❌ Dev only | Unit testing |

### What about the simplex solver?

The solver is built from scratch using the **revised simplex method** with:
- **Two-phase method** for handling ≥ and = constraints
- **Eta matrix updates** for basis inverse maintenance
- **Periodic reinversion** for numerical stability

No external optimization libraries are used — only NumPy for basic matrix operations.

---

## License

Educational project — free to use, modify, and share for academic purposes.

---

*Part of the Operations Research coursework — "Investigación de Operaciones".*
