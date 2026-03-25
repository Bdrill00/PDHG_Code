# PDLP-Style Diagnostics for the Current LP Formulation

## Problem Form

The LP solved by this solver is:

$$
\min_x \; c^\top x
$$

subject to:

$$
Ax = b, \qquad Gx \le h, \qquad \ell \le x \le u.
$$

Variable mapping in the code:

| Math symbol | Code key            | File |
|-------------|---------------------|------|
| $A$         | `mat_dict['A']`     | `pdhg_func_2.py` |
| $G$         | `mat_dict['Ahat']`  | `pdhg_func_2.py` |
| $b$         | `mat_dict['b']`     | `pdhg_func_2.py` |
| $h$         | `mat_dict['bhat']`  | `pdhg_func_2.py` |
| $c$         | `mat_dict['Objective']` | `pdhg_func_2.py` |
| $\ell, u$   | `mat_dict['lowers']`, `mat_dict['uppers']` | `pdhg_func_2.py` |

---

## Stage 1 — Exact Residual and Gap Formulas

### Primal Residuals

**Equality residual:**
$$
r_{\mathrm{eq}}(x) = Ax - b
$$

**Inequality violation:**
$$
r_{\mathrm{ineq}}(x) = \max(Gx - h,\; 0)
$$

**Box constraint violation:**
$$
r_{\mathrm{box}}(x) =
\begin{bmatrix}
\max(\ell - x,\; 0) \\
\max(x - u,\; 0)
\end{bmatrix}
$$

**Combined primal infeasibility score:**
$$
\|r_p\| = \sqrt{
\|Ax - b\|_2^2 +
\|\max(Gx - h, 0)\|_2^2 +
\|\max(\ell - x, 0)\|_2^2 +
\|\max(x - u, 0)\|_2^2
}
$$

The current solver (`pdhg_func_2.py`) only checks the first two pieces, and does not normalize them.

---

### Dual Residual (KKT Stationarity)

For the LP with equality multipliers $\lambda \in \mathbb{R}^m$, inequality multipliers $\mu \ge 0$, and bound multipliers $\alpha \ge 0$ (upper bound), $\beta \ge 0$ (lower bound), the KKT stationarity condition is:

$$
c + A^\top \lambda + G^\top \mu + \alpha - \beta = 0
$$

So the dual residual is:
$$
r_d(x, \lambda, \mu, \alpha, \beta) = c + A^\top \lambda + G^\top \mu + \alpha - \beta
$$

**Important:** In the current simplified solver, `mu1` and `mu2` (the bound duals $\alpha$ and $\beta$) are initialized to zero and **never updated**. So in practice the solver is computing only the reduced dual residual:

$$
r_d^{\mathrm{reduced}}(x, \lambda, \mu) = c + A^\top \lambda + G^\top \mu
$$

This is incomplete and means dual feasibility is not being properly enforced or checked.

---

### Duality Gap

**Primal objective:**
$$
p(x) = c^\top x
$$

**LP dual objective:**
$$
d(\lambda, \mu, \alpha, \beta) = b^\top \lambda + h^\top \mu + u^\top \alpha - \ell^\top \beta
$$

with $\mu, \alpha, \beta \ge 0$ and dual feasibility $c + A^\top \lambda + G^\top \mu + \alpha - \beta = 0$ satisfied.

**Duality gap:**
$$
\mathrm{gap} = p(x) - d(\lambda, \mu, \alpha, \beta)
$$

At optimality, $\mathrm{gap} = 0$.

**Note:** Since bound duals $\alpha, \beta$ are not tracked in the current solver, the exact LP duality gap cannot be computed from the current iterate data alone. A reduced gap can still be reported using:
1. Primal objective: $c^\top x$
2. Primal infeasibility: $\|r_p\|$
3. Reduced stationarity residual: $\|c + A^\top \lambda + G^\top \mu\|$

---

## Summary of What the Current Solver Has vs What PDLP Expects

| Metric | Current solver | PDLP standard |
|--------|---------------|---------------|
| Equality residual $\|Ax - b\|$ | Yes (unnormalized) | Yes (normalized) |
| Inequality violation $\|\max(Gx-h,0)\|$ | Yes (unnormalized) | Yes (normalized) |
| Box violation | No | Yes |
| Dual residual $\|r_d\|$ | No | Yes (normalized) |
| Duality gap | No | Yes |
| Primal step norm | Yes | Used for restart, not stopping |

---

## Next Steps

- **Stage 2:** Patch `pdhg_func_2.py` to print PDLP-style diagnostics (primal residual, dual residual, reduced gap) each iteration without changing the core update rule.
- **Stage 3:** Update `Test_02.py` to include both the feasible reference point and a verified LP-optimal solution for proper validation.
