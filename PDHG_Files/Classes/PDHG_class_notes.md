# PDHG Class Notes

This note explains what the solver in `PDHG_class.py` is doing and what the step-size variables mean.

## Problem being solved

The class is trying to solve a linearly constrained optimization problem of the form

$$
\min_x \; c^T x + c_0
$$

subject to

$$
A x = b,
$$

$$
C x \le d,
$$

and box bounds

$$
x_l \le x \le x_u.
$$

In the code, these are the preconditioned arrays `c2`, `A2`, `b2`, `C2`, `d2`, `xl2`, and `xu2`.

## Main variables

- `x`: primal decision vector.
- `lam`: dual multipliers for the equality constraints `A2 @ x = b2`.
- `mu`: dual multipliers for the inequality constraints `C2 @ x <= d2`.

## What `etar` is

`etar` is an extra primal correction step size on the equality-constraint residual. It is not a standard variable from the LP itself. In this implementation it scales the term

$$
2 A^T (A x - b),
$$

which is the gradient of the quadratic penalty

$$
\|A x - b\|_2^2.
$$

So `etar` controls how aggressively the primal update pushes `x` back toward satisfying the equality constraints.

Interpretation:

- If `etar` is larger, the method penalizes equality-constraint violation more strongly.
- If `etar` is smaller, the method behaves more like a basic primal-dual step with weaker residual correction.

This makes the method closer to a PDHG-style method with an added quadratic penalty on the equality residual, not a bare textbook PDHG update.

## What the other step sizes do

- `etap`: primal step size. It scales the descent step on `x`.
- `etad`: dual step size. It scales the ascent steps for `lam` and `mu`.

All three are initialized to `0.1` and are multiplied each iteration by `0.99995`, so the method slowly reduces its step sizes over time.

## Update loop

At each iteration, the class performs these updates.

### 1. Primal update

The code line is

```python
self.x = self.x - self.etap * (self.c2 + (self.A2.T @ self.lam + self.C2.T @ self.mu).T) - self.etar * (2 * (self.A2 @ self.x - self.b2).T @ self.A2).T
```

Conceptually this is

$$
x^{k+1/2} = x^k - \eta_p \left(c + A^T \lambda^k + C^T \mu^k\right) - \eta_r \cdot 2 A^T (A x^k - b).
$$

The three pieces are:

- `c`: the objective gradient.
- `A^T lam + C^T mu`: the dual feedback from the constraints.
- `2 A^T (A x - b)`: the equality-residual penalty gradient.

### 2. Box projection

```python
self.x = np.clip(self.x, self.xl2, self.xu2)
```

This projects `x` back into the lower and upper bounds.

### 3. Hard assignment of the first six entries

```python
self.x[0:6] = self.b2[0:6]
```

This forcibly pins the first six components of `x`. That means those entries are not just guided by the optimizer; they are overwritten every iteration. If those entries represent fixed states or slack/reference values, this is enforcing them directly.

### 4. Equality dual update

```python
self.lam = self.lam + self.etad * (self.A2 @ self.x - self.b2)
```

This is a dual ascent step on the equality residual:

$$
\lambda^{k+1} = \lambda^k + \eta_d (A x^{k+1} - b).
$$

### 5. Inequality dual update

```python
self.mu = self.mu + self.etad * (self.C2 @ self.x - self.d2)
self.mu = np.maximum(self.mu, 0.0)
```

This is the corresponding dual ascent step for inequality constraints, followed by projection onto the nonnegative orthant:

$$
\mu^{k+1} = \max\left(0, \mu^k + \eta_d (C x^{k+1} - d)\right).
$$

The nonnegativity is required because these are multipliers for `<=` constraints.

### 6. Residual tracking

```python
pr = np.linalg.norm(self.A2 @ self.x - self.b2) + np.linalg.norm(np.maximum(self.C2 @ self.x - self.d2, 0.0))
```

This stores a simple primal infeasibility measure:

- equality residual norm `||A x - b||`
- plus inequality violation norm `||max(C x - d, 0)||`

### 7. Step-size decay and history logging

The code shrinks `etar`, `etap`, and `etad`, then records:

- `L_hist[ii]`: current objective value scaled back by `alpha`
- `pr_hist[ii]`: current primal residual measure

## Practical meaning of `etar`

If you are tuning the method, `etar` mainly affects how hard the primal variable reacts to equality mismatch.

- Too small: equality feasibility may improve slowly.
- Too large: the primal step can become unstable or overreact.

Because the algorithm also has `lam` updating from the same equality residual, `etar` and `etad` both influence how quickly equality constraints are enforced, but in different ways:

- `etar` acts directly on the primal update.
- `etad` acts indirectly through the dual variables.

## One important caveat

The method name is `PDHG`, but this implementation includes an extra residual-penalty term and a manual overwrite of `x[0:6]`. So it is best understood as a custom PDHG-like solver for this problem, not a minimal textbook PDHG implementation.