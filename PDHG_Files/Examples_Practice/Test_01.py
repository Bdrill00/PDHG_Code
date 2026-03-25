import pyomo.environ as pyo
import numpy as np

# ----------------------------
# Data
# ----------------------------
A = np.array([
    [1, 1, 1],
    [2, -1, 0],
    [0, 1, -1]
], dtype=float)

b = np.array([3, 1, 0], dtype=float)

G = np.array([
    [-1, 0, 0],
    [0, -1, 0],
    [0, 0, -1]
], dtype=float)

h = np.array([0, 0, 0], dtype=float)

c = np.array([1, 2, 3], dtype=float)

# ----------------------------
# Model
# ----------------------------
m = pyo.ConcreteModel()

n = 3
m.N = pyo.RangeSet(0, n-1)
m.E = pyo.RangeSet(0, 2)
m.I = pyo.RangeSet(0, 2)

m.x = pyo.Var(m.N)

# Objective
m.obj = pyo.Objective(
    expr=sum(c[j]*m.x[j] for j in m.N),
    sense=pyo.minimize
)

# Ax = b
def eq_rule(m, i):
    return sum(A[i,j]*m.x[j] for j in m.N) == b[i]
m.eq = pyo.Constraint(m.E, rule=eq_rule)

# Gx <= h
def ineq_rule(m, i):
    return sum(G[i,j]*m.x[j] for j in m.N) <= h[i]
m.ineq = pyo.Constraint(m.I, rule=ineq_rule)

# ----------------------------
# Solve
# ----------------------------
solver = pyo.SolverFactory("ipopt")
solver.solve(m, tee=True)

x_opt = np.array([pyo.value(m.x[j]) for j in m.N])
obj_val = pyo.value(m.obj)

print("\nOptimal x =", x_opt)
print("Objective =", obj_val)
