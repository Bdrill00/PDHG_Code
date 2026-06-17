import os

import pyomo.environ as pyo
import numpy as np


def solve_lp(c, c0, A, b, C, d, xl, xu):
    c = np.asarray(c).reshape(-1)
    c0 = float(np.asarray(c0))
    A = np.asarray(A)
    b = np.asarray(b).reshape(-1)
    C = np.asarray(C)
    d = np.asarray(d).reshape(-1)
    xl = np.asarray(xl).reshape(-1)
    xu = np.asarray(xu).reshape(-1)

    n = len(xl)
    m = pyo.ConcreteModel()
    m.idx = pyo.RangeSet(0, n - 1)
    m.x = pyo.Var(m.idx, bounds=lambda _, i: (xl[i], xu[i]))
    m.obj = pyo.Objective(expr=sum(c[i]*m.x[i] for i in m.idx) + c0, sense=pyo.minimize)
    m.eq = pyo.ConstraintList()
    for row in range(len(b)):
        m.eq.add(sum(A[row, i] * m.x[i] for i in m.idx) == b[row])
    m.ineq = pyo.ConstraintList()
    for row in range(len(d)):
        m.ineq.add(sum(C[row, i] * m.x[i] for i in m.idx) <= d[row])

    # --- Solve ---
    # os.environ.setdefault("GRB_LICENSE_FILE", "/home/bdrillin/gurobi.lic")
    solver = pyo.SolverFactory("gurobi")
    result = solver.solve(m, tee=True)

    print("\nStatus:", result.solver.termination_condition)
    x_opt = np.array([pyo.value(m.x[i]) for i in m.idx])
    print("Optimal x:", x_opt)
    print("Objective:", pyo.value(m.obj))
    
    return pyo.value(m.obj), x_opt