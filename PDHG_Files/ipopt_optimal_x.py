import numpy as np
from cyipopt import Problem

from Scripts.four_bus_deets import init_4_bus
from Scripts.Preconditioning import preconditioner


class LinearConstrainedProblem:
    def __init__(self, c, Aeq, beq, Aineq, bineq):
        self.c = c
        self.Aeq = Aeq
        self.beq = beq
        self.Aineq = Aineq
        self.bineq = bineq

        self.m_eq = Aeq.shape[0]
        self.m_ineq = Aineq.shape[0]
        self.n = c.size

        self.A_all = np.vstack([Aeq, Aineq])
        self.jac_rows, self.jac_cols = np.nonzero(self.A_all)
        self.jac_vals = self.A_all[self.jac_rows, self.jac_cols]

        tril_rows, tril_cols = np.tril_indices(self.n)
        self.h_rows = tril_rows
        self.h_cols = tril_cols

    def objective(self, x):
        return float(self.c @ x)

    def gradient(self, x):
        return self.c

    def constraints(self, x):
        eq = self.Aeq @ x - self.beq
        ineq = self.Aineq @ x - self.bineq
        return np.hstack([eq, ineq])

    def jacobian(self, x):
        return self.jac_vals

    def jacobianstructure(self):
        return self.jac_rows, self.jac_cols

    def hessianstructure(self):
        return self.h_rows, self.h_cols

    def hessian(self, x, lagrange, obj_factor):
        return np.zeros_like(self.h_rows, dtype=float)


def main():
    mat_dict, *_ = init_4_bus()
    K = np.vstack([np.asarray(mat_dict["A"]), np.asarray(mat_dict["Ahat"])])
    mat = preconditioner(K, mat_dict)
    D2 = np.asarray(mat["D2"])

    c = np.asarray(mat["Objective"]).reshape(-1)
    Aeq = np.asarray(mat["A"])
    beq = np.asarray(mat["b"]).reshape(-1)
    Aineq = np.asarray(mat["Ahat"])
    bineq = np.asarray(mat["bhat"]).reshape(-1)

    lb = np.asarray(mat["lowers"]).reshape(-1)
    ub = np.asarray(mat["uppers"]).reshape(-1)

    n = c.size
    x0 = np.clip(np.ones(n), lb, ub)

    problem = LinearConstrainedProblem(c, Aeq, beq, Aineq, bineq)
    m = problem.m_eq + problem.m_ineq

    cl = np.hstack([np.zeros(problem.m_eq), -np.inf * np.ones(problem.m_ineq)])
    cu = np.zeros(m)

    nlp = Problem(
        n=n,
        m=m,
        problem_obj=problem,
        lb=lb,
        ub=ub,
        cl=cl,
        cu=cu,
    )
    nlp.add_option("print_level", 0)
    nlp.add_option("max_iter", 5000)
    nlp.add_option("tol", 1e-8)

    x_opt, info = nlp.solve(x0)
    x_opt_d2 = D2 @ x_opt

    obj = c @ x_opt
    eq_res = np.linalg.norm(Aeq @ x_opt - beq)
    ineq_viol = np.max(np.maximum(0.0, Aineq @ x_opt - bineq))

    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print("\n=== IPOPT Solve Summary ===")
    print(f"status: {info.get('status')} ({info.get('status_msg', '').decode() if isinstance(info.get('status_msg'), bytes) else info.get('status_msg')})")
    print(f"objective c^T x: {obj:.10f}")
    print(f"||A x - b||_2: {eq_res:.3e}")
    print(f"max(Ahat x - bhat, 0): {ineq_viol:.3e}")
    print("x_opt (preconditioned variable):")
    print(x_opt)
    print("x_opt mapped with D2 (for reference):")
    print(x_opt_d2)


if __name__ == "__main__":
    main()