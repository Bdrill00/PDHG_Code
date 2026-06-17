import numpy as np
from cyipopt import Problem as IpoptProblem
import time
class _LP:
        def __init__(self, c, Aeq, beq, Aineq, bineq):
            self.c = np.asarray(c)
            self.Aeq = np.asarray(Aeq)
            self.beq = np.asarray(beq)
            self.Aineq = np.asarray(Aineq)
            self.bineq = np.asarray(bineq)
            A_all = np.vstack([Aeq, Aineq])
            self.jac_rows, self.jac_cols = np.nonzero(A_all)
            self.jac_vals = A_all[self.jac_rows, self.jac_cols]
            tril_r, tril_c = np.tril_indices(c.size)
            self.h_rows, self.h_cols = tril_r, tril_c
        def objective(self, x):        return float(self.c @ x)
        def gradient(self, x):         return self.c
        def constraints(self, x):      return np.hstack([self.Aeq @ x - self.beq, self.Aineq @ x - self.bineq])
        def jacobian(self, x):         return self.jac_vals
        def jacobianstructure(self):   return self.jac_rows, self.jac_cols
        def hessianstructure(self):    return self.h_rows, self.h_cols
        def hessian(self, x, l, s):    return np.zeros_like(self.h_rows, dtype=float)
        def compare_PDHG(self,c2, A2, C2, xl2, xu2, x, alpha, prob, obj2, t_pdhg, n_its):
            c2 = np.asarray(c2)
            A2 = np.asarray(A2)
            C2 = np.asarray(C2)
            xl2 = np.asarray(xl2)
            xu2 = np.asarray(xu2)
            x = np.asarray(x)
            alpha = float(np.asarray(alpha))
            obj2 = float(np.asarray(obj2))
            m_eq, m_ineq = A2.shape[0], C2.shape[0]
            m_total = m_eq + m_ineq
            cl = np.hstack([np.zeros(m_eq), -np.inf * np.ones(m_ineq)])
            cu = np.zeros(m_total)
            nlp = IpoptProblem(n=c2.size, m=m_total, problem_obj=prob,
                            lb=xl2, ub=xu2, cl=cl, cu=cu)
            nlp.add_option("print_level", 0)
            nlp.add_option("tol", 1e-8)

            x0_ipopt = np.clip(np.zeros_like(c2), xl2, xu2)
            t_ipopt_start = time.perf_counter()
            x_ipopt, ipopt_info = nlp.solve(x0_ipopt)
            t_ipopt_end = time.perf_counter()
            t_ipopt = t_ipopt_end - t_ipopt_start
            print(f"IPOPT wall time: {t_ipopt:.4f} s")
            obj_ref    = obj2 / alpha
            obj_pdhg   = np.dot(c2, x) / alpha
            obj_ipopt  = np.dot(c2, x_ipopt) / alpha
            gap_pdhg   = abs(obj_pdhg  - obj_ref)
            gap_ipopt  = abs(obj_ipopt - obj_ref)
            faster  = "PDHG"  if t_pdhg  < t_ipopt  else "IPOPT"
            closer  = "PDHG"  if gap_pdhg < gap_ipopt else "IPOPT"
            print(f"\n--- Speed comparison ({n_its} PDHG iterations) ---")
            print(f"  Reference (GLPK) obj : {obj_ref:.6f}")
            print(f"  PDHG  : {t_pdhg:.4f} s  |  obj = {obj_pdhg:.6f}  |  gap = {gap_pdhg:.2e}")
            print(f"  IPOPT : {t_ipopt:.4f} s  |  obj = {obj_ipopt:.6f}  |  gap = {gap_ipopt:.2e}")
            print(f"  --> {faster} was faster by {abs(t_pdhg - t_ipopt):.4f} s")
            print(f"  --> {closer} was closer to optimal (gap diff = {abs(gap_pdhg - gap_ipopt):.2e})")