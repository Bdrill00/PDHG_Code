import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from PDHG_Files.Examples_Practice.Test_02 import practice_prob
from PDHG_Files.Scripts.Preconditioning import preconditioner
from PDHG_Files.Scripts.pdhg_func_2 import pdhg_fun_2

m = practice_prob()
K = jnp.vstack([m['A'], m['Ahat']])
pm = preconditioner(K, m)

print("iter  | eq_res   | ineq_max | dual_res | gap      | obj")
print("-" * 65)

Lag, xv, xv_avg, lam, mew, stuff, count = pdhg_fun_2(
    pm, nsteps=10000, tol_eq=1e-8, tol_ineq=1e-8, tol_step=1e-9, print_freq=1000
)

x = (pm['D2'] @ xv).reshape(-1, 1)
c = m['Objective']

print("-" * 65)
print("--- Final (mapped back to original space) ---")
print(f"  count:       {count}")
print(f"  x:           {x.ravel()}")
print(f"  eq_res:      {float(jnp.linalg.norm(m['A'] @ x - m['b'])):.3e}")
print(f"  ineq_max:    {float(jnp.max(m['Ahat'] @ x - m['bhat'])):.3e}")
print(f"  obj:         {float((c.T @ x).squeeze()):.6f}")
print(f"  obj_LP_opt:  {float((c.T @ m['Optimal_LP']).squeeze()):.6f}")
print(f"  dual_res:    {float(stuff[count-1, 3]):.3e}")
print(f"  gap:         {float(stuff[count-1, 4]):.3e}")
