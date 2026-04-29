import numpy as np
from numpy.linalg import solve
import matplotlib.pyplot as plt
import math
import os
import sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import pyomo.environ as pyo

SCRIPT_DIR = os.path.dirname(os.path.abspath(__name__))
PLOTS_DIR = os.path.join(SCRIPT_DIR, "Plots")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
    
sys.path.insert(0, SCRIPT_DIR+"/PDHG_Files")

from Scripts.pdhg_func import *
from Scripts.pdhg_func_2 import *
from Scripts.plot_pdhg_history import plot_pdhg_history
from Stamp_functions.states import states
from Stamp_functions.bounds import McC_bounds, upper_lower

from Scripts.four_bus_deets import init_4_bus
from Scripts.Preconditioning import preconditioner

from Classes.Loads import Load
from Classes.Voltage_Sources import Generator
from Classes.Lines import Line
from Classes.Transformers import Transformer

def solve_lp(c, c0, A, b, C, d, xl, xu):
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
    solver = pyo.SolverFactory("glpk")   # swap for "gurobi", "cplex", etc.
    result = solver.solve(m, tee=True)

    print("\nStatus:", result.solver.termination_condition)
    x_opt = np.array([pyo.value(m.x[i]) for i in m.idx])
    print("Optimal x:", x_opt)
    print("Objective:", pyo.value(m.obj))
    
    return pyo.value(m.obj), x_opt
    
(
    mat_dict,
    dict_4_bus,
    stacked,
    variables,
    num_nodes,
    positions,
    phases
) = init_4_bus()

# solve the lp and get a benchmark solution
c0 = 0
c  = np.array(mat_dict['Objective'])
A  = np.array(mat_dict['A'])
b  = np.array(mat_dict['b'])
C  = np.array(mat_dict['Ahat'])
d  = np.array(mat_dict['bhat'])
xl = np.array(mat_dict['lowers'])
xu = np.array(mat_dict['uppers'])

obj = solve_lp(c, c0, A, b, C, d, xl, xu)

# Three part preconditioning: 1) scale the bounds on x to -1 < x < +1
mu_x = 0.5 * (xu + xl)
Ms_x = np.diag(0.5 * (xu - xl))

c0   = np.dot(c.flatten(), mu_x)
c1   = Ms_x@(c.flatten())
A1   =  A@Ms_x
b1   =  b.flatten() - A@mu_x 
C1   =  C@Ms_x
d1   =  d.flatten() - C@mu_x
xl1  = -np.ones_like(xl)
xu1  = +np.ones_like(xl)
obj1,xsol = solve_lp(c1, c0, A1, b1, C1, d1, xl1, xu1)

# 2) Do a left-diagonal scaling of all constraint matrices
# 3) Also, scale the objective function vector to 1
alpha = 1.0/np.max(c1)
Da = np.diag(1.0 / np.max(np.abs(A1), axis=1))
Dc = np.diag(1.0 / np.max(np.abs(C1), axis=1))

c2   = c1*alpha
A2 = Da@A1
b2 = Da@b1   
C2 = Dc@C1
d2 = Dc@d1
xl2  = xl1
xu2  = xu1

obj2, xsol = solve_lp(c2, c0, A2, b2, C2, d2, xl2, xu2)
print(obj2/alpha)

# now, test pdhg
x   = 0*np.ones_like(c2)
lam = np.zeros((A2.shape[0],1)).flatten()
mu  = np.zeros((C2.shape[0],1)).flatten()
etar = 0*0.1
etap = 0.1
etad = 0.1
n_its = 10000
pr_hist = np.zeros(n_its)
L_hist = np.zeros(n_its)

for ii in range(n_its):
    x = x - etap * (c2 + (A2.T @ lam + C2.T @ mu).T) - etar*(2*(A2@x-b2).T@A2).T
    x = np.clip(x, xl2, xu2)
    x[0:6] = b2[0:6]
    lam = lam + etad * (A2 @ x - b2)
    mu = mu + etad * (C2 @ x - d2)
    mu = np.maximum(mu, 0.0)
    pr = np.linalg.norm(A2 @ x - b2) + np.linalg.norm(np.maximum(C2 @ x - d2,0.0))                                          
    print(pr)
    print(np.dot(c2, x)/alpha)
    print()
    
    etar = etar*0.99999
    etap = etap*0.99999
    etad = etad*0.99999
    
    L_hist[ii] = np.dot(c2, x)/alpha
    pr_hist[ii] = pr
     
plt.figure()
plt.plot(L_hist[0:ii], label= 'pdhg objective')  
plt.plot(pr_hist[0:ii], label= 'primal residual')  
plt.plot(np.ones_like(L_hist[0:ii])*obj2/alpha, label= 'LP solution')
plt.xlabel('iterations')
plt.title('title')
plt.legend()
plt.grid(True)
                       
plt.savefig(os.path.join(SCRIPT_DIR, "pdhg_output.png"))

# %% ==============
def dualnorm(lam, mu):
    dn = (-np.linalg.norm(c2 + np.dot(lam, A2) + np.dot(mu,C2),ord=1) - np.dot(b2.flatten(), lam) - np.dot(d2.flatten(),mu))
    return dn

dn = dualnorm(lam, mu)
print(dn/alpha)


# %% let's also add in dual regualrization without any clipping
x   = 0*np.ones_like(c2)
lam = np.zeros((A2.shape[0],1)).flatten()
mu  = np.zeros((C2.shape[0],1)).flatten()
muL = np.zeros((x.shape[0],1)).flatten()
muU = np.zeros((x.shape[0],1)).flatten()

etar  = 0.001
etap  = 0.001
etad  = 0.001
n_its = 500000
pr_hist = np.zeros(n_its)
dn_hist = np.zeros(n_its)
L_hist  = np.zeros(n_its)

for ii in range(n_its):
    x = x - etap * (c2 + (A2.T @ lam + C2.T @ mu - muL + muU).T) - etar*(2*(A2@x-b2).T@A2).T - etar*(2*np.maximum(C2 @ x - d2,0.0).T@C2).T
    x[0:6] = b2[0:6]
    lam = lam + etad * (A2 @ x - b2) - etar*2*(c2+A2.T@lam + C2.T@mu - muL + muU).T@(A2.T)
    mu  = mu  + etad * (C2 @ x - d2) - etar*2*(c2+A2.T@lam + C2.T@mu - muL + muU).T@(C2.T)
    muL = muL + etad * (xl2 - x)     - etar*2*(c2+A2.T@lam + C2.T@mu - muL + muU).T*(-1)
    muU = muU + etad * (x - xu2)     - etar*2*(c2+A2.T@lam + C2.T@mu - muL + muU).T*(+1)
    
    mu  = np.maximum(mu, 0.0)
    muL = np.maximum(muL, 0.0)
    muU = np.maximum(muU, 0.0)
    
    x = np.clip(x, xl2-0.1, xu2+0.1)
    #x = np.clip(x, xl2-10, xu2+10)
    
    pr = np.linalg.norm(A2 @ x - b2) + np.linalg.norm(np.maximum(C2 @ x - d2,0.0))
    dr = np.linalg.norm(c2+A2.T@lam + C2.T@mu - muL + muU)                                  
    # print(pr,dr)
    dn_hist[ii] = dualnorm(lam, mu)/alpha
    print(dn_hist[ii])
    # print(np.linalg.norm(c2+A2.T@lam + C2.T@mu - muL + muU))
    # print(np.dot(c2, x)/alpha)
    print()
    
    #etar = etar*0.99999
    #etap = etap*0.99999
    #etad = etad*0.99999
    
    L_hist[ii] = np.dot(c2, x)/alpha
    pr_hist[ii] = pr
    
plt.figure()
plt.plot(dn_hist[0:ii], label= 'dual norm bound')  
#plt.plot(pr_hist[0:ii], label= 'primal residual')  
plt.plot(np.ones_like(L_hist[0:ii])*obj2/alpha, label= 'LP solution')
plt.xlabel('iterations')
plt.title('title')
plt.legend()
plt.grid(True)
                       
plt.savefig(os.path.join(SCRIPT_DIR, "pdhg_dualnorm2.png"))

# %%
# np.dot(c2,x)
# A2*x - b2 = 0
# C2*x - d2 \le 0
# xl2 \le x \le xu2

# %%
# Dual LP
#
# Primal:   min  c'x
#           s.t. A x = b          (multiplier: λ, free)
#                C x ≤ d          (multiplier: μ ≥ 0)
#                xl ≤ x ≤ xu      (multipliers: γ_l ≥ 0, γ_u ≥ 0)
#
# Dual:     max  -b'λ - d'μ + xl'γ_l - xu'γ_u
#           s.t. A'λ + C'μ - γ_l + γ_u = -c   (stationarity)
#                μ ≥ 0,  γ_l ≥ 0,  γ_u ≥ 0,   λ free

def solve_dual_lp(c, A, b, C, d, xl, xu):
    n = A.shape[1]
    m_eq   = A.shape[0]
    m_ineq = C.shape[0]

    mdl = pyo.ConcreteModel()
    mdl.lam_idx = pyo.RangeSet(0, m_eq   - 1)
    mdl.mu_idx  = pyo.RangeSet(0, m_ineq - 1)
    mdl.bnd_idx = pyo.RangeSet(0, n      - 1)

    mdl.lam = pyo.Var(mdl.lam_idx, within=pyo.Reals)
    mdl.mu  = pyo.Var(mdl.mu_idx,  within=pyo.NonNegativeReals)
    mdl.gl  = pyo.Var(mdl.bnd_idx, within=pyo.NonNegativeReals)
    mdl.gu  = pyo.Var(mdl.bnd_idx, within=pyo.NonNegativeReals)

    mdl.obj = pyo.Objective(
        expr=(
            - sum(b[i]  * mdl.lam[i] for i in mdl.lam_idx)
            - sum(d[j]  * mdl.mu[j]  for j in mdl.mu_idx)
            + sum(xl[k] * mdl.gl[k]  for k in mdl.bnd_idx)
            - sum(xu[k] * mdl.gu[k]  for k in mdl.bnd_idx)
        ),
        sense=pyo.maximize,
    )

    # stationarity: A'λ + C'μ - γ_l + γ_u = -c
    mdl.stat = pyo.ConstraintList()
    for k in range(n):
        mdl.stat.add(
            sum(A[i, k] * mdl.lam[i] for i in range(m_eq))
            + sum(C[j, k] * mdl.mu[j] for j in range(m_ineq))
            - mdl.gl[k] + mdl.gu[k]
            == -c[k]
        )

    solver = pyo.SolverFactory("glpk")
    result = solver.solve(mdl, tee=True)

    print("\nDual status:", result.solver.termination_condition)
    lam_opt = np.array([pyo.value(mdl.lam[i]) for i in mdl.lam_idx])
    mu_opt  = np.array([pyo.value(mdl.mu[j])  for j in mdl.mu_idx])
    gl_opt  = np.array([pyo.value(mdl.gl[k])  for k in mdl.bnd_idx])
    gu_opt  = np.array([pyo.value(mdl.gu[k])  for k in mdl.bnd_idx])
    dual_obj = pyo.value(mdl.obj)
    print("Dual objective:", dual_obj)
    return dual_obj, lam_opt, mu_opt, gl_opt, gu_opt

# %%
dual_obj, lam_opt, mu_opt, gl_opt, gu_opt = solve_dual_lp(c2, A2, b2, C2, d2, xl2, xu2)
print("Dual obj (rescaled):", dual_obj / alpha)

# %%
plt.figure()
plt.plot(lam - lam_opt)
plt.xlabel('index')
plt.title('PDHG λ vs dual LP λ')
plt.grid(True)
plt.savefig(os.path.join(SCRIPT_DIR, "lam_comparison.png"))


