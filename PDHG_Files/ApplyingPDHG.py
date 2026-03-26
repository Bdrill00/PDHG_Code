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
    
(
    mat_dict,
    dict_4_bus,
    stacked,
    variables,
    num_nodes,
    positions,
    phases
) = init_4_bus()

# next
K = jnp.vstack([mat_dict['A'], mat_dict['Ahat']])
new_mat_dict = preconditioner(K, mat_dict)

c  = np.array(new_mat_dict['Objective'])
A  = np.array(new_mat_dict['A'])
b  = np.array(new_mat_dict['b'])
C  = np.array(new_mat_dict['Ahat'])
d  = np.array(new_mat_dict['bhat'])
xl = np.array(new_mat_dict['lowers'])
xu = np.array(new_mat_dict['uppers'])

history = {}
Lag, xv, lambda_, mew, stuff_change, count_ = pdhg_fun_2(
    new_mat_dict,
    nsteps=10000,
    history=history,
)
x_solution = xv

if 'D2' in new_mat_dict:
    D2 = new_mat_dict['D2']
    x_solution = D2 @ xv.reshape(-1,1) 

print(x_solution)

print(count_)
obj_change = stuff_change[:, 0]
del_lam = stuff_change[:, 1]
del_mew = stuff_change[:, 2]
# print(stuff_change)
x_value = np.ones(100) * np.array(stacked[positions["Mc_Vars"][0] + 6])
lowerzr = np.ones(100)
print("end")
stp = {
    "Lagrangian": Lag,
    "x_value": xv,
    "del_lam": del_lam,
    "del_mew": del_mew,
    "history": history,
}
plot_pdhg_history(history, output_dir=PLOTS_DIR)
