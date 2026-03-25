import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from Scripts.init import initialization, init_func
from Stamp_functions.states import states
from Stamp_functions.bounds import McC_bounds, upper_lower
from Classes.Loads import Load
from Classes.Voltage_Sources import Generator
from Classes.Lines import Line
from Classes.Transformers import Transformer
from Stamp_functions.Stamp_equality import powerflow
from Stamp_functions.Stamp_ineq import McC_Load
from Stamp_functions.bounds import upper_lower
from Examples_Practice.Test_02 import practice_prob
import numpy as np
def init_4_bus():
    phases = ['a','b','c']
    stacked = initialization(phases)
    variables, num_nodes, positions= states(4,1,1,phases)
    tot_upper, tot_lower = McC_bounds(1)
    Zline = jnp.array([
    [0.4576+1.078j, 0.1559 +0.5017j, 0.1535+0.3849j],
    [0.1559+0.5017j, 0.4666+1.0482j, 0.158+0.4236j],
    [0.1535+0.3849j, 0.158+0.4236j, 0.4615+1.0651j]
    ])
    #This is setting up all my classes and inputting data
    gen_one = Generator('Node 1 Generator', 1, 12470, 3)
    line_one_two = Line('Line 1 to 2', 1, 2, 2000/5280, 3, Zline)
    line_three_four = Line('Line 3 to 4', 3, 4, 2500/5280, 3, Zline)
    nt_ratio = jnp.array(12470, dtype=jnp.float64) / jnp.array(4160, dtype=jnp.float64)
    zpu = jnp.array(0.01 + 0.06j, dtype=jnp.complex128)
    trans_two_three = Transformer('Transformer 2 to 3', 2, 3, 'Y-Y', nt_ratio, 6000000, 12470,zpu)
    load_4 = Load('Load 4', 4, [1800000, 1800000, 1800000], [0.9,0.9,0.9])
    
    dict_4_bus = {"gen_one": gen_one, "line_one_two": line_one_two,
                   "line_three_four": line_three_four, "trans_two_three": trans_two_three,
                   "load_4": load_4}
    MC_mat, b_mc = McC_Load(tot_upper, tot_lower, variables, phases, positions['Mc_Vars'], 4)
    init_vs, bees = init_func(1,phases,12470 / jnp.sqrt(3),variables)
    temp_mat = powerflow(num_nodes, variables, phases, positions)
    A_mat = jnp.vstack((init_vs,temp_mat))
    b_vec = jnp.vstack([bees,jnp.zeros((A_mat.shape[0]-6,1))])
    np.savetxt("/home/bdrillin/Research/Code/PDHG_Files/matrix.txt",
            np.asarray(temp_mat),
            fmt="%.6f")
    all_upper, all_lower = upper_lower(len(variables), positions)
    print(positions['Mc_Vars'])
    pos = positions['Mc_Vars'][0]+17
    e_x = jnp.zeros((A_mat.shape[1],1)).at[pos].set(1)
#     prob_model= {'A': A_mat, 'Ahat': MC_mat, 'b': b_vec, 'bhat': b_mc, 'uppers': all_upper, 'lowers': all_lower, 'Objective': e_x}
    
    prob_model = practice_prob()
    # cond_a = float(jnp.linalg.cond(prob_model['A']))
    # cond_g = float(jnp.linalg.cond(prob_model['Ahat']))
    # print(f"cond(A): {cond_a:.6e}")
    # print(f"cond(G): {cond_g:.6e}")
    return prob_model, dict_4_bus, stacked, variables, num_nodes, positions, phases
