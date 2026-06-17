#In this code, I am rewriting my previous code for readability in an effort to better debug the issues I am having using baron
#As of beginning this code, I am trying to relax the nonlinear constraints of the MINLP I would like to solve using McCormick 
#Currently, full linear relaxation of the nonlinear constraints due to the OPF and transformer selection is evaluated as Infeasible
#This should not be the case and I will delve into that in the proceeding code

from pyomo.environ import *
import pyomo.environ as pyo
import numpy as np
from numpy.linalg import solve
import matplotlib.pyplot as plt
import sympy as sp
from sympy import sqrt, atan, Function, lambdify, symbols, Matrix
import math
import re
import os
from glob import glob

#Build the path to the Results folder
results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Results'))
npz = sorted(glob(os.path.join(results_dir, "pdhg_run_*.npz")))[-1]
data = np.load(npz)

# Create a Pyomo model
model = ConcreteModel()

# --- System parameters ---
# Load is 1.8 MW at 0.9 pf lagging. QL is derived from S = P/pf and Q = S*sin(acos(pf))
PL = 1800000 #load real power (W)
QL = (PL/0.9)*math.sin(math.acos(0.9)) #load reactive power (VAR)

# Line-to-neutral voltages (RMS). VoltageH is the primary (high) side, VoltageL is the
# secondary (low) side rated line-to-line voltage used only for calculating transformer Zbase.
VoltageH = 12470/np.sqrt(3) #primary line-to-neutral voltage rms (V)
VoltageL = 4160 #secondary line-to-line voltage for Zbase calculation (V)
Vlower = 4160/np.sqrt(3) #secondary line-to-neutral voltage rms (V)
nt = 12470/4160 #ideal turns ratio (primary LN / secondary LL, consistent with model convention)
kVAt = 6000000 #transformer rating (VA)

# --- Source voltage (balanced three-phase, phasor form) ---
# Real parts: Vr = |V| * cos(theta), where theta = 0, -120, +120 deg for a, b, c phases
v1ra = VoltageH * math.cos(math.radians(0))
v1rb = VoltageH * math.cos(math.radians(-120))
v1rc = VoltageH * math.cos(math.radians(120))

# Imaginary parts: Vi = |V| * sin(theta)
v1ia = VoltageH * math.sin(math.radians(0))
v1ib = VoltageH * math.sin(math.radians(-120))
v1ic = VoltageH * math.sin(math.radians(120))

# Stored as column vectors so they stack cleanly into Xinit later
Vsr = np.array([
    [v1ra],
    [v1rb],
    [v1rc] 
])
Vsi = np.array([
    [v1ia],
    [v1ib],
    [v1ic]
])

# --- Initial guess vector (Xinit) ---
# Stack all variable initial values in the same order as var_order below:
#   V1r, V1i  -> primary bus 1 voltage (= source)
#   V2r, V2i  -> primary bus 2 voltage (≈ source, small drop across line 1-2)
#   V3r, V3i  -> secondary bus 3 voltage (= V2 / nt, stepped down by transformer)
#   V4r, V4i  -> secondary bus 4 voltage (≈ V3, small drop across line 3-4)
#   Islackr/i -> slack current injected at bus 1
#   Ixr/i     -> current entering transformer primary (bus 2)
#   I2xr/i    -> current leaving transformer secondary (bus 3), = nt * Ix
InitI = np.ones((3,1))  # placeholder 1 A per phase for all current variables
V4r0 = (1/nt) * Vsr
V4i0 = (1/nt) * Vsi
InitW = V4r0**2 + V4i0**2
InitZ1 = (PL * V4r0 + QL * V4i0) / InitW
InitZ2 = (PL * V4i0 - QL * V4r0) / InitW
Xinit = np.vstack((
    Vsr, Vsi,             # V1r, V1i
    Vsr, Vsi,             # V2r, V2i (same as V1 as flat-start)
    (1/nt)*Vsr, (1/nt)*Vsi,  # V3r, V3i (stepped down)
    (1/nt)*Vsr, (1/nt)*Vsi,  # V4r, V4i
    InitI, InitI,         # Islackr, Islacki
    InitI, InitI,         # Ixr, Ixi
    InitI, InitI,         # I2xr, I2xi
    InitZ1, InitZ2,       # z1, z2 (load-current components)
    InitW                 # W4 = V4r^2 + V4i^2
))
Xinit_flat = Xinit.flatten()  # flatten so we can slice by variable block index below

# --- Transformer impedance ---
# Zbase = V_LL^2 / S_rated  (ohms, secondary side)
ztbase = (VoltageL**2)/kVAt
# Per-unit leakage reactance (R+jX) for a typical distribution transformer
ztpu = 0.01+0.06j
# Actual impedance in ohms = Z_pu * Z_base
zt = ztpu*ztbase

# Three-phase diagonal impedance matrix (phases are assumed decoupled in this model)
# then inverted to get the admittance matrix. Gtr = conductance, Bti = susceptance.
zphase = np.array([ 
    [zt, 0, 0],
    [0, zt, 0],
    [0, 0, zt]
])
Yt = np.linalg.inv(zphase)
Gtr = Yt.real  # transformer conductance matrix (G in Y = G + jB)
Bti = Yt.imag  # transformer susceptance matrix 

# --- Line impedances ---
# Topology: bus1 --line12-- bus2 --transformer-- bus3 --line34-- bus4
# Zline is the per-mile, three-phase coupled impedance matrix (ohm/mile), Carson's equations
Zline = np.array([
 [0.4576+1.078j, 0.1559 +0.5017j, 0.1535+0.3849j],
 [0.1559+0.5017j, 0.4666+1.0482j, 0.158+0.4236j],
 [0.1535+0.3849j, 0.158+0.4236j, 0.4615+1.0651j]
])

# Line lengths in miles (given in feet, converted)
lineOne = 2000/5280  # line 1-2 length (miles)
lineTwo = 2500/5280  # line 3-4 length (miles)

# Total impedance = per-mile matrix * length
Zline12 = Zline*lineOne
R12 = Zline12.real  # resistance matrix, line 1-2
X12 = Zline12.imag  # reactance matrix, line 1-2
Zline34 = Zline*lineTwo

# Admittance matrices (inverted from impedance). Used in KCL nodal equations.
Yline12 = np.linalg.inv(Zline12)
Yline34 = np.linalg.inv(Zline34)

Gl12 = Yline12.real  # conductance, line 1-2
Bl12 = Yline12.imag  # susceptance, line 1-2

Gl34 = Yline34.real  # conductance, line 3-4
Bl34 = Yline34.imag  # susceptance, line 3-4

#This is going to be the length of the vector of variables defined after this (n=3 because we have three phases for each variable)
n = 3
model.n = pyo.RangeSet(0, 2)

# --- Pyomo decision variable declarations ---
# var_order must match the block ordering of Xinit_flat so that slicing by block index
# correctly aligns each variable with its initial value.
var_order = [
    "V1r", "V1i", "V2r", "V2i", "V3r", "V3i", "V4r", "V4i",
    "Islackr", "Islacki", "Ixr", "Ixi", "I2xr", "I2xi", "z1", "z2", "W4"
]

# Physical bound magnitudes per variable type (V for voltages, A for currents)
# These are wide enough to not cut off the feasible region for this network.
v_primary_lb = np.full(n, -9000.0)   # ~±sqrt(2)*VoltageH gives headroom
v_primary_ub = np.full(n, 9000.0)
v_secondary_lb = np.full(n, -3000.0) # ~±sqrt(2)*Vlower
v_secondary_ub = np.full(n, 3000.0)
i_lb = np.full(n, -2000.0)
i_ub = np.full(n, 2000.0)
w_lb = np.full(n, 1.0)
w_ub = np.full(n, 18_000_000.0)

lb_tight = data["new_lowers_original"][6:30]   # shape (n_pdhg_vars,)
ub_tight = data["new_uppers_original"][6:30] 
print(len(lb_tight))
lb_all = np.concatenate([
    v_primary_lb, v_primary_lb, lb_tight,   
    i_lb, i_lb, i_lb, i_lb, i_lb, i_lb, w_lb
])
ub_all = np.concatenate([
    v_primary_ub, v_primary_ub, ub_tight,  
    i_ub, i_ub, i_ub, i_ub, i_ub, i_ub, w_ub   
])

# # Clip the physically-informed initial guess so IPOPT starts strictly within bounds.
# init_all = np.clip(Xinit_flat, lb_all, ub_all)

def _block(vec, block_idx):
    """Slice phase-block block_idx (size n) out of a stacked flat vector."""
    start = block_idx * n
    stop = (block_idx + 1) * n
    return vec[start:stop]


# Build per-variable dictionaries by slicing the master arrays at the right block.
init_map = {name: _block(Xinit_flat, i) for i, name in enumerate(var_order)}
lb_map   = {name: _block(lb_all,     i) for i, name in enumerate(var_order)}
ub_map   = {name: _block(ub_all,     i) for i, name in enumerate(var_order)}


def _bounds_rule(lb_vec, ub_vec):
    """Return a Pyomo bounds rule that gives per-index (lower, upper) from vectors."""
    return lambda _m, i: (float(lb_vec[i]), float(ub_vec[i]))


def _init_rule(init_vec):
    """Return a Pyomo initialize rule that gives per-index starting value from a vector."""
    return lambda _m, i: float(init_vec[i])


# Create every decision variable on the model using vector bounds and vector initialization.
# setattr(model, name, Var(...)) is equivalent to writing model.V1r = Var(...) for each name.
for var_name in var_order:
    setattr(
        model,
        var_name,
        Var(
            range(n),
            bounds=_bounds_rule(lb_map[var_name], ub_map[var_name]),
            initialize=_init_rule(init_map[var_name]),
        ),
    )


#This is for our transformer selection portion of the problem:
#aj represents the rating of transformer j with sj being 1 when its selected and 0 when not selected
aj = [6000000, 7000000, 8000000, 9000000, 10000000]
sizeSj = len(aj)
model.sj = Var(range(sizeSj), within = pyo.Binary)

#So the goal of this optimization problem besides testing my knowledge of McCormick linearization of nonlinearities
#is to solve the OPF with an additional transformer selection
#In rewriting this code, the first thing I would like to try is to linearize the OPF with McCormick
#From there I will add in the transformer selection and see what happens

model.obj = Objective(expr = sum(model.z2[i] for i in model.n), sense = minimize)  # dummy objective to minimize z1 (load current component) as a proxy for losses
#For Pyomo, we want to define our functions and then call them to be modeled
#In looking at it now, some of the functions could be removed and iteratively created if we were to desire to do more with this

# --- KCL / network constraints ---
# All constraints are written in the rectangular (real/imaginary) phasor domain.
# The general pattern for branch current injection at bus k is:
#   I_k = Y_branch * (V_k - V_m)  ->  G*(Vr_k - Vr_m) - B*(Vi_k - Vi_m)  (real part)
#                                      G*(Vi_k - Vi_m) + B*(Vr_k - Vr_m)  (imag part)

# Constraints 1-2: KCL at bus 1 (source bus)
# The slack current Islack is the current injected by the source generator.
# Real: Islackr = sum_j Gl12[i,j]*(V1r[j]-V2r[j]) - Bl12[i,j]*(V1i[j]-V2i[j])
def equality_constraint1(model, i):
    return -model.Islackr[i] + sum(Gl12[i,j]*(model.V1r[j]-model.V2r[j]) for j in range(n)) - sum(Bl12[i,j]*(model.V1i[j]-model.V2i[j]) for j in range(n))==0
# Imaginary: Islacki = sum_j Gl12[i,j]*(V1i[j]-V2i[j]) + Bl12[i,j]*(V1r[j]-V2r[j])
def equality_constraint2(model, i):
    return -model.Islacki[i] + sum(Gl12[i,j]*(model.V1i[j]-model.V2i[j]) for j in range(n)) + sum(Bl12[i,j]*(model.V1r[j]-model.V2r[j]) for j in range(n))==0

# Constraints 3-4: Fix bus 1 voltage to the known source voltage (slack bus)
def equality_constraint3(model, i):
    return Vsr[i] - model.V1r[i] == 0  # V1r = Vsr (source real)
def equality_constraint4(model, i):
    return Vsi[i] - model.V1i[i] == 0  # V1i = Vsi (source imaginary)

# Constraints 5-6: KCL at bus 2 (primary side of transformer)
# Ixr/Ixi is the current flowing into the transformer from bus 2.
# Real: Ixr = -sum_j Gl12*(V2r-V1r) + Bl12*(V2i-V1i)  (current from line into bus 2)
def equality_constraint5(model, i):
    return model.Ixr[i] + sum(Gl12[i,j]*(model.V2r[j]-model.V1r[j]) for j in range(n)) - sum(Bl12[i,j]*(model.V2i[j]-model.V1i[j]) for j in range(n))==0
def equality_constraint6(model, i):
    return model.Ixi[i] + sum(Gl12[i,j]*(model.V2i[j]-model.V1i[j]) for j in range(n)) + sum(Bl12[i,j]*(model.V2r[j]-model.V1r[j]) for j in range(n))==0

# Constraints 7-8: Transformer turns ratio current relationship
# The secondary current I2x is scaled up from primary current Ix by the turns ratio.
# I2x = nt * Ix  (conservation of power through ideal transformer)
def equality_constraint7(model, i):
    return nt*model.Ixr[i] - model.I2xr[i] == 0
def equality_constraint8(model, i):
    return nt*model.Ixi[i] - model.I2xi[i] == 0

# Constraints 9-10: Transformer series impedance (voltage drop across leakage reactance)
# The secondary current I2x equals the admittance of the transformer times the voltage
# drop from the referred primary voltage (V2/nt) to the secondary terminal (V3).
# Real: I2xr = sum_j Gtr*(V2r/nt - V3r) - Bti*(V2i/nt - V3i)
def equality_constraint9(model, i):
    return -model.I2xr[i] + sum(Gtr[i,j]*((1/nt)*model.V2r[j]-model.V3r[j]) for j in range(n)) - sum(Bti[i,j]*((1/nt)*model.V2i[j]-model.V3i[j]) for j in range(n))==0
def equality_constraint10(model, i):
    return -model.I2xi[i] + sum(Gtr[i,j]*((1/nt)*model.V2i[j]-model.V3i[j]) for j in range(n)) + sum(Bti[i,j]*((1/nt)*model.V2r[j]-model.V3r[j]) for j in range(n))==0

# Constraints 11-12: KCL at bus 3 (secondary side of transformer, primary side of line 3-4)
# Current from transformer secondary + current into line 3-4 = 0 (no shunt load at bus 3)
def equality_constraint11(model, i):
    return sum(Gtr[i,j]*(model.V3r[j] - (1/nt)*model.V2r[j]) for j in range(n)) - sum(Bti[i,j]*(model.V3i[j] - (1/nt)*model.V2i[j]) for j in range(n)) + \
        sum(Gl34[i,j]*(model.V3r[j]-model.V4r[j]) for j in range(n)) - sum(Bl34[i,j]*(model.V3i[j]-model.V4i[j]) for j in range(n))==0
def equality_constraint12(model, i):
    return sum(Gtr[i,j]*(model.V3i[j] - (1/nt)*model.V2i[j]) for j in range(n)) + sum(Bti[i,j]*(model.V3r[j] - (1/nt)*model.V2r[j]) for j in range(n)) + \
        sum(Gl34[i,j]*(model.V3i[j]-model.V4i[j]) for j in range(n)) + sum(Bl34[i,j]*(model.V3r[j]-model.V4r[j]) for j in range(n))==0

# Constraints 13-17: bus 4 KCL and constant-power load in bilinear/quadratic form.
# z1/z2 are load-current components and W4 is |V4|^2.
# This keeps the model in quadratic/bilinear form for Gurobi.
def equality_constraint13(model, i):
    return sum(Gl34[i,j]*(model.V4r[j]-model.V3r[j]) for j in range(n)) -sum(Bl34[i,j]*(model.V4i[j] - model.V3i[j]) for j in range(n)) + \
        model.z1[i] ==0

def equality_constraint15(model, i):
    return (PL*model.V4r[i] + QL*model.V4i[i]) == model.z1[i] * model.W4[i]
       
def equality_constraint14(model, i):
    return sum(Gl34[i,j]*(model.V4i[j]-model.V3i[j]) for j in range(n)) + sum(Bl34[i,j]*(model.V4r[j] - model.V3r[j]) for j in range(n)) + \
        model.z2[i] ==0

def equality_constraint16(model, i):
    return (PL*model.V4i[i] - QL*model.V4r[i]) == model.z2[i] * model.W4[i]


def equality_constraint17(model, i):
    return model.W4[i] == model.V4r[i]**2 + model.V4i[i]**2


#adding the constraints to the model
model.constraint1 = Constraint(model.n, rule=equality_constraint1)
model.constraint2 = Constraint(model.n, rule=equality_constraint2)
model.constraint3 = Constraint(model.n, rule=equality_constraint3)
model.constraint4 = Constraint(model.n, rule=equality_constraint4)
model.constraint5 = Constraint(model.n, rule=equality_constraint5)
model.constraint6 = Constraint(model.n, rule=equality_constraint6)
model.constraint7 = Constraint(model.n, rule=equality_constraint7)
model.constraint8 = Constraint(model.n, rule=equality_constraint8)
model.constraint9 = Constraint(model.n, rule=equality_constraint9)
model.constraint10 = Constraint(model.n, rule=equality_constraint10)
model.constraint11 = Constraint(model.n, rule=equality_constraint11)
model.constraint12 = Constraint(model.n, rule=equality_constraint12)
model.constraint13 = Constraint(model.n, rule=equality_constraint13)
model.constraint14 = Constraint(model.n, rule=equality_constraint14)
model.constraint15 = Constraint(model.n, rule=equality_constraint15)
model.constraint16 = Constraint(model.n, rule=equality_constraint16)
model.constraint17 = Constraint(model.n, rule=equality_constraint17)
#choosing the solver and some settings to adjust how long the code will run for
solver = SolverFactory('gurobi')
solver.options['NonConvex'] = 2
# solver.options['MaxIter'] = 1000
# solver.options['PrLevel'] = 5
# solver.options['MaxTime'] = -1


#Output results from solver as a file 
solver_logfile = "baron_prac_data.txt"
result = solver.solve(model, tee=True, logfile=solver_logfile, keepfiles = True)  # 'tee=True' will display solver output in the terminal

def _parse_gurobi_times(log_path):
    """Extract root-relaxation and total solve times from a Gurobi log file."""
    root_time = None
    total_time = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Example:
            # Root relaxation: objective ..., 62 iterations, 0.00 seconds (...)
            m_root = re.search(r"Root relaxation:.*?,\s*([0-9]*\.?[0-9]+)\s+seconds", line)
            if m_root:
                root_time = float(m_root.group(1))

            # Example:
            # Explored 0 nodes (...) in 0.01 seconds (...)
            m_total = re.search(r"Explored\s+\d+\s+nodes.*?in\s+([0-9]*\.?[0-9]+)\s+seconds", line)
            if m_total:
                total_time = float(m_total.group(1))

    return root_time, total_time

try:
    import os
    abs_logfile = os.path.abspath(solver_logfile)
    root_time_s, total_time_s = _parse_gurobi_times(abs_logfile)
    
    if total_time_s is not None:
        if root_time_s is not None:
            bb_time_s = max(0.0, total_time_s - root_time_s)
            print(f"Root relaxation time: {root_time_s:.4f} s")
            print(f"Total solve time:      {total_time_s:.4f} s")
            print(f"Branch-and-bound time: {bb_time_s:.4f} s")
        else:
            print(f"Total solve time:      {total_time_s:.4f} s")
            print("Root-relaxation time not found; cannot isolate branch-and-bound time.")
    else:
        print("Could not parse total solve time from the Gurobi log.")
except Exception as e:
    print(f"Error reading solver log: {e}")

# Print a compact MIP-gap summary even when Gurobi terminates at the root node.
incumbent_obj = pyo.value(model.obj)
best_bound = None
if hasattr(result, "problem") and len(result.problem) > 0:
    best_bound = result.problem[0].lower_bound

if best_bound is not None:
    denom = max(1e-10, abs(incumbent_obj))
    rel_gap = abs(incumbent_obj - best_bound) / denom
    print(f"Objective (incumbent): {incumbent_obj:.10g}")
    print(f"Best bound:            {best_bound:.10g}")
    print(f"Relative MIP gap:      {100.0 * rel_gap:.6f}%")
else:
    print(f"Objective (incumbent): {incumbent_obj:.10g}")
    print("Best bound not reported by solver interface; cannot compute relative MIP gap.")

model.display()

#Export the variables from the model to be able to use for post processing
V1r_vals = np.array([pyo.value(model.V1r[i]) for i in range(n)]).reshape(-1,1)
V1i_vals = np.array([pyo.value(model.V1i[i]) for i in range(n)]).reshape(-1,1)
V2r_vals = np.array([pyo.value(model.V2r[i]) for i in range(n)]).reshape(-1,1)
V2i_vals = np.array([pyo.value(model.V2i[i]) for i in range(n)]).reshape(-1,1)
V3r_vals = np.array([pyo.value(model.V3r[i]) for i in range(n)]).reshape(-1,1)
V3i_vals = np.array([pyo.value(model.V3i[i]) for i in range(n)]).reshape(-1,1)
V4r_vals = np.array([pyo.value(model.V4r[i]) for i in range(n)]).reshape(-1,1)
V4i_vals = np.array([pyo.value(model.V4i[i]) for i in range(n)]).reshape(-1,1)
Islackr_vals = np.array([pyo.value(model.Islackr[i]) for i in range(n)]).reshape(-1,1)
Islacki_vals = np.array([pyo.value(model.Islacki[i]) for i in range(n)]).reshape(-1,1)
Ixr_vals = np.array([pyo.value(model.Ixr[i]) for i in range(n)]).reshape(-1,1)
Ixi_vals = np.array([pyo.value(model.Ixi[i]) for i in range(n)]).reshape(-1,1)
I2xr_vals = np.array([pyo.value(model.I2xr[i]) for i in range(n)]).reshape(-1,1)
I2xi_vals = np.array([pyo.value(model.I2xi[i]) for i in range(n)]).reshape(-1,1)

#Extract the values of current and voltages as magnitude and angle instead of real and imaginary
Xn = np.vstack([V1r_vals, V1i_vals, V2r_vals, V2i_vals, V3r_vals, V3i_vals, 
                             V4r_vals, V4i_vals, Islackr_vals, Islacki_vals, 
                             Ixr_vals, Ixi_vals, I2xr_vals, I2xi_vals])

print("Solution Vector:")
names = ["V1", "V2", "V3", "V4", "Islack", "Ix", "I2r" ]
iterate = 0
while iterate <=6:
    iter_while1 = iterate*6
    a =np.sqrt(Xn[iter_while1+0,0]**2 + Xn[iter_while1+3,0]**2)
    b =np.sqrt(Xn[iter_while1+1,0]**2 + Xn[iter_while1+4,0]**2)
    c =np.sqrt(Xn[iter_while1+2,0]**2 + Xn[iter_while1+5,0]**2)
    d = np.degrees(np.arctan2(Xn[iter_while1+3,0], Xn[iter_while1+0,0]))
    e = np.degrees(np.arctan2(Xn[iter_while1+4,0], Xn[iter_while1+1,0]))
    f = np.degrees(np.arctan2(Xn[iter_while1+5,0], Xn[iter_while1+2,0]))
    print(names[iterate])
    print("a-phase magnitude: ", a, "angle: ", d)
    print("b-phase magnitude: ", b, "angle: ", e)
    print("c-phase magnitude: ", c, "angle: ", f)
    iterate +=1
    
Pa = pyomo.environ.value(model.V2r[0]*model.Ixr[0]+model.V2i[0]*model.Ixi[0])
Pb = pyomo.environ.value(model.V2r[1]*model.Ixr[1]+model.V2i[1]*model.Ixi[1])
Pc= pyomo.environ.value(model.V2r[2]*model.Ixr[2]+model.V2i[2]*model.Ixi[2])
Qa = pyomo.environ.value(model.V2i[0]*model.Ixr[0]-model.V2r[0]*model.Ixi[0])
Qb = pyomo.environ.value(model.V2i[1]*model.Ixr[1]-model.V2r[1]*model.Ixi[1])
Qc = pyomo.environ.value(model.V2i[2]*model.Ixr[2]-model.V2r[2]*model.Ixi[2])
Ptot = Pa + Pb + Pc
Qtot = Qa + Qb + Qc

Sa = pyomo.environ.sqrt(Pa**2 + Qa**2)
Sb = pyomo.environ.sqrt(Pb**2 + Qb**2)
Sc = pyomo.environ.sqrt(Pc**2 + Qc**2)
Stot = pyomo.environ.sqrt(Ptot**2 + Qtot**2)

Stot = Sa + Sb + Sc
print("Apparent per phase power at Transformer: ", Sa, "and", Sb, "and", Sc)
print("Apparent power at Transformer: ", Stot)

#Notes:
#I have just run the OPF problem.  From here I am going to add in a dummy variable 'z0' and 'z1' to replace the nonlinearities with
#Nonlinearity being (P*V4r + Q*V4i)/(V4r^2 + V4i^2) and (P*V4i - Q*V4r)/(V4r^2 + V4i^2)

print(Vlower)