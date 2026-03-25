import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

class Line:
    all_lines = []
    def __init__(self, name, from_node, to_node, length, phases, Imp_mat):
        self.id = name
        self.from_node = from_node
        self.to_node = to_node
        self.line_length = length
        self.phases = phases
        self.c_type = 'Line'
        self.imp_mat = (Imp_mat * self.line_length).astype(jnp.complex128)
        I = jnp.eye(self.imp_mat.shape[0], dtype=jnp.complex128)
        self.ad_mat = jnp.linalg.solve(self.imp_mat, I)

        Line.all_lines.append(self)
        
    def admit_mat(self, in_out):
        G_line = jnp.round(self.ad_mat.real, 12)
        B_line = jnp.round(self.ad_mat.imag, 12)

        if in_out == 'out':
            node_1 = jnp.block([[G_line, -B_line],
                                [B_line,  G_line]])
            node_2 = jnp.block([[-G_line,  B_line],
                                [-B_line, -G_line]])
            return node_1.astype(jnp.float64), node_2.astype(jnp.float64)
        elif in_out == 'in':
            node_1 = -jnp.block([[G_line, -B_line],
                                [B_line,  G_line]])
            node_2 = -jnp.block([[-G_line,  B_line],
                                [-B_line, -G_line]])
            return node_1.astype(jnp.float64), node_2.astype(jnp.float64)
        else:
            raise ValueError("in_out must be 'in' or 'out'")

    def __repr__(self):
        base = {"id": self.id, "from_node": self.from_node,"to_node": self.to_node,"length": self.line_length,"phases": self.phases}
        return str(base)

class Transformer:
    all_trans = []
    def __init__(self, name, from_node, to_node, t_type, n_of_t, T_rating, Volt_Rate, Z_PU):
        self.id = name
        self.from_node = from_node
        self.to_node = to_node
        self.transformer_type = t_type
        self.nt = n_of_t
        self.t_rate = T_rating
        self.c_type = 'Transformer'
        self.vRate = Volt_Rate
        self.zpu = Z_PU
        Ztbase = jnp.array((self.vRate)**2 / self.t_rate, dtype=jnp.float64)
        zt = Ztbase * jnp.array(self.zpu, dtype=jnp.complex128)
        self.imp_mat = (zt*jnp.eye(3,dtype=jnp.float64))
        self.ad_mat = jnp.linalg.inv(self.imp_mat)
        Transformer.all_trans.append(self)
    def admit_mat(self, in_out):
        
        Gtr = self.ad_mat.real
        Btr = self.ad_mat.imag
        # tol = 1e-12
        # Gtr = jnp.where(jnp.abs(Gtr) < tol, 0.0, Gtr)
        # Btr = jnp.where(jnp.abs(Btr) < tol, 0.0, Btr)
        one_nt = jnp.array(1/self.nt, dtype=jnp.float64)
        one_sqnt = jnp.array(1/self.nt**2, dtype=jnp.float64)
        
        if in_out == 'in':
            T_flow_node_1 = -one_nt*jnp.block([[Gtr, -Btr],
                                       [Btr,Gtr]]).astype(jnp.float64)
            T_flow_node_2 = -jnp.block([[-Gtr,Btr],
                                       [-Btr,-Gtr]]).astype(jnp.float64)
            return T_flow_node_1, T_flow_node_2
        elif in_out == 'out':
            T_flow_node_1 = one_sqnt*jnp.block([[Gtr, -Btr],
                                       [Btr,Gtr]]).astype(jnp.float64)
            T_flow_node_2 = one_nt*jnp.block([[-Gtr,Btr],
                                       [-Btr,-Gtr]]).astype(jnp.float64)
            return T_flow_node_1, T_flow_node_2
        else:
            print('error1')
        
    
    def __repr__(self):
        base = {"id": self.id, "from_node": self.from_node,"to_node": self.to_node,"Transformer Type": self.transformer_type,"Turns Ratio": self.nt}
        return str(base)
        

class Load:
    all_loads = []
    def __init__(self, name, from_node, realP_vec, pf_Vec):
        self.id = name
        self.from_node = from_node
        self.realP = jnp.array(realP_vec, dtype=jnp.float64)
        self.pf = jnp.array(pf_Vec, dtype=jnp.float64)
        angle = jnp.arccos(self.pf)
        self.imagQ = self.realP*jnp.tan(angle)
        self.c_type = 'Load'
        self.load_num = len(Load.all_loads) + 1
        Load.all_loads.append(self)
    def current_matrix(self,in_out):
        if in_out == 'in':
            Load_mat1 = -jnp.eye(3)
            Load_mat2 = jnp.block([[jnp.diag(self.realP), jnp.diag(self.imagQ)],
                                   [-jnp.diag(self.imagQ), jnp.diag(self.realP)]]).astype(jnp.float64)
            Load_mat3 = -jnp.block([[jnp.eye(3), jnp.eye(3)]]).astype(jnp.float64)
        elif in_out == 'out':
            Load_mat1 = jnp.eye(3)
            Load_mat2 = -jnp.block([[jnp.diag(self.realP), jnp.diag(self.imagQ)],
                                   [-jnp.diag(self.imagQ), jnp.diag(self.realP)]]).astype(jnp.float64)
            Load_mat3 = jnp.block([[jnp.eye(3), jnp.eye(3)]]).astype(jnp.float64).astype(jnp.float64)
        else:
            print('error')
        return Load_mat1, Load_mat2, Load_mat3
    def McCormick(self):
        return
    def __repr__(self):
        base = {"id": self.id, "from_node": self.from_node}
        return str(base)
        
class Generator:
    all_gen = []
    def __init__(self, name, to_node, voltage, phases):
        self.id = name
        self.to_node = to_node
        self.voltage = voltage
        self.phases = phases
        self.c_type = 'Generator'
        self.gen_num = len(Generator.all_gen) + 1
        Generator.all_gen.append(self)
    def current_matrix(self, in_out):
        #if we consider current leaving and entering
        if in_out == 'in':
            Gen_mat = -jnp.block([[jnp.eye(3), jnp.zeros((3,3))],
                                [jnp.zeros((3,3)), jnp.eye(3)]]).astype(jnp.float64)
        elif in_out == 'out':
            Gen_mat = jnp.block([[jnp.eye(3), jnp.zeros((3,3))],
                                [jnp.zeros((3,3)), jnp.eye(3)]]).astype(jnp.float64)
        else:
            print('error')
        return Gen_mat
    def __repr__(self):
        base = {"id": self.id, "to_node": self.to_node}
        return str(base)

# def McCor_relax(XL, XU, YL, YU, phases):
#     """What will this return?  This will return the 3-phase McCormick relaxation of 1 bilinear term 
#     XU*YU >= YU*x + XU*y - z,
#     -XU*YL >= z - YL*x - XU*y,
#     -XL*YU >= z - YU*x - XL*y ,
#     XL*YL >= YL*x + XL*y - z
#     """
#     n = len(phases)
#     b = jnp.zeros((4*n, 1))
#     x = jnp.zeros((4*n, n))
#     y = x.copy()
#     z = x.copy()
#     const = jnp.zeros((n*4,4))
#     for indx, p in enumerate(phases):
#         const = const.at[indx,:].set(jnp.array([float(XU[indx][0]*YU[indx][0]), float(YU[indx][0]), float(XU[indx][0]), -1]))
#         const = const.at[n+indx,:].set(jnp.array([float(-XU[indx][0]*YL[indx][0]), float(-YL[indx][0]), float(-XU[indx][0]), 1]))
#         const = const.at[2*n+indx,:].set(jnp.array([float(-XL[indx][0]*YU[indx][0]), float(-YU[indx][0]), float(-XL[indx][0]), 1]))
#         const = const.at[3*n+indx,:].set(jnp.array([float(XL[indx][0]*YL[indx][0]), float(YL[indx][0]), float(XL[indx][0]), -1]))
#     # const = jnp.array([[XU*YU, YU, XU, -1],
#     #                     [-XU*YL, -YL, -XU, 1],
#     #                     [-XL*YU, -YU, -XL, 1],
#     #                     [XL*YL, YL, XL, -1]])
#     listVar = [b, x, y, z]
#     print(const.shape)
#     for indx, a in enumerate(listVar):
#         if a.all() == b.all():
#             listVar[indx] = a.at[0:n, :].set(const[0:n,indx].reshape(-1,1))
#             listVar[indx] = a.at[n:2*n,:].set(const[n:2*n,indx].reshape(-1,1))
#             listVar[indx] = a.at[2*n:3*n,:].set(const[2*n:3*n,indx].reshape(-1,1))
#             listVar[indx] = a.at[3*n:4*n, :].set(const[3*n:4*n,indx].reshape(-1,1))
#         else:
#             listVar[indx] = a.at[0:n, :].set(jnp.ones((n,a.shape[1]))@const[0:n,indx].reshape(-1,1))
#             listVar[indx] = a.at[n:2*n,:].set(jnp.ones((n,a.shape[1]))@const[n:2*n,indx].reshape(-1,1))
#             listVar[indx] = a.at[2*n:3*n,:].set(jnp.ones((n,a.shape[1]))@const[2*n:3*n,indx].reshape(-1,1))
#             listVar[indx] = a.at[3*n:4*n, :].set(jnp.ones((n,a.shape[1]))@const[3*n:4*n,indx].reshape(-1,1))    
        
#     return listVar[0], listVar[1], listVar[2], listVar[3]






# inits = 1*18
# uppers = jnp.zeros((18,1))
# lowers = uppers.copy()
# tot_upper = jnp.zeros((inits,1))
# tot_lower = tot_upper.copy()
# for n in range(1, 1 +1):
#     uppers = uppers.at[0:6,:].set(1200)
#     lowers = lowers.at[0:6,:].set(-1200)
#     uppers = uppers.at[6:12,:].set(4160**2)
#     lowers = lowers.at[6:12,:].set(0)
#     uppers = uppers.at[12:18,:].set(4160)
#     lowers = lowers.at[12:18,:].set(-4160)
#     tot_upper = tot_upper.at[18*(n-1):18*n,:].set(uppers)
#     tot_lower = tot_lower.at[18*(n-1):18*n,:].set(lowers)
# # b5, V4r, v3 = Quad_relax(tot_lower[12:15,0], tot_upper[12:15,0], ['a','b','c'])
# # print(b5)
# # print(V4r)
# # print(v3.shape)
# b1, zr1, v1, xr1, = McCor_relax(tot_lower[0:3,:], tot_upper[0:3,:], tot_lower[6:9,:], tot_upper[6:9,:], ['a','b','c'])
# # print('b',b1)
# # print('zr1', zr1)
# # print('v1',v1)
# # print('xr1',xr1.shape)
"""
So I know that for my load, that I have two real mccormick relaxations, to imaginary, and two that are quadratic 
and real.  Per each load I would like to stack them as such


I am a little stuck here, not sure how to go about this, my thoughts are that I should either define this function
based off of one single McCormick constraint and then iterate over it for each phase, real and imaginary part, and
each load.  However, the load index corresponds directly with the McCormick index.  I need to know how many
variables are created for one load.  Per load I have 6 single phase relaxation equations.  Two of those equations 
are QUADRATIC NOT BILINEAR so I would do those in a seperate function.  That leaves me with four equations.  Two 
of those equations are real and two are imaginary.  So the order of those equations will be the same as the
variables; the reals will be first and then the imaginary. For each of those equations, we have 4 equations and
each variable is actually 3 phases.  Thus we have (4 single phase equations)*(3 phases)*(4 McCormick inequalities
per each single phase equation) leaving with a grand total of 48 equations.  We have only 2 quadratic equality
constraints, one real one imaginary, and three phases with three equations per single phase representation: this
gives 2*3*3 = 18 -> 18+48 = 66 total equations.  So that means my index value is going to be
index_var = position[McVar]+66(load.load_number - 1).

What I am not so sure about is how to organize the iteration of stamping the mccormick iterations in the loop.
There are a few options, I will list them but then I have to pick a lane and drive.Lets go with seperating by 
P*V4r + QV4i = z(V4r^2+V4i^2) = z(w+v) = x+y 
x = zw
y = zv
------
P*V4i + QV4r = z1(V4r^2+V4i^2) = z1(w+v) = x1+y1
x1 = z1w
y1 = z1w
------
v = V4r^2
w = V4i^2
I think I should make a McCormick class which makes this more callable
"""
# Zline = jnp.array([
#  [0.4576+1.078j, 0.1559 +0.5017j, 0.1535+0.3849j],
#  [0.1559+0.5017j, 0.4666+1.0482j, 0.158+0.4236j],
#  [0.1535+0.3849j, 0.158+0.4236j, 0.4615+1.0651j]
# ])

# gen_one = Generator('Node 1 Generator', 1, 12470, 3)
# line_one_two = Line('Line 1 to 2', 1, 2, 2000/5280, 3, Zline)
# line_one_two = Line('Line 3 to 4', 3, 4, 2500/5280, 3, Zline)
# trans_two_three = Transformer('Transformer 2 to 3', 2, 3, 'Y-Y', 12470/4160, 6000000, 12470,0.01+0.06j)
# load_4 = Load('Load 4', 4, 1800000, [0.9,0.9,0.9])
# alpha = connected_to(4)
# for c in alpha:
#     print(c)
# print(alpha.type)