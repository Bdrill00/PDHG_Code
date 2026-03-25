import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from Classes.Transformers import Transformer
from Classes.Lines import Line
from Classes.Loads import Load
from Classes.Voltage_Sources import Generator

def McCor_relax(XL, XU, YL, YU, phases):
    n = len(phases)

    XL = XL.flatten()
    XU = XU.flatten()
    YL = YL.flatten()
    YU = YU.flatten()
    b = jnp.zeros((4*n,1)).astype(jnp.float64)
    x = jnp.zeros((4*n,n)).astype(jnp.float64)
    y = jnp.zeros((4*n,n)).astype(jnp.float64)
    z = jnp.zeros((4*n,n)).astype(jnp.float64)
    const = jnp.zeros((4*n,4)).astype(jnp.float64)
    for i in range(n):
        const = const.at[i,:].set(jnp.array([XU[i]*YU[i], YU[i], XU[i], -1]))
        const = const.at[n+i,:].set(jnp.array([-XU[i]*YL[i], -YL[i], -XU[i], 1]))
        const = const.at[2*n+i,:].set(jnp.array([-XL[i]*YU[i], -YU[i], -XL[i], 1]))
        const = const.at[3*n+i,:].set(jnp.array([XL[i]*YL[i], YL[i], XL[i], -1]))
#     XU*YU >= YU*x + XU*y - z,
#     -XU*YL >= z - YL*x - XU*y,
#     -XL*YU >= z - YU*x - XL*y ,
#     XL*YL >= YL*x + XL*y - z
    for i in range(4):
        b = b.at[i*n:(i+1)*n,0].set(const[i*n:(i+1)*n,0])
        x = x.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,1:2])
        y = y.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,2:3])
        z = z.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,3:4])
    
    return b, x, y, z

def Quad_relax(XL, XU, phases):
    """
    XU**2 >= 2*XU*x - y,
    XL**2 >= 2*x*XL - y,
    -XL*XU>= y - (XU+XL)*x 
    """
    n = len(phases)
    XL = XL.flatten()
    XU = XU.flatten()
    b = jnp.zeros((3*n, 1)).astype(jnp.float64)
    x = jnp.zeros((3*n, n)).astype(jnp.float64)
    y = x.copy()
    const = jnp.zeros((3*n,3)).astype(jnp.float64)
    for i in range(n):
        const = const.at[i,:].set(jnp.array([XU[i]**2, 2*XU[i], -1]))
        const = const.at[n+i,:].set(jnp.array([XL[i]**2, 2*XL[i], -1]))
        const = const.at[2*n+i,:].set(jnp.array([-XL[i]*XU[i], -(XU[i]-XL[i]), 1]))
    for i in range(3):
        b = b.at[i*n:(i+1)*n,0].set(const[i*n:(i+1)*n,0])
        x = x.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,1:2])
        y = y.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,2:3])
    return b, x, y

        
        
def connected_to(node):
    connected = []
    for line in Line.all_lines:
        if line.from_node == node or line.to_node == node:
            connected.append(line)
    for t in Transformer.all_trans:
        if t.from_node == node or t.to_node == node:
            connected.append(t)
    for load in Load.all_loads:
        if load.from_node == node:
            connected.append(load)
    for gen in Generator.all_gen:
        if gen.to_node == node:
            connected.append(gen)
    return connected

def powerflow(nodes,variables,phases,positions):
    A_mat = jnp.zeros((0, len(variables)), dtype=jnp.float64)
    phs = len(phases)
    for i in range(1, nodes+1):
        connected_nodes = connected_to(i)
        if any ('Load' in item.id for item in connected_nodes):
            eq_mat = jnp.zeros((4*len(phases), len(variables)), dtype=jnp.float64)
            # b_out = jnp.zeros((4*len(phases),1))
        else:
            eq_mat = jnp.zeros((2*len(phases), len(variables)), dtype=jnp.float64)
            # b_out = jnp.zeros((2*len(phases),1))
        for c in connected_nodes:
            if any ('Load' in item.id for item in connected_nodes):
                node_mat = jnp.zeros((4*len(phases), len(variables)), dtype=jnp.float64)
            else:
                node_mat = jnp.zeros((2*len(phases), len(variables)), dtype=jnp.float64)
            instance = c
            # print(instance)
            # print(instance.id)
            #if that node has a "from_key"...trying to isolate things to input into my matrix
            #This is important for figuring out which matrix to choose from each class' respective method
            if hasattr(instance, "from_node"):
                if instance.from_node == i:
                    #this isolates down to transformer, line, and load
                    #Now this is where I extract the admittance or current matrix from the respective instance to put into my A matrix
                    if instance.c_type == 'Line':
                        line_mat1, line_mat2 = instance.admit_mat(in_out = 'out')
                        # if instance.from_node ==1:
                        #     test_mat = line_mat1
                        #     store=instance.line_length
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(line_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(line_mat2)
                        
                        # b = jnp.zeros((2*len(phases),1))
                    elif instance.c_type == 'Transformer':
                        t_mat1, t_mat2 = instance.admit_mat('out')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(t_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(t_mat2)
                        # b = jnp.zeros((2*len(phases),1))
                    elif instance.c_type == 'Load':
                        l_mat1, l_mat2, l_mat3 = instance.current_matrix('out')
                        index_val1 = positions['Mc_Vars'][0] + 8*phs*(instance.load_num - 1)
                        index_val2 = 2*phs*(instance.from_node - 1)
                        node_mat = node_mat.at[0:phs,index_val1+2*phs:index_val1+3*phs].set(l_mat1)
                        node_mat = node_mat.at[phs:2*phs,index_val1+5*phs:index_val1+6*phs].set(l_mat1)
                        node_mat = node_mat.at[2*phs:4*phs, index_val2:index_val2+2*phs].set(l_mat2)
                        node_mat = node_mat.at[2*phs:3*phs, index_val1:index_val1+2*phs].set(l_mat3)
                        node_mat = node_mat.at[3*phs:4*phs, index_val1+3*phs:index_val1+5*phs].set(l_mat3)
                        # b = jnp.zeros((4*len(phases),1))
                #for current going into the node
            if hasattr(instance, "to_node"):
                if instance.to_node == i:
                    if instance.c_type == 'Line':
                        line_mat1, line_mat2 = instance.admit_mat('in')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(line_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(line_mat2)
                        # b = jnp.zeros((2*len(phases),1))
                    elif instance.c_type == 'Transformer':
                        t_mat1, t_mat2 = instance.admit_mat('in')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(t_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(t_mat2)
                        # b = jnp.zeros((2*len(phases),1))
                    elif instance.c_type == 'Generator':
                        gen_mat = instance.current_matrix('in')
                        index_val = positions['generators'][0]+6*(instance.gen_num - 1)
                        node_mat = node_mat.at[0:2*phs,index_val:index_val+6].set(gen_mat)
                        # print(line_mat1, line_mat2)
                        # b = jnp.zeros((2*len(phases),1))
            eq_mat = eq_mat + node_mat
            # b = b_out+b
        A_mat = jnp.vstack([A_mat,eq_mat])
    return A_mat #, test_mat,store
""" 
P*V4r + QV4i = z(V4r^2+V4i^2) = z(w+v) = x+y 
x = zv
y = zw
------
P*V4i + QV4r = z1(V4r^2+V4i^2) = z1(w+v) = x1+y1
x1 = z1v
y1 = z1w
------
v = V4r^2
w = V4i^2
"""
# def MC_Stack(temp_mat, big_b,position_matrix,row1,xinit,yinit,zinit,x,y,z,b,phs):
#     x_block = x.reshape(phs,-1)
#     y_block = y.reshape(phs,-1)
#     z_block = z.reshape(phs,-1)
#     b = b.reshape(phs,-1)
#     for i in range(4):
#         temp_mat = temp_mat.at[row1:row1+phs, position_matrix[0]+xinit*phs:(position_matrix[0]+xinit*phs)+phs].set(jnp.eye(phs)@x_block[:,i])
#         temp_mat = temp_mat.at[row1:row1+phs, position_matrix[0]+yinit*phs:(position_matrix[0]+yinit*phs)+phs].set(jnp.eye(phs)@y_block[:,i])
#         temp_mat = temp_mat.at[row1:row1+phs, position_matrix[0]+zinit*phs:(position_matrix[0]+zinit*phs)+phs].set(jnp.eye(phs)@z_block[:,i])
#         big_b = big_b.at[row1:row1+phs,:].set(b[phs*i:phs*(i+1),:])
#         row1 +=phs
#     return temp_mat, big_b

def MC_Stack(temp_mat, big_b, position_matrix, row1, xinit, yinit, zinit, x, y, z, b, phs):
    col_x = position_matrix[0] + xinit * phs
    col_y = position_matrix[0] + yinit * phs
    col_z = position_matrix[0] + zinit * phs

    temp_mat = temp_mat.at[row1:row1+4*phs, col_x:col_x+phs].set(x)
    temp_mat = temp_mat.at[row1:row1+4*phs, col_y:col_y+phs].set(y)
    temp_mat = temp_mat.at[row1:row1+4*phs, col_z:col_z+phs].set(z)
    big_b = big_b.at[row1:row1+4*phs, :].set(b)
    return temp_mat, big_b
def Quad_Stack(temp_mat,big_b,row1,xinit,yinit,x,y,b,phs):
    temp_mat = temp_mat.at[row1:row1+3*phs,xinit:xinit+phs].set(x)
    temp_mat = temp_mat.at[row1:row1+3*phs,yinit:yinit+phs].set(y)
    big_b = big_b.at[row1:row1+3*phs,:].set(b)
    return temp_mat, big_b

def McC_Load(upperBs, lowerBs, variables, phases, position_matrix,load_node):
    node_L = load_node
    V_indx = variables.index(f"v{node_L}ra")
    phs = len(phases)
    temp_mat = jnp.zeros((phs*16+phs*6,len(variables)))
    big_b = jnp.zeros((12*4+9*2,1))
    # num_loads = len(Load.all_loads)
    #key for each of the variables:xr, yr, zr, zi, yi, zi, vi, wi are numbered 0-7
     #so the order I will do the upper and lower bounds will be zr, zi, v, w, Vr, Vi
     # zr, zi, v, w, Vr, Vi
    b1, zr1, v1, xr1, = McCor_relax(lowerBs[0:3,:], upperBs[0:3,:], lowerBs[6:9,:], upperBs[6:9,:],phases)
    temp_mat0, big_b0= MC_Stack(temp_mat, big_b, position_matrix,(0*4*phs),2,6,0,zr1,v1,xr1,b1,phs)
    b2, zr2, w1, yr1, = McCor_relax(lowerBs[0:3,:], upperBs[0:3,:], lowerBs[9:12,:], upperBs[9:12,:],phases)
    temp_mat1, big_b1 = MC_Stack(temp_mat0, big_b0,position_matrix,1*4*phs,2,7,1,zr2, w1, yr1,b2,phs)
    b3, zi1, v2, xi2, = McCor_relax(lowerBs[3:6,:], upperBs[3:6,:], lowerBs[6:9,:], upperBs[6:9,:],phases)
    temp_mat2, big_b2 = MC_Stack(temp_mat1, big_b1,position_matrix,2*4*phs,5,6,3,zi1,v2,xi2,b3,phs)
    b4, zi2, w2, yi2, = McCor_relax(lowerBs[3:6,:], upperBs[3:6,:], lowerBs[9:12,:], upperBs[9:12,:],phases)
    temp_mat3, big_b3 = MC_Stack(temp_mat2, big_b2,position_matrix,3*4*phs,5,7,4,zi2,w2,yi2,b4,phs)
    b5, Vr, v3 = Quad_relax(lowerBs[12:15,0], upperBs[12:15,0], phases)
    temp_mat4, big_b4 = Quad_Stack(temp_mat3, big_b3,16*phs,V_indx, position_matrix[0]+6*phs, Vr, v3, b5,phs)
    b6, Vi, w3 = Quad_relax(lowerBs[15:18,0], upperBs[15:18,0], phases)
    # print(w3)
    temp_mat5, big_b5 = Quad_Stack(temp_mat4, big_b4,16*phs+3*phs,V_indx+phs,position_matrix[0]+7*phs, Vi, w3, b6,phs)
        #order xr, yr, zr, xi, yi, zi, v, w
        #have to figure out how to stamp Vr, Vi
    return temp_mat5, big_b5

def init_func(node,phases,Vupper,variables):
    start_node = variables.index(f"v{node}ra")
    phs = len(phases)
    Vsr = jnp.array([
        [Vupper * jnp.cos(jnp.radians(0))],
        [Vupper * jnp.cos(jnp.radians(-120))],
        [Vupper * jnp.cos(jnp.radians(120))]
    ])
    Vsi = jnp.array([
        [Vupper * jnp.sin(jnp.radians(0))],
        [Vupper * jnp.sin(jnp.radians(-120))],
        [Vupper * jnp.sin(jnp.radians(120))]
    ])
    init_matrix = jnp.zeros((6,len(variables)))
    init_matrix = init_matrix.at[start_node:start_node+phs,start_node:start_node+phs].set(jnp.eye(3))#@jnp.diag(Vsr.flatten()))
    init_matrix = init_matrix.at[start_node+phs:start_node+2*phs,start_node+phs:start_node+2*phs].set(jnp.eye(3))#jnp.diag(Vsi.flatten()))
    b_out = jnp.vstack([Vsr, Vsi])
    return init_matrix, b_out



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