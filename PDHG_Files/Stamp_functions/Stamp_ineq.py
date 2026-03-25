import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def McCor_relax(XL, XU, YL, YU, phases):
#     XU*YU >= YU*x + XU*y - z,
#     -XU*YL >= z - YL*x - XU*y,
#     -XL*YU >= z - YU*x - XL*y ,
#     XL*YL >= YL*x + XL*y - z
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
        const = const.at[2*n+i,:].set(jnp.array([-XL[i]*XU[i], -(XU[i]+XL[i]), 1]))
    for i in range(3):
        b = b.at[i*n:(i+1)*n,0].set(const[i*n:(i+1)*n,0])
        x = x.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,1:2])
        y = y.at[i*n:(i+1)*n,:].set(jnp.eye(n) * const[i*n:(i+1)*n,2:3])
    return b, x, y

        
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
    temp_mat5, big_b5 = Quad_Stack(temp_mat4, big_b4,16*phs+3*phs,V_indx+phs,position_matrix[0]+7*phs, Vi, w3, b6,phs)
    return temp_mat5, big_b5