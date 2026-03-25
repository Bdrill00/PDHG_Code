import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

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
        
