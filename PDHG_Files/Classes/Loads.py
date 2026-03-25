import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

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