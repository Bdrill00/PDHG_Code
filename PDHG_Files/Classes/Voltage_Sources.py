import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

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
