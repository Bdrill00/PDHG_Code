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
