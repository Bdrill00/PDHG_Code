from Classes.Lines import Line
from Classes.Transformers import Transformer
from Classes.Loads import Load
from Classes.Voltage_Sources import Generator
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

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
            if hasattr(instance, "from_node"):
                if instance.from_node == i:
                    if instance.c_type == 'Line':
                        line_mat1, line_mat2 = instance.admit_mat(in_out = 'out')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(line_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(line_mat2)
                    elif instance.c_type == 'Transformer':
                        t_mat1, t_mat2 = instance.admit_mat('out')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(t_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(t_mat2)
                    elif instance.c_type == 'Load':
                        l_mat1, l_mat2, l_mat3 = instance.current_matrix('out')
                        index_val1 = positions['Mc_Vars'][0] + 8*phs*(instance.load_num - 1)
                        index_val2 = 2*phs*(instance.from_node - 1)
                        node_mat = node_mat.at[0:phs,index_val1+2*phs:index_val1+3*phs].set(l_mat1)
                        node_mat = node_mat.at[phs:2*phs,index_val1+5*phs:index_val1+6*phs].set(l_mat1)
                        node_mat = node_mat.at[2*phs:4*phs, index_val2:index_val2+2*phs].set(l_mat2)
                        node_mat = node_mat.at[2*phs:3*phs, index_val1:index_val1+2*phs].set(l_mat3)
                        node_mat = node_mat.at[3*phs:4*phs, index_val1+3*phs:index_val1+5*phs].set(l_mat3)
            if hasattr(instance, "to_node"):
                if instance.to_node == i:
                    if instance.c_type == 'Line':
                        line_mat1, line_mat2 = instance.admit_mat('in')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(line_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(line_mat2)
                    elif instance.c_type == 'Transformer':
                        t_mat1, t_mat2 = instance.admit_mat('in')
                        index_val1 = 6*(instance.from_node - 1)
                        index_val2 = 6*(instance.to_node - 1)
                        node_mat = node_mat.at[0:2*phs,index_val1:index_val1+6].set(t_mat1)
                        node_mat = node_mat.at[0:2*phs,index_val2:index_val2+6].set(t_mat2)
                    elif instance.c_type == 'Generator':
                        gen_mat = instance.current_matrix('in')
                        index_val = positions['generators'][0]+6*(instance.gen_num - 1)
                        node_mat = node_mat.at[0:2*phs,index_val:index_val+6].set(gen_mat)
            eq_mat = eq_mat + node_mat
        A_mat = jnp.vstack([A_mat,eq_mat])
    return A_mat #, test_mat,store