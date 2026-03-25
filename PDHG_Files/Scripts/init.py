import math
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


def initialization(phases):
    PL = 1800000  # load real power
    angle = math.acos(0.9)
    QL = PL * math.tan(angle)
    # print(QL)
    phs = len(phases)
    vwxyz_vec = jnp.zeros((8 * phs, 1), dtype=jnp.float64)

    InitMag = jnp.array(
        [
            12470 / np.sqrt(3),
            12470 / np.sqrt(3),
            12470 / np.sqrt(3),  # V1
            7106.546799,
            7139.706926,
            7120.76443,  # V2
            2247.6,
            2269,
            2256,  # V3
            1918,
            2061,
            1981,  # V4
            347.9,
            323.7,
            336.8,
        ]
    ).reshape(
        -1, 1
    )  # I1
    # 1042.8, 970.2, 1009.6]).reshape(-1,1) #I2
    InitAngle = jnp.array(
        [
            0,
            -120,
            120,
            -0.3391675422,
            -120.3439146,
            119.6286917,
            -3.7,
            -123.5,
            116.4,
            -9.1,
            -128.3,
            110.9,
            -34.9,
            -154.2,
            85,
        ]
    ).reshape(-1, 1)
    # -34.9, -154.2, 85]).reshape(-1,1)

    initReal = jnp.zeros((InitMag.shape[0], 1), dtype=jnp.float64)
    initImag = jnp.zeros((InitMag.shape[0], 1), dtype=jnp.float64)
    for i in range(initReal.shape[0]):
        initReal = initReal.at[i].set(InitMag[i] * jnp.cos(jnp.deg2rad(InitAngle[i])))
        initImag = initImag.at[i].set(InitMag[i] * jnp.sin(jnp.deg2rad(InitAngle[i])))
    v4r = initReal[9:12, :]
    v4i = initImag[9:12, :]
    for i in range(phs):
        zr = (PL * v4r[i] + QL * v4i[i]) / (v4r[i] ** 2 + v4i[i] ** 2)
        xr = zr * v4r[i] ** 2
        yr = zr * v4i[i] ** 2
        zi = (PL * v4i[i] - QL * v4r[i]) / (v4r[i] ** 2 + v4i[i] ** 2)
        xi = zi * v4r[i] ** 2
        yi = zi * v4i[i] ** 2
        v = v4r[i] ** 2
        w = v4i[i] ** 2
        vwxyz_vec = vwxyz_vec.at[i].set(xr)
        vwxyz_vec = vwxyz_vec.at[phs + i].set(yr)
        vwxyz_vec = vwxyz_vec.at[2 * phs + i].set(zr)
        vwxyz_vec = vwxyz_vec.at[3 * phs + i].set(xi)
        vwxyz_vec = vwxyz_vec.at[4 * phs + i].set(yi)
        vwxyz_vec = vwxyz_vec.at[5 * phs + i].set(zi)
        vwxyz_vec = vwxyz_vec.at[6 * phs + i].set(v)
        vwxyz_vec = vwxyz_vec.at[7 * phs + i].set(w)
    result = jnp.zeros(2 * len(initReal))
    for i in range(0, len(initReal), len(phases)):
        result = result.at[2 * i : 2 * i + len(phases)].set(
            initReal[i : i + 3].reshape(-1)
        )
        result = result.at[2 * i + len(phases) : 2 * i + 2 * len(phases)].set(
            initImag[i : i + 3].reshape(-1)
        )
    result = result.reshape(-1, 1)
    stacked_vec = jnp.vstack([result, vwxyz_vec])
    return stacked_vec


def init_func(node, phases, Vupper, variables):
    start_node = variables.index(f"v{node}ra")
    phs = len(phases)
    Vsr = jnp.array(
        [
            [Vupper * jnp.cos(jnp.radians(0))],
            [Vupper * jnp.cos(jnp.radians(-120))],
            [Vupper * jnp.cos(jnp.radians(120))],
        ]
    )
    Vsi = jnp.array(
        [
            [Vupper * jnp.sin(jnp.radians(0))],
            [Vupper * jnp.sin(jnp.radians(-120))],
            [Vupper * jnp.sin(jnp.radians(120))],
        ]
    )
    init_matrix = jnp.zeros((6, len(variables)))
    init_matrix = init_matrix.at[
        start_node : start_node + phs, start_node : start_node + phs
    ].set(
        jnp.eye(3)
    )  # @jnp.diag(Vsr.flatten()))
    init_matrix = init_matrix.at[
        start_node + phs : start_node + 2 * phs, start_node + phs : start_node + 2 * phs
    ].set(
        jnp.eye(3)
    )  # jnp.diag(Vsi.flatten()))
    b_out = jnp.vstack([Vsr, Vsi])
    return init_matrix, b_out
