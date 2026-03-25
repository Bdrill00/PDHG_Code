import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linprog
# Ill-Conditioned Matrix
def practice_prob():

    # Nearly rank deficient equality matrix
    A = jnp.array([
        [1.0, 1.0, 1.0],
        [1.0, 1.0005, 1.0],
        [1.0, 1.0, 1.0005],
    ])

    # Known feasible solution
    x_star = jnp.array([0.8, 1.1, 0.9]).reshape(-1,1)

    # Compute b so equality holds
    b = A @ x_star


    # Inequality matrix also nearly dependent
    G = jnp.array([
        [1.0, 1.0, 1.0],
        [1.0, 1.0002, 1.0],
        [1.0, 1.0, 1.0002],
    ])
    cond_a = float(jnp.linalg.cond(A))
    cond_g = float(jnp.linalg.cond(G))
    print(f"cond(A): {cond_a:.6e}")
    print(f"det(A): {float(jnp.linalg.det(A)):.6e}")
    print(f"cond(G): {cond_g:.6e}")
    print(f"det(G): {float(jnp.linalg.det(G)):.6e}")

    # Make inequalities satisfied but slightly slack
    h = G @ x_star + jnp.array([0.05,0.05,0.05]).reshape(-1,1)


    # Objective
    c = jnp.array([0.30, 0.20, 0.10]).reshape(-1,1)

    lb = jnp.array([0.0, 0.0, 0.0]).reshape(-1,1)
    ub = jnp.array([2.0, 2.0, 2.0]).reshape(-1,1)

    K = jnp.vstack([A, G])
    normK = jnp.linalg.norm(K, ord=2)

    # Compute the verified LP optimum using scipy so we have a true
    # optimal reference alongside the feasible point x_star.
    lp = linprog(
        np.array(c).ravel(),
        A_ub=np.array(G), b_ub=np.array(h).ravel(),
        A_eq=np.array(A), b_eq=np.array(b).ravel(),
        bounds=list(zip(np.array(lb).ravel(), np.array(ub).ravel())),
        method='highs'
    )
    if lp.success:
        x_opt_lp = jnp.array(lp.x).reshape(-1, 1)
    else:
        x_opt_lp = x_star  # fallback to feasible point if solve fails

    matrix_dict = {
        'K': K,
        'normK': normK,
        'A': A,
        'Ahat': G,
        'b': b,
        'bhat': h,
        'uppers': ub,
        'lowers': lb,
        'Objective': c,
        'Optimal': x_star,       # known feasible reference point
        'Optimal_LP': x_opt_lp   # verified LP optimal solution
    }

    return matrix_dict

# import jax.numpy as jnp

# def practice_prob():
#     # Equality matrix (3x3, full rank)
#     A = jnp.array([
#         [1.0, 0.0, 0.0],
#         [0.0, 1.0, 0.0],
#         [0.0, 0.0, 1.0],
#     ])

#     # Known feasible solution
#     x_star = jnp.array([0.8, 1.1, 0.9]).reshape(-1,1)
    
#     # Compute b for equality
#     b = A @ x_star

#     # Inequality matrix (3x3, independent)
#     G = jnp.array([
#         [1.0, 2.0, 0.5],
#         [0.5, 1.5, 1.0],
#         [1.0, 0.0, 1.0],
#     ])
#     #   cond_a = float(jnp.linalg.cond(A))
#     #   cond_g = float(jnp.linalg.cond(G))

#     # Slight slack so x_star is strictly feasible
#     h = G @ x_star + jnp.array([0.1, 0.1, 0.1]).reshape(-1,1)

#     # Objective (non-trivial)
#     c = jnp.array([0.3, 0.2, 0.1]).reshape(-1,1)

#     # Bounds
#     lb = jnp.array([0.0, 0.0, 0.0]).reshape(-1,1)
#     ub = jnp.array([2.0, 2.0, 2.0]).reshape(-1,1)

#     # Stacked matrix for convenience
#     K = jnp.vstack([A, G])
#     normK = jnp.linalg.norm(K, ord=2)

#     matrix_dict = {
#         'K': K,
#         'normK': normK,
#         'A': A,
#         'Ahat': G,
#         'b': b,
#         'bhat': h,
#         'uppers': ub,
#         'lowers': lb,
#         'Objective': c,
#         'Optimal': x_star
#     }

#     return matrix_dict
