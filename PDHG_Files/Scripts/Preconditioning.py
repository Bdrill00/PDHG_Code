import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def preconditioner(K, mat_dict):
    c = mat_dict['Objective']
    h = jnp.vstack([mat_dict['b'], mat_dict['bhat']])
    lb = mat_dict['lowers']
    ub = mat_dict['uppers']
    x_star = mat_dict.get('Optimal', None)
    eps = 1e-12

    row_norms = jnp.maximum(jnp.sum(jnp.abs(K), axis=1), eps)
    col_norms = jnp.maximum(jnp.sum(jnp.abs(K), axis=0), eps)

    D1 = jnp.diag(1.0 / jnp.sqrt(row_norms))
    D2 = jnp.diag(1.0 / jnp.sqrt(col_norms))
        
    K_hat = (K / jnp.sqrt(row_norms)[:, None]) / jnp.sqrt(col_norms)[None, :]
    
    x_star_hat = jnp.linalg.solve(D2, x_star) if x_star is not None else None
    
    ub_hat = jnp.linalg.solve(D2, ub)
    lb_hat = jnp.linalg.solve(D2, lb)
    
    A = K_hat[:mat_dict['A'].shape[0], :]
    Ahat = K_hat[mat_dict['A'].shape[0]:, :]
    cond_a = float(jnp.linalg.cond(A))
    cond_g = float(jnp.linalg.cond(Ahat))
    #print(f"cond(A) after preconditioning: {cond_a:.6e}")
    #print(f"det(A) after preconditioning: {float(jnp.linalg.det(A)):.6e}")
    #print(f"cond(G) after preconditioning: {cond_g:.6e}")
    #print(f"det(G) after preconditioning: {float(jnp.linalg.det(Ahat)):.6e}")

    
    c_hat = D2.T @ c
    h_hat = D1 @ h
    b = h_hat[:mat_dict['A'].shape[0], :]
    bhat = h_hat[mat_dict['A'].shape[0]:, :]
    
    normK_hat = jnp.linalg.norm(K_hat, ord=2)
    new_mat_dict = {
        'A': A,
        'Ahat': Ahat,
        'K': K_hat,
        'normK': normK_hat,
        'b': b,
        'bhat': bhat,
        'uppers': ub_hat,
        'lowers': lb_hat,
        'Objective': c_hat,
        'D2': D2,
    }
    if x_star_hat is not None:
        new_mat_dict['Optimal'] = x_star_hat
    return new_mat_dict