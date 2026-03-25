import jax 
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def pdhg_step(ii, step):
    e, x_var, lam, mew, mu1, mu2, Lag, gains, amp, mat_dict, stuff_change = step
    A_mat = mat_dict['A']
    Ahat = mat_dict['Ahat']
    b = mat_dict['b']
    bhat = mat_dict['bhat']
    low_ = mat_dict['lowers'].reshape(-1, 1)
    high_ = mat_dict['uppers'].reshape(-1, 1)
   
    x_var_new = x_var - gains[0] * (e
                                    + 2*amp[0]*A_mat.T@(A_mat@x_var-b)+ 2*amp[1]*Ahat.T@(Ahat@x_var-bhat)
                                    + A_mat.T @ lam + Ahat.T @ mew + mu1 - mu2)
  
    x_var_new = jnp.maximum(low_, x_var_new)
    x_var_new = jnp.minimum(x_var_new, high_)

    lam_new = lam + gains[1] * (A_mat @ x_var_new - b)
    lam_dif = jnp.linalg.norm(lam_new - lam)

    
    mew_new = jnp.maximum(0.0, mew + gains[2] * (Ahat @ x_var_new - bhat))
    mew_new = jnp.maximum(0.0, mew_new)
    mew_dif = jnp.linalg.norm(mew_new - mew)
    # mu1_new = mu1
    # mu2_new = mu2
    mu1_new = mu1 + gains[3] * (high_ - x_var
                                + 2*(e + A_mat.T@lam + Ahat.T@mew + mu1 - mu2))
    mu1_new = jnp.maximum(0, mu1_new)
    
    mu2_new = mu2 + gains[4] * (x_var - low_
                                - 2*(e + A_mat.T@lam + Ahat.T@mew + mu1 - mu2))
    mu2_new = jnp.maximum(0, mu2_new)
    
    lagval = (jnp.dot(e.ravel(),x_var_new.ravel()) + amp[0]*jnp.linalg.norm(A_mat@x_var_new - b)**2
            + amp[1]*jnp.linalg.norm(Ahat@x_var_new - bhat)**2
            + amp[2]*jnp.linalg.norm(e + A_mat.T@lam_new+Ahat.T@mew_new+mu1_new-mu2_new)**2
            + jnp.dot(lam_new.ravel(), (A_mat @ x_var_new - b).ravel())
            + jnp.dot(mew_new.ravel(), (Ahat @ x_var_new - bhat).ravel())
            + jnp.dot(mu1_new.ravel(), (x_var_new - high_).ravel())
            + jnp.dot(mu2_new.ravel(), (low_ - x_var_new).ravel()))
    Lag = Lag.at[ii].set(lagval)
    print(x_var_new)
    stuff_change = stuff_change.at[ii, 0].set(jnp.dot(e.ravel(), x_var_new.ravel()))
    stuff_change = stuff_change.at[ii, 1].set(lam_dif)
    stuff_change = stuff_change.at[ii, 3].set(mew_dif)

    return (e,x_var_new,lam_new,mew_new,mu1_new,mu2_new,Lag,gains,amp, mat_dict, stuff_change)

    # x_var = x_var-eta*()
def pdhg_fun(mat_dict,inv_eta, nsteps=1000):
    
    counter = 0
    e_x = mat_dict['Objective'].reshape(-1,1)
    lambda_init = jnp.zeros((mat_dict['A'].shape[0],1))
    mew_0 = jnp.zeros((mat_dict['Ahat'].shape[0],1))
    n = mat_dict['A'].shape[1]
    mu_1 = jnp.zeros((n,1))
    mu_2 = jnp.zeros((n,1))
    Lag_size = jnp.zeros(nsteps)
    stuff_change = jnp.zeros((nsteps,3))
    nA  = jnp.linalg.svd(mat_dict['A'], compute_uv=False)[0]
    nAh = jnp.linalg.svd(mat_dict['Ahat'], compute_uv=False)[0]
    K = jnp.vstack([mat_dict['A'], mat_dict['Ahat']])
    nK = jnp.linalg.svd(K, compute_uv=False)[0]
    rho_1 = 1e-2
    rho_2 = 1e-2
    rho_3 = 1e-2
    amp = [rho_1, rho_2, rho_3]
    L = (nK**2) + 4*amp[0]*(nA**2) + 4*amp[1]*(nAh**2) + 4*amp[2]
    eta = 0.9 / L
    gains = [eta, eta, eta, eta, eta]
    
    x_v = jnp.ones_like(e_x).reshape(-1,1)
    # x_v = jnp.array([7199.557856794634,-3599.778928397315,-3599.778928397315,0.0,-6235.000000000001,6235.000000000001,7089.843225451739,-3532.935939018905,-3561.487128086841,36.557369489998564,-6160.1633307530265,6128.353697415641,422.26524831368806,-254.33323232923476,-144.319490850713,-138.20383876238157,-291.23274970286957,400.77025340815817,11.165052145885511,-3.872872488881967,-0.8402991824627861,-1.2235510399391387,-10.820109826166117,1.1670703472441346,98.9857528497214,-400.32076984763285,306.77467000468755,-400.32076984763387,131.56332159674685,275.0574929483946,9515213.397758484,-8201961.769035339,-247555.09385681152,9515213.397758484,-8201961.769035339,-247555.09385681152,296.71931202793417,-1200.0,919.5865709034915,-5967929.336274147,-8049952.863523483,1416641.234389305,-5967929.336274147,-8049952.863523483,1416641.234389305,-1200.0,394.3737068056307,824.511282948697,0.0,0.0,0.0,0.0,0.0,0.0]).reshape(-1,1)
    step_pdhg = (e_x,x_v,lambda_init,mew_0,mu_1,mu_2,Lag_size,gains,amp, mat_dict, stuff_change)
    for i in range(nsteps):
        step_pdhg = pdhg_step(i, step_pdhg)
        # if i>0:
        #     lag_list = step_pdhg[6]
        #     Lag1 = lag_list[i]
        #     Lag2 = lag_list[i-1]
        #     # print(jnp.linalg.norm(Lag1-Lag2))
        #     print(jnp.linalg.norm(Lag1-Lag2))
        #     if jnp.linalg.norm(Lag1-Lag2) <=1e-3:
        #         print('termination criteria met')
        #         break
        counter +=1
    e_zra,x_opt,lambda_opt,mew_opt,m1_opt,m2_opt,Lag_final,gains,amp,\
    mat_dict, delta_stuff= step_pdhg

    return Lag_final, x_opt, lambda_opt, mew_opt, delta_stuff, counter
