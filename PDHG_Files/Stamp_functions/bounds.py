import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
def McC_bounds(loads):
    inits = loads*18
    uppers = jnp.zeros((18,1))
    lowers = uppers.copy()
    tot_upper = jnp.zeros((inits,1))
    tot_lower = tot_upper.copy()
    for n in range(1, loads +1):
        # zr, zi, v, w, Vr, Vi
        uppers = uppers.at[0:6,:].set(1200)
        lowers = lowers.at[0:6,:].set(-1200)
        uppers = uppers.at[6:12,:].set(4160**2)
        lowers = lowers.at[6:12,:].set(0)
        uppers = uppers.at[12:18,:].set(4160)
        lowers = lowers.at[12:18,:].set(-4160)
        tot_upper = tot_upper.at[18*(n-1):18*n,:].set(uppers)
        tot_lower = tot_lower.at[18*(n-1):18*n,:].set(lowers)
    return tot_upper, tot_lower
def upper_lower(num_vars,pos):
    #v1r,v1i,v2r,v2i,....,v4r,v4i, Islackr, Islacki, xr, yr, zr, xi, yi, zi, v, w
    Vupperb = 12470/jnp.sqrt(3)
    Vupperb2 = 4160/jnp.sqrt(3)
    Iupperb = 1200
    upper_bs = jnp.zeros(num_vars)
    lower_bs = upper_bs.copy()
    upper_bs = upper_bs.at[pos['lines'][0]:12].set(jnp.ones(12)*(Vupperb))
    lower_bs = lower_bs.at[pos['lines'][0]:12].set(jnp.ones(12)*(-Vupperb))
    upper_bs = upper_bs.at[12:pos['lines'][1]].set(jnp.ones(12)*(Vupperb2))
    lower_bs = lower_bs.at[12:pos['lines'][1]].set(jnp.ones(12)*(-Vupperb2))
    upper_bs = upper_bs.at[pos['generators'][0]:pos['generators'][1]].set(jnp.ones(6)*(Iupperb))
    lower_bs = lower_bs.at[pos['generators'][0]:pos['generators'][1]].set(jnp.ones(6)*(-Iupperb))
    upper_bs = upper_bs.at[pos['Mc_Vars'][0]:pos['Mc_Vars'][0]+6].set(jnp.ones(6)*(Iupperb*Vupperb*Vupperb))
    lower_bs = lower_bs.at[pos['Mc_Vars'][0]:pos['Mc_Vars'][0]+6].set(-jnp.ones(6)*(Iupperb*Vupperb*Vupperb))
    upper_bs = upper_bs.at[pos['Mc_Vars'][0]+6:pos['Mc_Vars'][0]+9].set(jnp.ones(3)*(Iupperb))
    lower_bs = lower_bs.at[pos['Mc_Vars'][0]+6:pos['Mc_Vars'][0]+9].set(jnp.ones(3)*(-Iupperb))
    upper_bs = upper_bs.at[pos['Mc_Vars'][0]+9:pos['Mc_Vars'][0]+15].set(jnp.ones(6)*(Iupperb*Vupperb2*Vupperb2))
    lower_bs = lower_bs.at[pos['Mc_Vars'][0]+9:pos['Mc_Vars'][0]+15].set(-jnp.ones(6)*(Iupperb*Vupperb2*Vupperb2))
    upper_bs = upper_bs.at[pos['Mc_Vars'][0]+15:pos['Mc_Vars'][0]+18].set(jnp.ones(3)*(Iupperb))
    lower_bs = lower_bs.at[pos['Mc_Vars'][0]+15:pos['Mc_Vars'][0]+18].set(jnp.ones(3)*(-Iupperb))
    upper_bs = upper_bs.at[pos['Mc_Vars'][0]+18:pos['Mc_Vars'][1]].set(jnp.ones(6)*(Vupperb2*Vupperb2))
    return upper_bs, lower_bs