
def states(num_nodes,generators,loads,phases):
    # num_nodes = 4
    # generators = 1
    # loads = 1
    # vSlack = 12470 / jnp.sqrt(3)
    variables = []  # combined variable list
    positions = {}  # dictionary to store ranges
    # Node voltages
    start = len(variables)
    for n in range(1, num_nodes+1):
        for p in phases:
            variables.append(f"v{n}r{p}")
        for p in phases:
            variables.append(f"v{n}i{p}")
    end = len(variables)
    positions['lines'] = (start, end)
    # print('Lines',positions['lines'])
    # Generator currents
    start = len(variables)
    for n in range(1, generators+1):
        for p in phases:
            variables.append(f"Igr{p}")
        for p in phases:
            variables.append(f"Igi{p}")
    end = len(variables)
    positions['generators'] = (start, end)
    #McCormick Variables
    start = len(variables)
    for n in range(1, loads +1):
        for p in phases:
            variables.append(f"xr{n}{p}")
        for p in phases:
            variables.append(f"yr{n}{p}")
        for p in phases:
            variables.append(f"zr{n}{p}")
        for p in phases:
            variables.append(f"xi{n}{p}")
        for p in phases:
            variables.append(f"yi{n}{p}")
        for p in phases:
            variables.append(f"zi{n}{p}")
        for p in phases:
            variables.append(f"v{n}{p}")
        for p in phases:
            variables.append(f"w{n}{p}")
    end = len(variables)
    positions['Mc_Vars'] = (start,end)
    #create upper and lower bounds
    return variables, num_nodes, positions