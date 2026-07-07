import numpy as np
import matplotlib.pyplot as plt

def velocity_field(xx, yy, Lx, Ly, nx, ny, R=250.0, sigma=30.0):    
    # interesting looking velocity field

    r = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)
    
    speed_profile = np.exp(-((r - R)**2) / (2 * sigma**2)) * 4e-2
    
    u = -speed_profile * np.sin(theta)
    v = speed_profile * np.cos(theta)
    
    mask = r < 1e-10
    u[mask] = 0
    v[mask] = 0

    ###
    # another example of a velocity field
    # u[   :   ,   :   ] = np.sin(yy*4*np.pi/(Lx))/50  	# custom velocity field
    # v[   :   ,   :   ] = np.sin(xx*2*np.pi/(Ly))/200		# custom velocity field
    
    speed = np.sqrt(u**2 + v**2)
    
    return u, v, speed

def init():

    global k, Lx, Ly, T, dt, nx, ny, nt, dx, dy, x, y, xx, yy, c, u, v
    global max_v, speed
    ####
    # physical values
    #k = 1.43e-7 				# m^2/s
    k = 8e-2 				# m^2/s
    Lx = 500					# m
    Ly = 500					# m
    T = 25000                    # s
    dt = 1/2 					# s
    
    ####
    # grid values
    nx = 500
    ny = 500
    nt = 500

    ####
    # grid initialization
    x = np.linspace(-Lx, Lx, nx+1)
    y = np.linspace(-Ly, Ly, ny+1)
    dx = (x[-1]-x[0]) / nx
    dy = (y[-1]-y[0]) / ny
    # indexing is [y,x]
    xx, yy = np.meshgrid(x, y)
    
    c = np.ones_like(xx)
    u = np.zeros_like(c)
    v = np.zeros_like(c)
    
    c[200:300,   :   ] = 100		# custom conc field
    
    
    u, v, speed = velocity_field(xx, yy, Lx, Ly, nx, ny,
                                      R=250.0, sigma=30.0)

def no_flux_bounds(x):
    """
    x - matrix NxM
    y - matrix (N+2)x(M+2) such that column 0 = column 1, column N+2 = column N+1,
                                     row 0 = row 1, row M+2 = row M+1
    
    Boundary condition is defined as no flux, requiring c_boundary = c_first_cell_inside
    Corner values are extended outwards in x, y, and diagonal directions
    
    """
    N = np.shape(x)[0] + 2
    M = np.shape(x)[1] + 2
    y = np.empty((N,M))
    
    # centre of the matrix
    y[1:-1,1:-1] = x
    
    # rowwise 
    y[0,:] = y[1,:]
    y[N-1,:] = y[N-2,:]
    
    # columnwise 
    y[:,0] = y[:,1]
    y[:,M-1] = y[:,M-2]
    
    return y

def advect(c, u, v, dt, dx, dy):
    """
    cn - updated concentration field
    """
    dcdx = c[:,2:] - c[:,:-2]
    dcdy = c[2:,:] - c[:-2,:]
    
    # removing extra dimensions for compatibility with reduced u and v
    dcdx = dcdx[1:-1,:]
    dcdy = dcdy[:,1:-1]

    # reducing u and v
    u = u[1:-1,1:-1]
    v = v[1:-1,1:-1]
    
    #dtdx = no_flux_bounds(dtdx[:,1:-1])
    #dtdy = no_flux_bounds(dtdy[1:-1,:])
    c_advection_contribution = (u * dcdx)/(2*dx) + (v * dcdy)/(2*dy)
    
    return c_advection_contribution

def diffuse(c, k, dx, dy):
    """
    c - concentration matrix
    k - heat diffusivity
    dx, dy - longitudinal and latitudinal step lenghts
    
    discretization
        d2c/dx2 = (cf-2c+cb)/dx^2
    
    temporary variables
        cf - forward cell value, as shown in the discretization
        cb - behind cell value, as shown in the discretization
    """
    
    cfx     = c[ :  ,  2:   ]
    cx      = c[ :  ,  1 :-1]
    cbx     = c[ :  ,    :-2]
    cfy     = c[2:  ,    :  ]
    cy      = c[1:-1,    :  ]
    cby     = c[ :-2,    :  ]
    
    dcx = (cfx-2*cx+cbx)[1:-1,:]
    dcy = (cfy-2*cy+cby)[:,1:-1]
    
    diffusion_contribution = k*(dcx/dx**2 + dcy/dy**2)
    
    return diffusion_contribution

def advance(c, dt, A, D):
    c = (A + D)*dt + c[1:-1,1:-1]
    #print(np.max(A))
    #print(np.max(D))
    c = no_flux_bounds(c)
    
    return c


#############################
####        Main loop
#############################

init()


CFL_adv = dt*(np.max(u)/dx + np.max(v)/dy)
CFL_dif = dt*2*k/dx**2

# values chosen so that CFL_adv < 0.1
print("Advective CFL = ", CFL_adv)

#value of k chosen that animation looks interesting and the simulation doesnt break
# not based on physical values
print("Diffusive CFL = ", CFL_dif)

# used to check for mass conservation
c_total = np.array([])


for t in np.arange(0, T+1, dt):
#for t in np.arange(0, 2500+1, dt):    
    
    advection = advect(c, u, v, dt, dx, dy)
    diffusion = diffuse(c, k, dx, dy)
    c = advance(c, dt, advection, diffusion)
    
    
    if(t % 2500 == 0): 
        # checking for mass conservation
        c_total = np.append(c_total, np.sum(c))
        print(f"t = {t:7}\t, c_total = {np.sum(c):10.2} ")
        
        fig, ax = plt.subplots()
        cc = ax.pcolormesh(xx, yy, c, cmap='RdBu', vmin=1, vmax=100)
        ax.set_title(f"t = {t} s")
        fig.colorbar(cc, ax=ax)
        plt.savefig(f'C:\\Users\\lukad\\mypy\\timesteps\\step_{t:08}.png')
        plt.close()
    
print("Simulation done")
