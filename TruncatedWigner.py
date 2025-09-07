########Physical parameters########
lambd = 0.1   #coupling lambda
r0 = 1
theta0 = 0    #alpha0=r0*exp(i*theta0)
T = 20        #time range

#########Numerical parameters exact diagonalization#########
L = 10        #lattice size; make sure that L/2>>sqrt(2)*r0
N = 200       #number of lattice points; increase until convergence (depends on lambd and L)

#########Numerical parameters truncated Wigner########
runs = 10000   #number of classical trajectories used for the Monte Carlo sampling of the Wigner function
dt = 0.05     #time step


##############################################
import numpy as np
import matplotlib.pyplot as plt 
from scipy.integrate import odeint


alpha0 = r0*np.exp(1j*theta0)

########Exact diagonalization########
x = np.linspace(-L/2, L/2, N)            
eps = L/(N-1)

def V(i):             
    return 0.5*x[i]**2+lambd*x[i]**4
H = np.zeros((N, N))     
for i in range(0, N, 1):
    H[i][i] = V(i)+1/eps**2
for i in range(0, N-1, 1):
    H[i][i+1] = -0.5/eps**2
    H[i+1][i] = -0.5/eps**2
eigenvalues,eigenvectors = np.linalg.eigh(H)    

psi0 = 1/np.pi**0.25*np.exp(-(x-np.sqrt(2)*np.real(alpha0))**2/2+1j*np.sqrt(2)*np.imag(alpha0)*x)

xt = np.array([])
for t in np.arange(0, T, dt):
    psit = eigenvectors@np.diag(np.exp(-1j*eigenvalues*t))@np.conj(np.transpose(eigenvectors))@psi0
    xt = np.append(xt,np.real(np.conj(psit)@np.diag(x)@psit)*eps)
    
plt.plot(np.arange(0, T, dt),xt, color="blue")


########Truncated Wigner########
def f(x,t):
    return [x[1],-x[0]-4*lambd*x[0]**3]

t = np.arange(0,T,dt)
xt = np.zeros(len(t))
for i in range(runs):
    x0 = np.sqrt(2)*np.real(alpha0)+1/np.sqrt(2)*np.random.normal()
    p0 = np.sqrt(2)*np.imag(alpha0)+1/np.sqrt(2)*np.random.normal()
    xt += np.transpose(odeint(f,np.array([x0,p0]),t))[0]
xt /= runs

plt.plot(t, xt, color="green")


########Classical########
x0 = np.sqrt(2)*np.real(alpha0)
p0 = np.sqrt(2)*np.imag(alpha0)
xt = np.transpose(odeint(f,np.array([x0,p0]),t))[0]

plt.plot(t, xt, "--", color="black")



##############################################
plt.grid(True)
plt.xlabel("t")
plt.ylabel("x")
plt.legend(["Exact", "Trunc. Wig.", "Classical"], loc="upper right")
plt.show()