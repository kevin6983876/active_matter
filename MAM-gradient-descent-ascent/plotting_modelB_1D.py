from numpy import loadtxt
from matplotlib import cm
import math
import cmath
import time
import os

import numpy as np

import matplotlib.pyplot as plt
from matplotlib import rc

from itertools import count
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.linalg import solve_triangular, solve_banded

#rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
## for Palatino and other serif fonts use:
#rc('font',**{'family':'serif','serif':['Palatino']})
#rc('text', usetex=True)



import time
start_time = time.time()

PI = math.pi




##############################
""" DEFINE FUNCTIONS """
###############################

from scipy.linalg import solve_triangular
#x = solve_triangular(a, b, lower=True)


def build_rect_2d_laplacian(Nx, Ny, h):
	# ----------------------------------------
	# 1. 定義一個通用的 helper 函數來產生 1D 矩陣
	# ----------------------------------------
	def make_1d_diff_matrix(N):
		# 建立 1D 差分矩陣: 對角線 -2, 左右 1
		vals = [np.ones(N), -2*np.ones(N), np.ones(N)]
		offsets = [-1, 0, 1]
		D = sparse.diags(vals, offsets, shape=(N, N)).tolil()
		
		# 週期性邊界 (Periodic BC)
		D[0, N-1] = 1
		D[N-1, 0] = 1
		return sparse.csr_matrix(D)

	# ----------------------------------------
	# 2. 分別建立 X 和 Y 的 1D 算子
	# ----------------------------------------
	Dx = make_1d_diff_matrix(Nx) # 大小 Nx * Nx
	Dy = make_1d_diff_matrix(Ny) # 大小 Ny * Ny

	Ix = sparse.identity(Nx)     # 大小 Nx * Nx
	Iy = sparse.identity(Ny)     # 大小 Ny * Ny

	# ----------------------------------------
	# 3. 利用 Kronecker Product 組合 (核心改動)
	# ----------------------------------------
	# 注意順序：
	# row-major (C-style) flatten 時，Y 是快速變化的索引 (Fast index)，X 是慢速 (Slow index)
	# 所以 X 方向的微分算子要跟 Iy 做 tensor product (作用在大的 block 上)
	# Y 方向的微分算子要跟 Ix 做 tensor product (作用在每個 block 內部)

	# 擴散算子 = (d^2/dx^2) + (d^2/dy^2)
	if Nx == 1:
		# 僅 y 方向：Lap = d^2/dy^2 = Dy/h^2（與 1D 鏈 Ly 點相同）
		return Dy / (h**2)
	if Ny == 1:
		# 僅 x 方向：Lap = d^2/dx^2 = Dx/h^2
		return Dx / (h**2)
	else:
		Lap2D = sparse.kron(Dx, Iy) + sparse.kron(Ix, Dy)
		return Lap2D / (h**2)

from scipy.linalg import solve_triangular
#x = solve_triangular(a, b, lower=True)
def apply_lap_2d(field):
	# field (Ncopy, Ly, Lx) -> lap (Ncopy, Ly, Lx)
	N_current = field.shape[0]
	flat = field.reshape(N_current, -1)
	lap_flat = (Lap_Matrix.dot(flat.T)).T
	return lap_flat.reshape(N_current, Ly, Lx)

def Hamiltonian(h, rho, theta):
	# rho, theta: (Ncopy, Ly*Lx) 以配合 Lagrangian
	rho_3d = rho.reshape(Ncopy, Ly, Lx)
	theta_3d = theta.reshape(Ncopy, Ly, Lx)
	lap_rho = apply_lap_2d(rho_3d)
	lap_theta = apply_lap_2d(theta_3d)
	det_part = apply_lap_2d(-D * lap_rho - rho_3d + rho_3d**3)
	noise_part = -0.5 * aa * theta_3d * lap_theta
	H = np.sum(det_part * theta_3d + noise_part, axis=(1, 2))
	return H

def Lagrangian(h, ds, rho, theta): #return an array of size Ncopy, axis=1 sums the colums
	rhoDot      = (np.roll(rho,-1,axis=0) - np.roll(rho,1,axis=0))/(2*ds)
	rhoDot[0,:] = (np.roll(rho,-1,axis=0) - rho)[0,:] /(ds)
	rhoDot[Ncopy-1,:] = (-np.roll(rho,1,axis=0) + rho)[Ncopy-1,:]/(ds)
	Ham = Hamiltonian(h, rho, theta)
	L =  np.sum( rhoDot * theta, axis=1 ) - Ham
	return L



################################
""" Start MAM """
##############################

# Lx = 1
# Ly = 50
# h  = 1
# Ncopy = 1600 
# Tmax = 40.


# s = np.linspace(0,Tmax,Ncopy)
# ds  = s[1]-s[0]
# dnu = s[1]-s[0]
# aa = 2.   #noise amplitude


# upward = False # choose if path from -1 to +1 (upward), or the opposite

# D     = 5



# dtau = 0.5

# r = dtau/dnu

resume_file = "checkpoints/modelB/checkpoint.npz"
if os.path.exists(resume_file):
	data = np.load(resume_file)
	rho = data['rho']
	theta = data['theta']
	iteration = data['iteration']
	Lx = data['Lx']
	Ly = data['Ly']
	h = data['h']
	Ncopy = data['Ncopy']
	Tmax = data['Tmax']
	aa = data['aa']
	D = data['D']
	dtau = data['dtau']
	upward = data['upward']
	end_iterations = data['iterations']
	plotStep = data['plotStep']
else:
	end_iterations = 0
dnu = Tmax/Ncopy
r = dtau/dnu
solRho = np.array([-1.0, 0.0, 1.0]) # rho-, rhos, rho+ 
print("end_iterations", end_iterations)
    # 1. 建立長方形的 2D Laplacian (大小是 (Lx*Ly) x (Lx*Ly))
Lap_Matrix = build_rect_2d_laplacian(Lx, Ly, h)

# 2. 建立隱式算子
I_total = sparse.identity(Lx * Ly, format='csr')
Operator_Matrix = I_total - dtau * D * Lap_Matrix

# 3. 預先分解
solve_2D = factorized(Operator_Matrix)
###### Evolve Loop (GDA Algorithm 1: path-time upwind + full reaction) ######
start_time = time.time()
print("end_iterations", end_iterations)
U = rho + theta
V = rho - theta
##################################################
'''------------ THIRD: PLOT DATA ---------'''
##################################################	
	
# Flatten space to (Ncopy, Ly*Lx) for Lagrangian/Hamiltonian and plots
rho_1d = rho.reshape(Ncopy, -1)
theta_1d = theta.reshape(Ncopy, -1)
plt.gcf()
fig = plt.figure(figsize=(10,10),layout='constrained')
# 4 subplots: 1. rho, 2. theta, 3. Lagrangian, 4. Hamiltonian 2 rows 2 columns
ax0 = fig.add_subplot(222)
ax1 = fig.add_subplot(221)
ax2 = fig.add_subplot(223)
ax3 = fig.add_subplot(224)
Lag = Lagrangian(h, dnu, rho_1d, theta_1d).real
actionS = dnu* np.sum(Lag)*h*aa

fig.suptitle(r'$N_\mathrm{copy}=$'+str(int(Ncopy))+r', box size $=('+str(Ly)+r'\times'+str(Lx)+r')$, h ='+str(h)+r', $\Delta \tau=$'+str(dtau)+r', $D=$'+str(D) +r', $T_\mathrm{max}=$'+str(Tmax)+"\n"+', Time '+ str(end_iterations*dtau), fontsize=20)

### [NEW] PLOT: Symmetry Breaking Projection (Mean vs Std)
mean_rho = np.mean(rho_1d.real, axis=1) 
std_rho  = np.std(rho_1d.real, axis=1)  	

im = ax0.scatter(std_rho, mean_rho, c=np.linspace(0,1,Ncopy), cmap='viridis', s=15, zorder=10) 
ax0.plot(std_rho, mean_rho, color='darkblue', linewidth=2, label='Instanton Path')
ax0.axvline(0, color='gray', linestyle='--', alpha=0.5, label='Homogeneous (Symmetric)')

ax0.set_xlabel(r'Inhomogeneity $\sigma_\rho$ (Std Dev)', fontsize=15)
ax0.set_ylabel(r'Mean Density $\bar{\rho}$', fontsize=15)
ax0.set_title(r'Symmetry Breaking Projection', fontsize=16)

ax0.grid(True, linestyle=':', alpha=0.6)
ax0.set_xlim(left=-0.05, right=max(std_rho.max()*1.2, 0.5)) 
ax0.set_ylim(solRho[0]-0.2, solRho[2]+0.2)
ax0.legend(loc='best', fontsize=12)
## colorbar
cbar = fig.colorbar(im, ax=ax0, shrink=0.8)
cbar.set_label(r'Time', fontsize=20)

### PLOT rho
rho_map = rho_1d.real.T  # Shape: (Ly*Lx, Ncopy)
t_edges = np.linspace(0, Tmax, Ncopy + 1)
n_space = rho_1d.shape[1]  # Ly*Lx
x_edges = np.arange(n_space + 1) - 0.5
im = ax1.pcolormesh(t_edges, x_edges, rho_map, 
					cmap='coolwarm', 
					shading='flat',
					vmin=-1.5, vmax=1.5)
cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
cbar.set_label(r'$\rho$', fontsize=20)
ax1.tick_params(axis='both', which='major', labelsize=15)
ax1.set_yticks([0, n_space-1])
ax1.set_xlabel('Time', fontsize=20)
ax1.set_ylabel('Space index (0 to L-1)', fontsize=20)
Lag = Lagrangian(h, dnu, rho_1d, theta_1d).real
actionS = dnu* np.sum(Lag)*h*aa

### PLOT theta
theta_map = theta_1d.real.T  # Shape: (Ly*Lx, Ncopy)
scale = max(abs(theta_map.min()), abs(theta_map.max()))
im2 = ax2.pcolormesh(t_edges, x_edges, theta_map, 
					cmap='bwr', 
					shading='flat',
					vmin=-scale, vmax=scale)
cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.8)
cbar2.set_label(r'$\theta$', fontsize=20)
ax2.tick_params(axis='both', which='major', labelsize=15)
ax2.set_yticks([0, n_space-1])
ax2.set_xlabel('Time', fontsize=20)
ax2.set_ylabel('Space index (0 to L-1)', fontsize=20)

### PLOT Lagrangian and Hamiltonian
ax3.set_aspect('auto')
ax3.plot(np.linspace(0,1,Ncopy), Lag*h*aa, label=r'$L(\rho,\dot\rho)$'+r', $S=$'+str("%.6f"%(actionS)), color='black'  ) 
ax3.plot(np.linspace(0,1,Ncopy), Hamiltonian(h,rho_1d, theta_1d).real*h*aa, label=r'$H(\rho,\theta)$', color='brown' ) 
plt.legend(loc='best', fontsize=14)
ax3.tick_params(axis='both', which='major', labelsize=15)
ax3.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
ax3.set_ylabel(r'$L$', fontsize=20)
ax3.set_xlim(0,1)

if(upward==True):
	plt.savefig('upward_L'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (end_iterations,)+'.png', format='png', bbox_inches='tight')
	end_time = time.time()
	print(f"Time taken: {end_time - start_time} seconds", "iteration", end_iterations)
else:
	plt.savefig('downward_L'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (end_iterations,)+'.png', format='png', bbox_inches='tight')
	end_time = time.time()
	print(f"Time taken: {end_time - start_time} seconds", "iteration", end_iterations)
plt.clf()
plt.close()
# Animate for any L
# animate_any_boxes(rho_1d.real, theta_1d.real, filename=f"boxes_L{int(Ly)}.mp4", dnu=dnu, skip=4, fps=25)












