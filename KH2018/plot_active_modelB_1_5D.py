import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as sp_fft



import time
start_time = time.time()

PI = math.pi

def normL2(h, array): #norm L2, spacing h for integration
	norm = math.sqrt( h * np.sum( np.square( array.real ) ) )
	return norm

def normL2Big(h, array): #norm L2, spacing h for integration
	norm = np.sqrt( h * np.sum( np.square( array.real ), axis=1 ) )
	return norm




##############################
""" DEFINE FUNCTIONS """
###############################

from scipy.linalg import solve_triangular
#x = solve_triangular(a, b, lower=True)

def apply_lap_2d(field):
    # 完全捨棄有限差分矩陣，改用絕對精準的傅立葉頻域計算 Laplacian
    # field 的形狀為 (N_current, Ly, Lx)
    field_k = sp_fft.fft2(field, axes=(1, 2))
    
    # 乘上我們早就準備好的 2D 頻域 k^2 矩陣
    # k2_2d 的形狀是 (Ly, Lx)，Numpy 會自動漂亮地廣播 (Broadcast) 到所有 Ncopy 身上
    lap_k = -k2_2d * field_k
    
    # 轉回實數空間
    return sp_fft.ifft2(lap_k, axes=(1, 2)).real

def apply_grad_y(field):
    """
    ∂_y field (1D along y), via FFT.
    field shape: (N_current, Ly, Lx)
    returns: same shape (real part)
    """
    field_k = sp_fft.fft2(field, axes=(1, 2))
    grad_k = 1j * KY * field_k          # ∂_y ↔ i*k_y
    return sp_fft.ifft2(grad_k, axes=(1, 2)).real
def Hamiltonian_KH_1D(Pe, rho, m, p_rho, p_m):
    """
    KH Hamiltonian (1D along y).
    Inputs are flattened in space: (Ncopy, Ly*Lx) like your current Hamiltonian().
    Returns H per path slice: shape (Ncopy,)
    """
    rho3 = rho.reshape(Ncopy, Ly, Lx)
    m3   = m.reshape(Ncopy, Ly, Lx)
    pr3  = p_rho.reshape(Ncopy, Ly, Lx)
    pm3  = p_m.reshape(Ncopy, Ly, Lx)

    drho = apply_grad_y(rho3)
    dm   = apply_grad_y(m3)
    gpr  = apply_grad_y(pr3)
    gpm  = apply_grad_y(pm3)

    C11 = rho3 * (1.0 - rho3)
    C12 = m3   * (1.0 - rho3)
    C22 = rho3-m3**2

    # Drift terms
    term1 = gpr * (Pe * m3 * (1.0 - rho3) - drho)
    term2 = gpm * (Pe * rho3 * (1.0 - rho3) - dm)
    term_react = -2.0 * pm3 * m3

    # Conserved-noise quadratic form: (∂p)^T C (∂p) in 1D
    term_quad = C11 * (gpr**2) + 2.0 * C12 * (gpr * gpm) + C22 * (gpm**2)

    # Nonconserved piece
    term_noncons = 2.0*rho3 * (pm3**2)

    H_density = term1 + term2 + term_react + term_quad + term_noncons
    return np.sum(H_density, axis=(1, 2))


def Lagrangian_KH_1D(Pe, ds, rho, m, p_rho, p_m):
    """
    L = sum( rhoDot*p_rho + mDot*p_m ) - H
    All inputs: (Ncopy, Ly*Lx)
    Returns L per slice: shape (Ncopy,)
    """
    rhoDot = (np.roll(rho, -1, axis=0) - np.roll(rho, 1, axis=0)) / (2*ds)
    mDot   = (np.roll(m,   -1, axis=0) - np.roll(m,   1, axis=0)) / (2*ds)

    rhoDot[0, :]     = (np.roll(rho, -1, axis=0) - rho)[0, :] / ds
    rhoDot[Ncopy-1,:]= (-np.roll(rho, 1, axis=0) + rho)[Ncopy-1, :] / ds
    mDot[0, :]       = (np.roll(m, -1, axis=0) - m)[0, :] / ds
    mDot[Ncopy-1,:]  = (-np.roll(m, 1, axis=0) + m)[Ncopy-1, :] / ds

    Ham = Hamiltonian_KH_1D(Pe, rho, m, p_rho, p_m)
    kin = np.sum(rhoDot * p_rho + mDot * p_m, axis=1)
    return kin - Ham


################################
""" Start MAM """
##############################

resume_file = "KHcheckpoints/checkpoint1_3_14.npz"
if os.path.exists(resume_file):
	data = np.load(resume_file)
	rho = data['rho']
	m = data['m']
	p_rho = data['p_rho']
	p_m = data['p_m']
	iteration = data['iteration']
	Lx = int(data['Lx'])
	Ly = int(data['Ly'])
	h = data['h']
	Ncopy = data['Ncopy']
	Tmax = data['Tmax']
	Pe = data['Pe']
	dtau = data['dtau']
	upward = data['upward']
	end_iterations = data['iterations']
	# plotStep = data['plotStep']
	start_iter = end_iterations + 1
else:
	start_iter = 0
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
gamma = 0.5   # 與 modified 相同，壓制高頻
# 2D Fourier 波數（與 fft2(..., axes=(1,2)) 對應）
kx = 2 * PI * sp_fft.fftfreq(Lx, d=h)
ky = 2 * PI * sp_fft.fftfreq(Ly, d=h)
# 若 Lx 或 Ly 為 1，確保為 1D 且長度正確
if np.isscalar(kx) or kx.size == 1:
    kx = np.atleast_1d(kx)
if np.isscalar(ky) or ky.size == 1:
    ky = np.atleast_1d(ky)
KY, KX = np.meshgrid(ky, kx, indexing='ij')   # shape (Ly, Lx)
k2_2d = KX**2 + KY**2
k4_2d = k2_2d**2
k4_flat = k4_2d.ravel()   # shape (Ly*Lx,) 與 U_Fourier.reshape(Ncopy,-1) 的 column 對應
k2_flat = k2_2d.ravel()   # [新增] 準備 k2 的 flat 陣列
rho_0 = 0.45
dnu = Tmax/Ncopy
r = dtau/dnu
s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
start_time = time.time()
print("end_iterations", end_iterations)
U_rho = rho + p_rho
U_m = m + p_m
V_rho = rho - p_rho
V_m = m - p_m
##################################################
'''------------ THIRD: PLOT DATA ---------'''
##################################################	
rho_1d = rho.reshape(Ncopy, -1)
m_1d = m.reshape(Ncopy, -1)
pr_1d = p_rho.reshape(Ncopy, -1)
pm_1d = p_m.reshape(Ncopy, -1)
plt.gcf()
if os.path.exists(f'local.txt'):
	fig = plt.figure(figsize=(10,10),layout='constrained')
else:
	fig = plt.figure(figsize=(10,10),constrained_layout=True)
# 4 subplots: 1. rho, 2. theta, 3. Lagrangian, 4. Hamiltonian 2 rows 2 columns
ax0 = fig.add_subplot(325)
ax1 = fig.add_subplot(321)
ax2 = fig.add_subplot(322)
ax3 = fig.add_subplot(323)
ax4 = fig.add_subplot(324)
ax5 = fig.add_subplot(326)
Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
actionS = dnu* np.sum(Lag)*h

fig.suptitle(r'$N_t=$'+str(int(Ncopy))+r', $N_x=$'+str(Ly)+', h='+str(h)+r', $\Delta \tau=$'+str("%.1e"%dtau)+r', $Pe=$'+str(Pe) +'\n'+r'$T_\mathrm{max}=$'+str("%.1f"%Tmax)+r', $S=$'+str("%.6f"%(actionS))+r', $\tau=$ '+ str(end_iterations*dtau), fontsize=20)

### [NEW] PLOT: Symmetry Breaking Projection (Mean vs Std)
mean_rho = np.mean(rho_1d.real, axis=1) 
mean_m = np.mean(m_1d.real, axis=1)
std_rho  = np.std(rho_1d.real, axis=1)  	
std_m = np.std(m_1d.real, axis=1)

im1 = ax0.scatter(std_rho, mean_rho, c=np.linspace(0,1,Ncopy), cmap='bwr', s=15, zorder=10) 
im2 = ax0.scatter(std_m, mean_m, c=np.linspace(0,1,Ncopy), cmap='viridis', s=15, zorder=10) 
ax0.plot(std_rho, mean_rho, color='darkblue', linewidth=2, label='Instanton Path')
ax0.plot(std_m, mean_m, color='darkred', linewidth=2, label='Instanton Path')
ax0.axvline(0, color='gray', linestyle='--', alpha=0.5, label='Homogeneous (Symmetric)')

ax0.set_xlabel(r'Inhomogeneity $\sigma_\rho$ (Std Dev)', fontsize=15)
ax0.set_ylabel(r'Mean Density $\bar{\rho}$', fontsize=15)
ax0.set_title(r'Symmetry Breaking Projection', fontsize=16)

ax0.grid(True, linestyle=':', alpha=0.6)
ax0.set_xlim(left=-0.05, right=max(std_rho.max()*1.2, 0.5)) 
ax0.set_ylim(0, 1.5)
# ax0.legend(loc='best', fontsize=12)
## colorbar
cbar1 = fig.colorbar(im1, ax=ax0, shrink=0.8)
cbar2 = fig.colorbar(im2, ax=ax0, shrink=0.8)
cbar1.set_label(r'$\sigma_\rho$', fontsize=20)
cbar2.set_label(r'$\sigma_m$', fontsize=20)

### PLOT rho
mid_x = Lx // 2
rho_slice = rho[:, :, mid_x].real.T
t_edges = np.linspace(0, Tmax, Ncopy + 1)
y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
im = ax1.pcolormesh(t_edges, y_edges, rho_slice, 
					cmap='bwr', 
					shading='flat',
					vmin=0, vmax=1)
cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
cbar.set_label(r'$\rho(x_{mid}, y, t)$', fontsize=20)
ax1.tick_params(axis='both', which='major', labelsize=15)
ax1.set_yticks([0, Ly-1])
ax1.set_xlabel('Time', fontsize=20)
ax1.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)
Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
actionS = dnu* np.sum(Lag)*h

### PLOT m
mid_x = Lx // 2
m_slice = m[:, :, mid_x].real.T
t_edges = np.linspace(0, Tmax, Ncopy + 1)
y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
im2 = ax2.pcolormesh(t_edges, y_edges, m_slice, 
					cmap='bwr', 
					shading='flat',
					vmin=-0.5, vmax=0.5)
cbar = fig.colorbar(im2, ax=ax2, shrink=0.8)
cbar.set_label(r'$m(x_{mid}, y, t)$', fontsize=20)
ax2.tick_params(axis='both', which='major', labelsize=15)
ax2.set_yticks([0, Ly-1])
ax2.set_xlabel('Time', fontsize=20)
ax2.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)
Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
actionS = dnu* np.sum(Lag)*h

### PLOT p_rho
p_rho_slice = p_rho[:, :, mid_x].real.T
im3 = ax3.pcolormesh(t_edges, y_edges, p_rho_slice, 
					cmap='bwr', 
					shading='flat',
					vmin=-0.02, vmax=0.02)
cbar3 = fig.colorbar(im3, ax=ax3, shrink=0.8)
cbar3.set_label(r'$p_\rho(x_{mid}, y, t)$', fontsize=20)
ax3.tick_params(axis='both', which='major', labelsize=15)
ax3.set_yticks([0, Ly-1])
ax3.set_xlabel('Time', fontsize=20)
ax3.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

### PLOT p_m
p_m_slice = p_m[:, :, mid_x].real.T
im4 = ax4.pcolormesh(t_edges, y_edges, p_m_slice, 
					cmap='bwr', 
					shading='flat',
					vmin=-0.005, vmax=0.005)
cbar4 = fig.colorbar(im4, ax=ax4, shrink=0.8)
cbar4.set_label(r'$p_m(x_{mid}, y, t)$', fontsize=20)
ax4.tick_params(axis='both', which='major', labelsize=15)
ax4.set_yticks([0, Ly-1])
ax4.set_xlabel('Time', fontsize=20)
ax4.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

### PLOT Lagrangian and Hamiltonian
ax5.set_aspect('auto')
ax5.plot(np.linspace(0,1,Ncopy), Lag*h, label=r'$L(\rho,\dot\rho)$', color='black'  ) 
ax5.plot(np.linspace(0,1,Ncopy), Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real*h, label=r'$H(\rho,m,\dot\rho,\dot m)$', color='brown' , linestyle='-.') 
# rhoDot_1d = (np.roll(rho_1d, -1, axis=0) - np.roll(rho_1d, 1, axis=0)) / (2*ds)
# mDot_1d = (np.roll(m_1d, -1, axis=0) - np.roll(m_1d, 1, axis=0)) / (2*ds)
# kin = np.sum(rhoDot_1d * pr_1d + mDot_1d * pm_1d, axis=1)
# ax5.plot(np.linspace(0,1,Ncopy), kin, 'b', label=r'Kinetic $\sum p \dot{q}$')
plt.legend(loc='best', fontsize=14)
ax5.tick_params(axis='both', which='major', labelsize=15)
ax5.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
ax5.set_ylabel(r'$L$', fontsize=20)
ax5.set_xlim(0,1)
ax5.set_ylim(1.1*min(Lag[2:-10].min()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].min()*h), max(Lag[2:-10].max()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].max()*h)*1.2)
		


if(upward==True):
	plt.savefig('upward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (end_iterations,)+'.png', format='png', bbox_inches='tight')
else:
	plt.savefig('downward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (end_iterations,)+'.png', format='png', bbox_inches='tight')
plt.clf()
plt.close()