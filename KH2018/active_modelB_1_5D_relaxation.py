import math
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
import time
start_time = time.time()
PI = math.pi
Lx = 1
Ly = 1200
h  = 0.05
Ncopy =400
Tmax = 100.
s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
Pe = 6.0   # TODO: pick your Péclet-like parameter (must match KH paper's convention)
upward = True # choose if path from -1 to +1 (upward), or the opposite
rho_0 = 0.55
dtau = 0.1 
# theoreticla spinodal points
high =3/4+1/4*np.sqrt(1-16/Pe**2)
low =3/4-1/4*np.sqrt(1-16/Pe**2)
print('theoretical spinodal points: high =', high, 'low =', low)
r = dtau/dnu
print('conditions: Ly,Lx,Ncopy =', Ly,Lx,Ncopy, 'h =', h, 'Pe =', Pe, 'dtau =', dtau, 'Tmax =', Tmax)
gamma = 2.0   # 與 modified 相同，壓制高頻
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
########## ARRAY CREATION
rho   = np.zeros((Ncopy, Ly, Lx), dtype=complex)
m     = np.zeros((Ncopy, Ly, Lx), dtype=complex)
p_rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
p_m   = np.zeros((Ncopy, Ly, Lx), dtype=complex)

y_coords = np.arange(Ly)
x_coords = np.arange(Lx)
Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')
if(upward==True):
	# W = Ly/2
	# interface_thickness = 12  # 介面的平滑度 (建議 2~3，讓 FFT 算導數時不會爆炸)
	# print(interface_thickness, '介面厚度，請確認是否足夠平滑以避免 FFT 導數爆炸')
	# profile = 0.5*(np.tanh((Y - (Ly/2.0 - W/2.0)) / interface_thickness) - np.tanh((Y - (Ly/2.0 + W/2.0)) / interface_thickness))

	# rho1 = profile + 0j
	# # 1. 重新分配寬度與中心點
	# # 假設 Ly 是總長度 (index 或物理長度)
	# W_total = Ly / 2.0  # 總的高密度區寬度
	# w_single = W_total / 2.0 # 每個 dense phase 的寬度

	# # 設定兩個中心點，分別在 1/4 和 3/4 的位置
	# point1 = 0.33
	# c1 = Ly * point1
	# c2 = Ly * (1-point1)

	# interface_thickness = 5.0 

	# # 2. 疊加兩個條紋 (Stripe)
	# stripe1 = 0.5 * (np.tanh((Y - (c1 - w_single/2)) / interface_thickness) - 
	# 					np.tanh((Y - (c1 + w_single/2)) / interface_thickness))
	# stripe2 = 0.5 * (np.tanh((Y - (c2 - w_single/2)) / interface_thickness) - 
	# 					np.tanh((Y - (c2 + w_single/2)) / interface_thickness))

	# profile = stripe1 + stripe2

	# 後續的 rho1 處理保持不變
	# rho1 = profile + 0j
	# if rho_0 > 0.5:
	# 	rho1 = (rho1*(1-rho_0)*2+2*rho_0-1)/np.mean(rho1*(1-rho_0)*2+2*rho_0-1)*rho_0
	# else:
	# 	rho1 = rho1/np.mean(rho1)*rho_0
	rho1 = rho_0*np.ones((Ly,Lx), dtype=complex)
	rho1_k = sp_fft.fft2(rho1.real)
	grad_rho1 = sp_fft.ifft2(1j * KY * rho1_k).real
	m1 = np.zeros((Ly,Lx), dtype=complex)
	m1_real = (1.0 / Pe) * grad_rho1 / (1.0 - rho1.real)
	m1 = m1_real + 0j
	
print('rho1 mean',np.mean(rho1),'m1 mean',np.mean(m1))
print("Relaxing Initial and Final states to exact Model B equilibria...")
dt_relax = 0.0001  # 對於你設定的 h=0.3, D=0.002，這個步長非常安全
relax_steps = 20000


def relax_kh_physical_states(rho_state, m_state, tol=1e-8, max_steps=5000000):
	rho_2d = rho_state.copy().real
	m_2d   = m_state.copy().real
	target_mass = np.mean(rho_2d)
	print("開始尋找 KH2018 物理穩態 (dot(rho)=dot(m)=0)...")
	
	for step in range(1, max_steps + 1):
		rho_2d = np.clip(rho_2d, -0.1, 1.1)  # 容許一點點數值超調，但不能噴發
		m_2d = np.clip(m_2d, -2.0, 2.0)      # m 同樣需要限制
		rho_old = rho_2d.copy()
		m_old   = m_2d.copy()
		rho_k = sp_fft.fft2(rho_2d)
		m_k   = sp_fft.fft2(m_2d)
		rho_dd = sp_fft.ifft2(-k2_2d * rho_k).real
		m_dd   = sp_fft.ifft2(-k2_2d * m_k).real
		fm = m_2d * (1.0 - rho_2d)
		fr = rho_2d * (1.0 - rho_2d)
		grad_fm = sp_fft.ifft2(1j * KY * sp_fft.fft2(fm)).real
		grad_fr = sp_fft.ifft2(1j * KY * sp_fft.fft2(fr)).real		
		dot_rho = rho_dd - Pe * grad_fm
		dot_m   = m_dd   - Pe * grad_fr - 2.0 * m_2d
		rho_2d = rho_2d + dt_relax * dot_rho
		m_2d   = m_2d   + dt_relax * dot_m
		rho_2d = rho_2d - np.mean(rho_2d) + target_mass
		if step % 10000 == 0:
			# max_resid_rho = np.max(np.abs(dot_rho))
			# max_resid_m   = np.max(np.abs(dot_m))
			rho_change = np.max(np.abs(rho_2d - rho_old))
			m_change   = np.max(np.abs(m_2d - m_old))
			# print(f"   [Step {step:5d}] |dot(rho)|_inf = {max_resid_rho:.2e} |dot(m)|_inf = {max_resid_m:.2e}")
			print(f"   [Step {step:5d}] |rho change|_inf = {rho_change:.2e} |m change|_inf = {m_change:.2e}")
			fig_states, axs = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
			mid_x = Lx // 2
			im_u1 = axs[0].imshow(rho_2d.real, cmap='bwr', vmin=0, vmax=1, origin='lower', aspect='auto')
			axs[0].set_title("Unrelaxed State (rho1)")
			axs[0].set_xlabel("x index")
			axs[0].set_ylabel("y index")
			# Panel [0, 1]: Unrelaxed m1
			im_u2 = axs[1].imshow(m_2d.real, cmap='bwr', vmin=m_2d.real.min(), vmax=m_2d.real.max(), origin='lower', aspect='auto')
			axs[1].set_title("Unrelaxed State (m1)")
			axs[1].set_xlabel("x index")
			axs[1].set_ylabel("y index")
			fig_states.colorbar(im_u2, ax=axs[1], shrink=0.8, label=r"$m$")

			# Panel [0, 2]: Unrelaxed 1D Cross-section
			axs[2].plot(np.arange(Ly)*h,rho_2d.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
			axs[2].axhline(1, color='gray', linestyle=':', alpha=0.5)
			axs[2].axhline(high, color='blue', linestyle='--')
			axs[2].axhline(low, color='red', linestyle='--')
			axs[2].set_title(f"1D Cross-section (at x={mid_x})")
			axs[2].set_ylim(0, 1.1)
			axs[2].set_xlabel("y index")
			axs[2].set_ylabel(r"Density $\rho$")
			axs[2].legend()
			fig_states.suptitle("Pe="+str(Pe)+', rho_0='+str(rho_0), fontsize = 20)
			relax_plot_name = f'relaxed_fig/relaxed_states_Ly{Ly}_Lx{Lx}_Pe{Pe}_step{step}.png'
			plt.savefig(relax_plot_name, dpi=150, facecolor='white')
			plt.close()
			if rho_change < tol and m_change < tol:
				print(f"✅ 成功！第 {step} 步抵達 KH2018 物理穩態！")
				break
	if step == max_steps:
		print("⚠️ 警告：達到最大步數但尚未完全收斂，請考慮增加 max_steps 或檢查初始物理設定。")
	return rho_2d + 0j, m_2d + 0j
resume_file_name='KHcheckpoints/relaxation_Pe6_0.55/test.npz'
import os
if os.path.exists(resume_file_name):
	print(f"[*] 發現先前的放鬆檔案 {resume_file_name}，正在載入...")
	data = np.load(resume_file_name)
	rho1 = data['rho1']
	m1 = data['m1']
	print(f"[*] 成功載入放鬆狀態，繼續使用這些狀態進行後續分析。")
rho1_unrelaxed = rho1.copy()
m1_unrelaxed = m1.copy()
print("--- 放鬆起點 (rho1, m1) ---")
rho1, m1 = relax_kh_physical_states(rho1, m1, max_steps=10000000)
#save the relaxed states for later use
# if the folder does not exist, create it
if not os.path.exists(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}'):
	os.makedirs(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}')
np.savez(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}/relaxed_states_Pe{int(Pe)}.0_{rho_0}.npz', rho1=rho1,rho1_unrelaxed=rho1_unrelaxed, m1=m1,m1_unrelaxed=m1_unrelaxed)

fig_states, axs = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
mid_x = Lx // 2
im_u1 = axs[0, 0].imshow(rho1_unrelaxed.real, cmap='bwr', vmin=0, vmax=1, origin='lower', aspect='auto')
axs[0, 0].set_title("Unrelaxed State (rho1)")
axs[0, 0].set_xlabel("x index")
axs[0, 0].set_ylabel("y index")
# Panel [0, 1]: Unrelaxed m1
im_u2 = axs[0, 1].imshow(m1_unrelaxed.real, cmap='bwr', vmin=m1_unrelaxed.real.min(), vmax=m1_unrelaxed.real.max(), origin='lower', aspect='auto')
axs[0, 1].set_title("Unrelaxed State (m1)")
axs[0, 1].set_xlabel("x index")
axs[0, 1].set_ylabel("y index")
fig_states.colorbar(im_u2, ax=axs[0, 1], shrink=0.8, label=r"$m$")

# Panel [0, 2]: Unrelaxed 1D Cross-section
axs[0, 2].plot(rho1_unrelaxed.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
axs[0, 2].plot(rho1.real[:, mid_x], 's-', label='rho1 (End)', color='red', markersize=4)
axs[0, 2].axhline(0, color='black', linestyle='--', alpha=0.5)
axs[0, 2].axhline(1, color='gray', linestyle=':', alpha=0.5)
axs[0, 2].axhline(-1, color='gray', linestyle=':', alpha=0.5)
axs[0, 2].set_title(f"1D Cross-section (at x={mid_x})")
axs[0, 2].set_ylim(0, 1.5)
axs[0, 2].set_xlabel("y index")
axs[0, 2].set_ylabel(r"Density $\rho$")
axs[0, 2].legend()

# ------------------------------------------
# 第二排：已放鬆 (Relaxed)
# ------------------------------------------
# Panel [1, 0]: Relaxed rho1
im_r1 = axs[1, 0].imshow(rho1.real, cmap='bwr', vmin=0, vmax=1, origin='lower', aspect='auto')
axs[1, 0].set_title("Relaxed State (rho1)")
axs[1, 0].set_xlabel("x index")
axs[1, 0].set_ylabel("y index")
fig_states.colorbar(im_r1, ax=axs[1, 0], shrink=0.8, label=r"$\rho$")

# Panel [1, 1]: Relaxed m1
im_r2 = axs[1, 1].imshow(m1.real, cmap='bwr', vmin=m1.real.min(), vmax=m1.real.max(), origin='lower', aspect='auto')
axs[1, 1].set_title("Relaxed State (m1)")
axs[1, 1].set_xlabel("x index")
axs[1, 1].set_ylabel("y index")
fig_states.colorbar(im_r2, ax=axs[1, 1], shrink=0.8, label=r"$m$")

# Panel [1, 2]: Relaxed 1D Cross-section
axs[1, 2].plot(m1_unrelaxed.real[:, mid_x], 'o-', label='m1 (Start)', color='blue', markersize=4)
axs[1, 2].plot(m1.real[:, mid_x], 's-', label='m1 (End)', color='red', markersize=4)
axs[1, 2].set_title(f"1D Cross-section (at x={mid_x})")
axs[1, 2].set_ylim(-1, 1)
axs[1, 2].set_xlabel("y index")
axs[1, 2].set_ylabel(r"Density $m$")
axs[1, 2].legend()
fig_states.suptitle("Pe="+str(Pe)+', rho_0='+str(rho_0), fontsize = 20)
print(f"Relaxation completed in {time.time() - start_time:.2f} seconds.")
relax_plot_name = f'relaxed_fig/relaxed_states_Ly{Ly}_Lx{Lx}_Pe{Pe}.png'
plt.savefig(relax_plot_name, dpi=150, facecolor='white')
print(f"[*] Saved relaxed states plot to: {relax_plot_name}")
# ==========================================
