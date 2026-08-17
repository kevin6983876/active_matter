import math
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
import time
start_time = time.time()
PI = math.pi
Lx = 100
Ly = 100
h  = 0.2
Ncopy = 400
Tmax = 400.
s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
upward = True # True if droplet to stripe, False if stripe to droplet
D     = 1
# boundary conditions: droplet to strip
W = 32       # 設定 Stripe 的寬度 (至少 3 格以上以維持物理厚度)
target_area = W * Ly     # 高密度 (solRho[2]) 應該佔據的精確格點總數
print("Width", W*h)
print("target_area", target_area*h**2)
solRho = np.array([-1.0, 0.0, 1.0]) # rho-, rhos, rho+ 
dtau = 0.1 
r = dtau/dnu
print('conditions: Ly,Lx,Ncopy =', Ly,Lx,Ncopy, 'h =', h, 'D =', D, 'dtau =', dtau, 'Tmax =', Tmax)
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
gamma = 1.0   # 與 modified 相同，壓制高頻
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
rho   = np.zeros((Ncopy,Ly,Lx), dtype=complex)
theta = np.zeros((Ncopy,Ly,Lx), dtype=complex)
rho_stripe = solRho[0] * np.ones((Ly, Lx), dtype=float)
start_col = (Lx - W) // 2
rho_stripe[:, start_col : start_col + W] = solRho[2]
rho_slab = solRho[0] * np.ones((Ly, Lx), dtype=float)
rho_slab[:, 0:2] = solRho[2]
rho_slab[:, Lx-2:Lx] = solRho[2]
rho_droplet = solRho[0] * np.ones((Ly, Lx), dtype=float)
cy, cx = (Ly - 1) / 2.0, (Lx - 1) / 2.0 # 幾何中心
Y, X = np.meshgrid(np.arange(Ly), np.arange(Lx), indexing='ij')
dist_sq = (Y - cy)**2 + (X - cx)**2
flat_indices = np.argsort(dist_sq.flatten())
rho_droplet_flat = rho_droplet.flatten()
rho_droplet_flat[flat_indices[:target_area]] = solRho[2]
rho_droplet = rho_droplet_flat.reshape((Ly, Lx))

if(upward==True):
	# rho1 = rho_droplet
	rho1 = rho_stripe
	rho1k = sp_fft.fft2(rho1.real)

print("rho1 mean", np.mean(rho1))
print("Relaxing Initial and Final states to exact Model B equilibria...")
dt_relax = 0.001  # 對於你設定的 h=0.3, D=0.002，這個步長非常安全
relax_steps = 20000

def relax_model_b_physical_states(rho_state, D=1.0, tol=1e-8, max_steps=500000, dt_relax=0.001):
    """
    仿造 KH Model 寫法的 Model B 物理穩態尋找函數
    監控指標：dRho/dt 以及 mu 的空間方差 (Chemical potential variance)
    """
    rho_2d = rho_state.copy().real
    target_mass = np.mean(rho_2d)
    
    # 預計算 IMEX 分母，用於數值穩定
    # k4_2d 需要在外部定義好，或者這裡即時計算
    implicit_denom = 1.0 + dt_relax * D * k4_2d
    
    print(f"開始尋找 Model B 物理穩態 (mu = constant, d(rho)/dt = 0)...")
    
    for step in range(1, max_steps + 1):
        rho_old = rho_2d.copy()
        
        # 1. 計算顯式部分 (Bulk term)
        mu_explicit = -rho_2d + rho_2d**3
        mu_k_explicit = sp_fft.fft2(mu_explicit)
        lap_mu_k_explicit = -k2_2d * mu_k_explicit
        
        # 2. 半隱式時間推進 (IMEX)
        rho_k = sp_fft.fft2(rho_2d)
        rho_k_new = (rho_k + dt_relax * lap_mu_k_explicit) / implicit_denom
        
        # 3. 轉回實空間並修正質量與邊界超調
        rho_2d = sp_fft.ifft2(rho_k_new).real
        rho_2d = rho_2d - np.mean(rho_2d) + target_mass  # 強制質量守恆
        rho_2d = np.clip(rho_2d, -1.2, 1.2)             # 限制數值範圍
        
        # 4. 定期檢查與繪圖 (仿造 KH 邏輯)
        if step % 10000 == 0:
            # 計算收斂指標
            drho_dt = np.max(np.abs(rho_2d - rho_old)) / dt_relax
            
            # 計算當前真實化學勢 mu = -D*Lap(rho) - rho + rho^3
            lap_rho = sp_fft.ifft2(-k2_2d * sp_fft.fft2(rho_2d)).real
            mu_full = -D * lap_rho - rho_2d + rho_2d**3
            mu_variance = np.var(mu_full)  # mu 是常數時，方差為 0
            
            print(f"   [Step {step:5d}] dRho/dt = {drho_dt:.2e} | mu Var = {mu_variance:.2e}")
            
            # --- 繪圖監控 ---
            fig_states, axs = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
            mid_x = Lx // 2
            
            # Panel 1: 2D 密度圖
            im0 = axs[0].imshow(rho_2d, cmap='coolwarm', vmin=-1.1, vmax=1.1, origin='lower', aspect='auto')
            axs[0].set_title(f"Density rho (Step {step})")
            fig_states.colorbar(im0, ax=axs[0], shrink=0.8)
            
            # Panel 2: 2D 化學勢圖 (對應 KH 的 m)
            # 在穩態下，這張圖應該會變成均勻的單色
            im1 = axs[1].imshow(mu_full, cmap='viridis', origin='lower', aspect='auto')
            axs[1].set_title(f"Chemical Potential mu")
            fig_states.colorbar(im1, ax=axs[1], shrink=0.8)
            
            # Panel 3: 1D 截面
            axs[2].plot(rho_2d[:, mid_x], 'b-', label='rho_profile')
            axs[2].axhline(1, color='gray', linestyle=':', alpha=0.5)
            axs[2].axhline(-1, color='gray', linestyle=':', alpha=0.5)
            axs[2].set_title(f"1D Cross-section at x={mid_x}")
            axs[2].set_ylim(-1.3, 1.3)
            axs[2].legend()
            
            fig_states.suptitle(f"Model B Relaxation: D={D}, Mean={target_mass:.3f}", fontsize=16)
            
            save_path = f'modelB_relax_step_{step:06d}.png'
            plt.savefig(save_path, dpi=100)
            plt.close()
            
            # 5. 終止條件
            if drho_dt < tol and mu_variance < tol:
                print(f"✅ 成功！系統在第 {step} 步抵達 Model B 物理穩態！")
                break
                
    if step == max_steps:
        print("⚠️ 警告：達到最大步數但尚未完全收斂。")
        
    return rho_2d + 0j
resume_file_name='checkpoints/modelB/relaxed_states_Ly100_Lx100_N400.npz'
import os
if os.path.exists(resume_file_name):
	print(f"[*] 發現先前的放鬆檔案 {resume_file_name}，正在載入...")
	data = np.load(resume_file_name)
	rho1 = data['rho1']
	print(f"[*] 成功載入放鬆狀態，繼續使用這些狀態進行後續分析。")
rho1_unrelaxed = rho1.copy()
print("--- 放鬆起點 rho1 ---")
rho1 = relax_model_b_physical_states(rho1,max_steps=1000000)
np.savez('checkpoints/modelB/relaxed_states_Ly'+str(int(Ly))+'_Lx'+str(int(Lx))+'_N'+str(int(Ncopy))+'.npz', rho1=rho1, rho1_unrelaxed=rho1_unrelaxed)
print(time.time()-start_time)

fig_relax, (ax_r1, ax_r3) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
# 1. 畫 rho1 的 2D 熱圖
im_r1 = ax_r1.imshow(rho1.real, cmap='bwr', vmin=-1.5, vmax=1.5, origin='lower', aspect='auto')
ax_r1.set_title("Relaxed Initial State (rho1)")
ax_r1.set_xlabel("x index")
ax_r1.set_ylabel("y index")
fig_relax.colorbar(im_r1, ax=ax_r1, shrink=0.8, label=r"$\rho$")

# 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
mid_x = Lx // 2
ax_r3.plot(rho1.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
ax_r3.axhline(0, color='black', linestyle='--', alpha=0.5)
ax_r3.axhline(1, color='gray', linestyle=':', alpha=0.5)
ax_r3.axhline(-1, color='gray', linestyle=':', alpha=0.5)
ax_r3.set_title(f"1D Cross-section along Y (at x={mid_x})")
ax_r3.set_xlabel("y index")
ax_r3.set_ylabel(r"Density $\rho$")
ax_r3.legend()

# 儲存圖片
relax_plot_name = f'relaxed_states_Ly{Ly}_Lx{Lx}.png'
plt.savefig(relax_plot_name, dpi=150, facecolor='white')
plt.close(fig_relax)
print(f"[*] Saved relaxed states plot to: {relax_plot_name}")