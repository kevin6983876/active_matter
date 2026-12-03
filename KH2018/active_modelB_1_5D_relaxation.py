import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft

start_time = time.time()
PI = math.pi
Lx = 1
# h, Ly 將從 JSON 設定中讀取
h= 0.1
Ncopy = 400
Tmax = 100.
s = np.linspace(0, Tmax, Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
Pe = 6.0   
upward = True 
rho_0 = 0.45
dtau = 0.1 

# theoretical spinodal points
high = 3/4 + 1/4 * np.sqrt(1 - 16/Pe**2)
low = 3/4 - 1/4 * np.sqrt(1 - 16/Pe**2)
print('theoretical spinodal points: high =', high, 'low =', low)
r = dtau/dnu
gamma = 2.0   

# 將放鬆函數定義在外面
dt_relax = 0.0001
def relax_kh_physical_states(rho_state, m_state, tol=1e-8, max_steps=10000000):
    rho_2d = rho_state.copy().real
    m_2d   = m_state.copy().real
    target_mass = np.mean(rho_2d)
    print("開始尋找 KH2018 物理穩態 (dot(rho)=dot(m)=0)...")
    
    for step in range(1, max_steps + 1):
        rho_2d = np.clip(rho_2d, -0.1, 1.1)
        m_2d = np.clip(m_2d, -2.0, 2.0)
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
            rho_change = np.max(np.abs(rho_2d - rho_old))
            m_change   = np.max(np.abs(m_2d - m_old))
            print(f"   [Step {step:5d}] |rho change|_inf = {rho_change:.2e} |m change|_inf = {m_change:.2e}")
                       
            if rho_change < tol and m_change < tol:
                print(f"✅ 成功！第 {step} 步抵達 KH2018 物理穩態！")
                break
    if step == max_steps:
        print("⚠️ 警告：達到最大步數但尚未完全收斂，請考慮增加 max_steps 或檢查初始物理設定。")
    return rho_2d + 0j, m_2d + 0j


# ==========================================
# 1. 將您的 JSON 資料定義在清單中
# ==========================================
import json
with open(f'KHcheckpoints/KH_input/relaxation_filenamesPe{int(Pe)}rho{rho_0:.2f}.json', 'r') as f:
    json_data = json.load(f)

# 篩選出 h=0.1，且 type 為 smooth 或是 sharp 的資料
run_configs = [c for c in json_data if c["h"] == h and c["type"] in ["smooth", "sharp"]]
# run_configs = [c for c in json_data if c["filename"]=="relaxed_states_Pe5.0_34" or c["filename"]=="relaxed_states_Pe5.0_35"]

print(f"[*] 共篩選出 {len(run_configs)} 個 h={h} 的設定等待執行。")

# ==========================================
# 2. 開始批次執行主迴圈
# ==========================================
for config in run_configs:
    Ly = int(config["N_x"])
    h = config["h"]
    init_type = config["type"]
    current_filename = config["filename"]
    if os.path.exists(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0:.2f}/{current_filename}.npz') == False:
        print(f"\n{'='*50}")
        print(f"🚀 開始執行: {current_filename} | Ly={Ly}, h={h}, type={init_type}")
        print(f"{'='*50}")
        
        # --- A. 根據當前 Ly 重新建立網格與 k-space 變數 (確保維度正確) ---
        kx = 2 * PI * sp_fft.fftfreq(Lx, d=h)
        ky = 2 * PI * sp_fft.fftfreq(Ly, d=h)
        if np.isscalar(kx) or kx.size == 1:
            kx = np.atleast_1d(kx)
        if np.isscalar(ky) or ky.size == 1:
            ky = np.atleast_1d(ky)
            
        KY, KX = np.meshgrid(ky, kx, indexing='ij')   
        k2_2d = KX**2 + KY**2
        
        y_coords = np.arange(Ly)
        x_coords = np.arange(Lx)
        Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')

        # --- B. 根據 type 決定初始 rho1 ---
        if init_type == "smooth":
            rho1 = rho_0 * np.ones((Ly, Lx), dtype=complex)
        
        elif init_type == "sharp":
            W = Ly / 2.0
            interface_thickness = 2.0  # 介面的平滑度
            # print(interface_thickness, '介面厚度，請確認是否足夠平滑以避免 FFT 導數爆炸')
            profile = 0.5 * (np.tanh((Y - (Ly/2.0 - W/2.0)) / interface_thickness) - 
                            np.tanh((Y - (Ly/2.0 + W/2.0)) / interface_thickness))
            
            rho1 = profile + 0j
            if rho_0 > 0.5:
                rho1 = (rho1 * (1 - rho_0) * 2 + 2 * rho_0 - 1) / np.mean(rho1 * (1 - rho_0) * 2 + 2 * rho_0 - 1) * rho_0
            else:
                rho1 = rho1 / np.mean(rho1) * rho_0

        # --- C. 初始化 m1 ---
        rho1_k = sp_fft.fft2(rho1.real)
        grad_rho1 = sp_fft.ifft2(1j * KY * rho1_k).real
        m1 = np.zeros((Ly, Lx), dtype=complex)
        m1_real = (1.0 / Pe) * grad_rho1 / (1.0 - rho1.real)
        m1 = m1_real + 0j
        
        print('rho1 mean:', np.mean(rho1), 'm1 mean:', np.mean(m1))
        
        # 紀錄未放鬆前的狀態供後續對比
        rho1_unrelaxed = rho1.copy()
        m1_unrelaxed = m1.copy()

        # --- D. 執行放鬆 (Relaxation) ---
        print("--- 放鬆起點 (rho1, m1) ---")
        rho1, m1 = relax_kh_physical_states(rho1, m1, max_steps=10000000)

        # --- E. 存檔 npz ---
        out_dir = f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}'
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
            
        npz_path = f"{out_dir}/{current_filename}.npz"
        np.savez(npz_path, rho1=rho1, rho1_unrelaxed=rho1_unrelaxed, m1=m1, m1_unrelaxed=m1_unrelaxed)
        fig_relax, (ax_r1, ax_r2, ax_r3) = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')

        # 1. 畫 rho1 的 2D 熱圖
        im_r1 = ax_r1.imshow(rho1_unrelaxed.real, cmap='bwr', vmin=-0, vmax=1.0, origin='lower', aspect='auto')
        ax_r1.set_title("Relaxed Initial State (rho1)")
        ax_r1.set_xlabel("x index")
        ax_r1.set_ylabel("y index")
        fig_relax.colorbar(im_r1, ax=ax_r1, shrink=0.8, label=r"$\rho$")

        # 2. 畫 rho2 的 2D 熱圖
        im_r2 = ax_r2.imshow(rho1.real, cmap='bwr', vmin=-0, vmax=1.0, origin='lower', aspect='auto')
        ax_r2.set_title("Relaxed Final State (rho2)")
        ax_r2.set_xlabel("x index")
        ax_r2.set_ylabel("y index")
        fig_relax.colorbar(im_r2, ax=ax_r2, shrink=0.8, label=r"$\rho$")

        # 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
        mid_x = Lx // 2
        ax_r3.plot(rho1_unrelaxed.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
        ax_r3.plot(rho1.real[:, mid_x], 's-', label='rho2 (End)', color='red', markersize=4)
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

        print(f"[*] 儲存資料至: {npz_path}")

print(f"\n{'='*50}")
print(f"🎉 全部批次任務執行完畢！總耗時: {time.time() - start_time:.2f} 秒。")
print(f"{'='*50}")