import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
import scipy.ndimage as ndimage

start_time = time.time()
PI = math.pi
Lx = 1
# h, Ly 將從 JSON 設定中讀取
Ncopy = 400
Tmax = 100.
s = np.linspace(0, Tmax, Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
Pe = 6.0   
upward = True 
rho_0 = 0.55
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
            fig_per_step = plt.figure(figsize=(2,4),layout='constrained')
            ax_r1 = fig_per_step.add_subplot(211)
            m_unrelax = fig_per_step.add_subplot(212)

            fig_per_step.suptitle(f"t={step*dt_relax}")
            ax_r1.set_title("rho")
            m_unrelax.set_title("m")

            # 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
            mid_x = Lx // 2
            ax_r1.plot(rho_2d.real[:, mid_x], '-', label='rho', color='black')
            ax_r1.set_ylim(0,1)
            m_unrelax.plot(m_2d.real[:, mid_x], '-', label='m ', color='blue')
            m_unrelax.set_ylim(-0.1,0.1)
            relax_plot_name = f'relaxed_states_Ly{Ly}_Lx{Lx}_2bump_seed{my_seed}_step{step}.png'
            plt.savefig(relax_plot_name, dpi=150, facecolor='white')
            if rho_change < tol and m_change < tol:
                print(f"✅ 成功！第 {step} 步抵達 KH2018 物理穩態！")
                break
    if step == max_steps:
        print("⚠️ 警告：達到最大步數但尚未完全收斂，請考慮增加 max_steps 或檢查初始物理設定。")
    return rho_2d + 0j, m_2d + 0j


# ==========================================
# 2. 開始批次執行主迴圈
# ==========================================
Ly = 400
h = 0.05
init_type = 'KHcheckpoints/rho_0.5500_400_profile_numerical.npz'
current_filename = 'test_20260810'
# if os.path.exists(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0:.2f}/{current_filename}.npz') == True:
for seed_index in range(10):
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

    rho_ref = rho_0 * np.ones((Ly, Lx), dtype=complex)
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
    else:
        data = np.load(init_type)
        rho1 = data['rho_profile']
        time_array = data['time_array']
        ## change the shape of rho2 from (N,) to (N,1)
        # 檢查大小是否相同
        if rho1.shape != rho_ref.flatten().shape:
            # 建立一個新的 x 軸 (時間陣列)，長度與 rho1 相同，範圍與原始 time_array 相同
            new_time_array = np.linspace(time_array[0], time_array[-1], len(rho_ref.flatten()))
            # 進行插值：以新的時間陣列來重新採樣 rho2
            rho1 = np.interp(new_time_array, time_array, rho1)
        rho1 = rho1.reshape(-1,1)


    # --- C. 初始化 m1 ---
    rho1_k = sp_fft.fft2(rho1.real)
    grad_rho1 = sp_fft.ifft2(1j * KY * rho1_k).real
    m1 = np.zeros((Ly, Lx), dtype=complex)
    m1_real = (1.0 / Pe) * grad_rho1 / (1.0 - rho1.real)
    noise_amplitude = 1e-1  # 雜訊強度，建議從很小的值 (如 1e-3 或 1e-4) 開始測試

    # 1. 產生標準常態分佈的純白雜訊
    my_seed = 42+seed_index  
    np.random.seed(my_seed)
    raw_noise = np.random.normal(loc=0.0, scale=1.0, size=(Ly, Lx))

    # 2. 使用高斯濾波器抹除高頻成分 (sigma 值越大，雜訊越平滑，波長越長)
    # 這裡的 sigma = 2.0 代表在網格點上的平滑半徑，可根據你的 interface_thickness 調整
    smoothed_noise = ndimage.gaussian_filter(raw_noise, sigma=2.0)

    # 3. 將雜訊疊加到 m1_real 上 (確保平均值為 0，不影響總體通量)
    smoothed_noise = smoothed_noise - np.mean(smoothed_noise)
    m1_real = m1_real + noise_amplitude * smoothed_noise
    m1 = m1_real + 0j
    # np.random.seed(my_seed)

    # # 1. 生成原始白雜訊
    # raw_noise = np.random.normal(0, 1, (Ly, Lx))

    # # 2. 轉換到 K-space
    # noise_k = sp_fft.fft2(raw_noise)

    # # 3. 殺死所有破壞 L/2 對稱性的奇數頻率 (Y軸方向)
    # noise_k[1::2, :] = 0.0 + 0.0j

    # # 4. 轉回實數空間
    # sym_noise = sp_fft.ifft2(noise_k).real

    # # 5. 標準化與疊加
    # sym_noise = sym_noise - np.mean(sym_noise)
    # if np.std(sym_noise) > 0:
    #     sym_noise = sym_noise / np.std(sym_noise)

    # m1_real = m1_real + noise_amplitude * sym_noise
    # m1 = m1_real + 0j
    
    print('rho1 mean:', np.mean(rho1), 'm1 mean:', np.mean(m1))
    
    # 紀錄未放鬆前的狀態供後續對比
    rho1_unrelaxed = rho1.copy()
    m1_unrelaxed = m1.copy()

    # --- D. 執行放鬆 (Relaxation) ---
    print("--- 放鬆起點 (rho1, m1) ---")
    rho1, m1 = relax_kh_physical_states(rho1, m1, max_steps=800000)

    # --- E. 存檔 npz ---
    out_dir = f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    npz_path = f"{out_dir}/{current_filename}.npz"
    np.savez(npz_path, rho1=rho1, rho1_unrelaxed=rho1_unrelaxed, m1=m1, m1_unrelaxed=m1_unrelaxed)
    fig = plt.figure(figsize=(4,4),layout='constrained')
    ax_r1 = fig.add_subplot(221)
    ax_r2 = fig.add_subplot(222)
    m_unrelax = fig.add_subplot(223)
    m_relax = fig.add_subplot(224)


    ax_r1.set_title("Unrelaxed rho")
    m_unrelax.set_title("Unrelaxed m")
    ax_r2.set_title("Relaxed rho")
    m_relax.set_title("Relaxed m")

    # 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
    mid_x = Lx // 2
    ax_r1.plot(rho1_unrelaxed.real[:, mid_x], '-', label='rho1 (Start)', color='black')
    ax_r1.set_ylim(0,1)
    ax_r2.plot(rho1.real[:, mid_x], '-', label='rho2 (End)', color='black')
    ax_r2.set_ylim(0,1)
    m_unrelax.plot(m1_unrelaxed.real[:, mid_x], '-', label='m (Start)', color='blue')
    m_unrelax.set_ylim(-0.1,0.1)
    m_relax.plot(m1.real[:, mid_x], '-', label='m (End)', color='blue')
    m_relax.set_ylim(-0.1,0.1)

    # 儲存圖片
    relax_plot_name = f'relaxed_states_Ly{Ly}_Lx{Lx}_seed{my_seed}_2_bump.png'
    plt.savefig(relax_plot_name, dpi=150, facecolor='white')
    plt.close(fig)
    print(f"[*] Saved relaxed states plot to: {relax_plot_name}")

    print(f"[*] 儲存資料至: {npz_path}")