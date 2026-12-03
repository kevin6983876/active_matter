import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
import scipy.ndimage as ndimage

# plt.rcParams.update({
# 		"text.usetex": True,          # 強制使用 LaTeX 渲染所有文字
# 		"font.family": "serif",       # 使用襯線字體
# 		"font.serif": ["Computer Modern Roman"], # 指定為標準的 LaTeX 字體
# 		# "axes.labelsize": 16,         # 可以順便統一設定標籤的預設字體大小
# 		# "font.size": 14,              # 統一設定刻度與圖例的預設字體大小
# 	})

start_time = time.time()
PI = math.pi
Lx = 1
# h, Ly 將從 JSON 設定中讀取
Pe = 6.0   
upward = True 
rho_0 = 0.55

# 將放鬆函數定義在外面
dt_relax = 0.0001
def relax_kh_physical_states(rho_state, m_state, tol=1e-12, max_steps=10000000):
    rho_2d = rho_state.copy().real
    m_2d   = m_state.copy().real
    target_mass = np.mean(rho_2d)
    print("開始尋找 KH2018 物理穩態 (dot(rho)=dot(m)=0)...")
    
    rho_history = []
    m_history = []
    time_history = []
    
    # 2. 設定儲存頻率 (例如每 100 步存一次)
    save_interval = 10000
    rho_history.append(rho_2d.copy())
    m_history.append(m_2d.copy())
    time_history.append(0)

    for step in range(1, max_steps + 1):
        # rho_2d = np.clip(rho_2d, -0.1, 1.1)
        # m_2d = np.clip(m_2d, -2.0, 2.0)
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

        # # ===== 強制平移對稱投影 =====
        # # 將陣列沿著 Y 軸 (axis=0) 滾動一半的長度，並與原本的自己平均
        # # 這樣能保證 f(y) 絕對等於 f(y + L/2)，徹底扼殺不對稱數值誤差的生長
        # rho_2d = 0.5 * (rho_2d + np.roll(rho_2d, Ly // 2, axis=0))
        # m_2d   = 0.5 * (m_2d   + np.roll(m_2d, Ly // 2, axis=0))

        # 2. 強制鏡像對稱 (Mirror Symmetry)
        # 把陣列上下翻轉 (np.flip) 然後與自己平均
        # 這樣保證了 f(y) 絕對等於 f(L-y)，扼殺了所有大吃小的不對稱誤差
        rho_2d = 0.5 * (rho_2d + np.flip(rho_2d, axis=0))
        
        # 3. 依照設定的頻率，將當下狀態的「副本」存入歷史列表
        if step % save_interval == 0:
            rho_history.append(rho_2d.copy())
            m_history.append(m_2d.copy())
            time_history.append(step * dt_relax)

        if step % 10000 == 0:
            rho_change = np.max(np.abs(rho_2d - rho_old))
            m_change   = np.max(np.abs(m_2d - m_old))
            print(f"   [Step {step:5d}] |rho change|_inf = {rho_change:.2e} |m change|_inf = {m_change:.2e}")
            fig_per_step = plt.figure(figsize=(2,4),layout='constrained')
            ax_r1 = fig_per_step.add_subplot(211)
            m_unrelax = fig_per_step.add_subplot(212)

            # fig_per_step.suptitle(f"t={step*dt_relax}")
            ax_r1.set_title(r"$\rho$")
            m_unrelax.set_title(r"$m$")

            # 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
            mid_x = Lx // 2
            ax_r1.plot(np.linspace(0,Ly,Ly)*h,rho_2d.real[:, mid_x], '-', color='black')
            ax_r1.set_ylim(0,1)
            m_unrelax.plot(np.linspace(0,Ly,Ly)*h,m_2d.real[:, mid_x], '-', color='blue')
            m_unrelax.set_ylim(-0.1,0.1)
            relax_plot_name = f'relaxed_states_Ly{Ly}_Lx{Lx}_2bump_seed{my_seed}_step{step}.png'
            plt.savefig(relax_plot_name, dpi=150, facecolor='white')
            plt.close(fig_per_step)
            if rho_change < tol and m_change < tol:
                print(f"✅ 成功！第 {step} 步抵達 KH2018 物理穩態！")
                # 確保最終狀態也有被存下來
                rho_history.append(rho_2d.copy())
                m_history.append(m_2d.copy())
                time_history.append(step * dt_relax)
                break
    rho_history = np.array(rho_history)
    m_history = np.array(m_history)
    time_history = np.array(time_history)
    if step == max_steps:
        print("⚠️ 警告：達到最大步數但尚未完全收斂，請考慮增加 max_steps 或檢查初始物理設定。")
    return rho_history, m_history, time_history


# ==========================================
# 2. 開始批次執行主迴圈
# ==========================================
Ly = 600
h = 0.1
init_type = 'KHcheckpoints/Pe_6_rho_0.4500_1200_profile_2_bump_basin_numerical.npz'
# if os.path.exists(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0:.2f}/{current_filename}.npz') == True:
for seed_index in range(1):
    print(f"\n{'='*50}")
    print(f"🚀 開始執行: Ly={Ly}, h={h}, type={init_type}")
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
        rho1_flat = rho1.reshape(-1,1).flatten()
        N = len(rho1_flat)
        
        # 1. 設定你要往中間移動的網格數
        shift_pixels = 130  # 請根據你的格點解析度調整這個數值
        
        # 2. 抓取氣態背景濃度
        rho_bg = np.min(rho1_flat)
        
        # 3. 建立一個預設為背景濃度的乾淨陣列
        rho1_new = np.full(N, rho_bg)
        
        # 4. 執行完美的剛體切半平移
        mid = N // 2 
        
        # 左半邊往右移 (推向中心)
        rho1_new[shift_pixels : mid] = rho1_flat[0 : mid - shift_pixels]
        
        # 右半邊往左移 (推向中心)
        rho1_new[mid : N - shift_pixels] = rho1_flat[mid + shift_pixels : N]
        
        # 5. 覆寫回原變數，並恢復成 (N, 1) 的形狀
        rho1 = rho1_new
        print(np.mean(rho1))

        time_array = data['time_array']
        ## change the shape of rho2 from (N,) to (N,1)
        # 檢查大小是否相同
        if rho1.shape != rho_ref.flatten().shape:
            # 建立一個新的 x 軸 (時間陣列)，長度與 rho1 相同，範圍與原始 time_array 相同
            new_time_array = np.linspace(time_array[0], time_array[-1], len(rho_ref.flatten()))
            # 進行插值：以新的時間陣列來重新採樣 rho2
            rho1 = np.interp(new_time_array, time_array, rho1)
        rho1 = rho1.reshape(-1,1)
        print(rho1.shape)
        data = np.load('KHcheckpoints/instanton_Pe6_0.55_evaporation/Ly400_N1580_Tmax1820_h0.05.npz')
        # data = np.load(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}/Ly{Ly}_h{h}_seed54_2bump.npz')
        # rho = data['rho']
        # rho_slice = rho[:, :, 0].real.T
        # print(rho_slice[:,-1].reshape(-1,1).shape)
        # rho1 = rho_slice[:,-1].reshape(-1,1)


    # --- C. 初始化 m1 ---
    # rho_mean_y = np.mean(rho1, axis=1, keepdims=True)
    # rho1 = rho1 - rho_mean_y + rho_0
    rho1_k = sp_fft.fft2(rho1.real)
    grad_rho1 = sp_fft.ifft2(1j * KY * rho1_k).real
    m1 = np.zeros((Ly, Lx), dtype=complex)
    m1_real = (1.0 / Pe) * grad_rho1 / (1.0 - rho1.real)
    noise_amplitude = 0e-1  # 雜訊強度，建議從很小的值 (如 1e-3 或 1e-4) 開始測試
    my_seed = 57+seed_index  
    
    ####################### 1. 產生標準常態分佈的純白雜訊 ####################################
    # np.random.seed(my_seed)
    # raw_noise = np.random.normal(loc=0.0, scale=1.0, size=(Ly, Lx))

    # # 2. 使用高斯濾波器抹除高頻成分 (sigma 值越大，雜訊越平滑，波長越長)
    # # 這裡的 sigma = 2.0 代表在網格點上的平滑半徑，可根據你的 interface_thickness 調整
    # smoothed_noise = ndimage.gaussian_filter(raw_noise, sigma=2.0)

    # # 3. 將雜訊疊加到 m1_real 上 (確保平均值為 0，不影響總體通量)
    # smoothed_noise = smoothed_noise - np.mean(smoothed_noise)
    # m1_real = m1_real + noise_amplitude * smoothed_noise
    # m1 = m1_real + 0j

    ######################## 產生對稱雜訊 ##################################
    np.random.seed(my_seed)
    # 1. 產生「只有一半高度」的隨機白雜訊 (確保 Ly 是偶數)
    half_noise = np.random.normal(0, 1, (Ly // 2, Lx))

    # 2. 直接將這半截雜訊垂直拼接 (複製貼上)，確保上下絕對一致
    # np.tile 會沿著 Y 軸重複 2 次，X 軸重複 1 次
    sym_noise = np.tile(half_noise, (2, 1)) 

    # 3. 標準化 (確保平均為 0，標準差為 1，維持 noise_amplitude 的精確控制)
    sym_noise = sym_noise - np.mean(sym_noise)
    if np.std(sym_noise) > 0:
        sym_noise = sym_noise / np.std(sym_noise)

    # 4. 疊加回 m1
    m1_real = m1_real + noise_amplitude * sym_noise
    m1 = m1_real + 0j
    ############################################################

    print('rho1 mean:', np.mean(rho1), 'm1 mean:', np.mean(m1))

    # --- D. 執行放鬆 (Relaxation) ---
    print("--- 放鬆起點 (rho1, m1) ---")
    rho_history, m_history, time_history = relax_kh_physical_states(rho1, m1, max_steps=16000000)

    # --- E. 存檔 npz ---
    np.savez_compressed(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}/Ly{Ly}_h{h}_seed{my_seed}_2bump.npz', rho=rho_history, m=m_history, t=time_history, Lx=Lx, Ly=Ly, h=h,Pe=Pe, dt = dt_relax)
    # data = np.load(f'KHcheckpoints/relaxation_Pe{int(Pe)}_{rho_0}/Ly{Ly}_h{h}_seed{my_seed}_2bump.npz')
    # rho_history = data['rho']
    # m_history = data['m']
    # time_history = data['t']
    # Lx = int(data['Lx'])
    # Ly = int(data['Ly'])
    # h = data['h']
    # Pe = data['Pe']
    # dt_relax = data['dt']
    import matplotlib.pyplot as plt
    import numpy as np

    # 確保陣列維度正確 (N_time, Ly, Lx)
    mid_x = Lx // 2  # 取 x 方向的正中央截面

    fig = plt.figure(figsize=(4, 4))
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212)
    y_centers = np.arange(Ly)*h 
    rho_1d = rho_history.reshape(len(time_history), -1)
    m_1d = m_history.reshape(len(time_history), -1)
    delta_rho = np.diff(rho_1d, axis=0)
    delta_m = np.diff(m_1d, axis=0)
    step_lengths = np.sqrt(np.sum(delta_rho**2, axis=1)+np.sum(delta_m**2, axis=1)) # 每一步的距離
    s_unnorm = np.concatenate(([0], np.cumsum(step_lengths)))
    s_norm = s_unnorm / s_unnorm[-1] # 將橫軸縮放到 [0, 1]
    
    im = ax1.pcolormesh(s_norm, y_centers, rho_history[:, :, mid_x].T,
                        cmap='gist_heat', 
                        shading='auto',
                        vmin=0.4, vmax=1)
    cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
    cbar.set_label(r'$\rho(x_{mid}, y, t)$', fontsize=15)
    ax1.set_ylabel(f'x', fontsize=15)
    ax1.set_yticks([0, Ly*h])

    im2 = ax2.pcolormesh(s_norm, y_centers, m_history[:, :, mid_x].T,
                        cmap='seismic',  
                        shading='auto',
                        vmin=-0.3, vmax=0.3)
    cbar = fig.colorbar(im2, ax=ax2, shrink=0.8)
    cbar.set_label(r'$m(x_{mid}, y, t)$', fontsize=15)
    ax2.set_ylabel(f'x', fontsize=15)
    ax2.set_xlabel('s', fontsize=15)
    ax2.set_yticks([0, Ly*h])

    # 儲存圖片
    relax_plot_name = f'relaxed_states_Ly{Ly}_Lx{Lx}_seed{my_seed}_2_bump.png'
    plt.savefig(relax_plot_name, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[*] Saved relaxed states plot to: {relax_plot_name}")

    # print(f"[*] 儲存資料至: {npz_path}")