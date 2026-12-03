from numpy import loadtxt
from matplotlib import cm
import math
import cmath
import time
import os
import json
import sys

import numpy as np

import matplotlib.pyplot as plt
from matplotlib import rc

from itertools import count
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy import fft as sp_fft
from scipy.linalg import solve_triangular, solve_banded
#rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
## for Palatino and other serif fonts use:
#rc('font',**{'family':'serif','serif':['Palatino']})
#rc('text', usetex=True)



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
def calculate_free_energy_path(rho, h, D):
    """
    計算整條路徑上每一個時間點 (Ncopy) 的 Model B 總自由能
    rho: (Ncopy, Ly*Lx) 或 (Ncopy, Ly, Lx) 陣列
    """
    # 確保維度是 (Ncopy, Ly, Lx) 以配合 apply_lap_2d
    rho_3d = rho.reshape(Ncopy, Ly, Lx)
    
    # 呼叫你定義好的空間微分函數
    lap_rho = apply_lap_2d(rho_3d)
    
    # 1. 體積自由能: -(1/2) * rho^2 + (1/4) * rho^4
    f_bulk = -0.5 * rho_3d**2 + 0.25 * rho_3d**4
    
    # 2. 梯度自由能: (D/2) * |grad rho|^2
    # 透過分部積分轉換為: -(D/2) * rho * laplacian(rho)
    f_grad = -0.5 * D * rho_3d * lap_rho
    
    # 3. 對空間進行積分 (沿著 Ly 和 Lx 軸加總，再乘上網格面積 h)
    # axis=(1, 2) 會保留第 0 軸 (Ncopy)，回傳長度為 Ncopy 的一維陣列
    F_path = np.sum(f_bulk + f_grad, axis=(1, 2)) * h
    
    return F_path


############# 2D SPARSE SOLVER SETUP ##########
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

# Apply 2D Laplacian to each path slice: (Ncopy, Ly*Lx)
# def apply_lap_2d(field):
# 	# field (Ncopy, Ly, Lx) -> lap (Ncopy, Ly, Lx)
# 	N_current = field.shape[0]
# 	flat = field.reshape(N_current, -1)
# 	lap_flat = (Lap_Matrix.dot(flat.T)).T
# 	return lap_flat.reshape(N_current, Ly, Lx)

def apply_grad_y(field):
    """
    ∂_y field (1D along y), via FFT.
    field shape: (N_current, Ly, Lx)
    returns: same shape (real part)
    """
    if len(field.shape)==3:
        field_k = sp_fft.fft2(field, axes=(1, 2))
        grad_k = 1j * np.sin(KY * h)/h * field_k         # ∂_y ↔ i*k_y
        return sp_fft.ifft2(grad_k, axes=(1, 2)).real
    else:
        field_k = sp_fft.fft2(field)
        grad_k = 1j * np.sin(KY * h)/h * field_k         # ∂_y ↔ i*k_y
        return sp_fft.ifft2(grad_k).real

def apply_lap_2d(field):
    # 完全捨棄有限差分矩陣，改用絕對精準的傅立葉頻域計算 Laplacian
    # field 的形狀為 (N_current, Ly, Lx)
    field_k = sp_fft.fft2(field, axes=(1, 2))
    
    # 乘上我們早就準備好的 2D 頻域 k^2 矩陣
    # k2_2d 的形狀是 (Ly, Lx)，Numpy 會自動漂亮地廣播 (Broadcast) 到所有 Ncopy 身上
    lap_k = -k2_2d * field_k
    
    # 轉回實數空間
    return sp_fft.ifft2(lap_k, axes=(1, 2)).real

def Hamiltonian(h, rho, theta):
    # rho, theta: (Ncopy, Ly*Lx) 以配合 Lagrangian
    rho_3d = rho.reshape(Ncopy, Ly, Lx)
    theta_3d = theta.reshape(Ncopy, Ly, Lx)
    lap_rho = apply_lap_2d(rho_3d)
    lap_theta = apply_lap_2d(theta_3d)
    det_part = apply_lap_2d(-D * lap_rho - rho_3d + rho_3d**3+lam*(apply_grad_y(rho_3d))**2)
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
################################
# 支援命令列指定設定檔：python script.py my_config.json（沒給就預設讀 config.json）
config_path = sys.argv[1] if len(sys.argv) > 1 else "config.json"
with open(config_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

# --- 網格與時間參數 ---
Lx         = int(cfg["Lx"])
Ly         = int(cfg["Ly"])
h          = float(cfg["h"])
Ncopy      = int(cfg["Ncopy"])
Tmax       = float(cfg["Tmax"])
w          = int(cfg["w"])
d          = int(cfg["d"])

# --- 物理參數 ---
aa         = float(cfg["aa"])
D          = float(cfg["D"])
lam        = float(cfg["lam"])
rho0       = float(cfg["rho0"])
solRho     = np.array(cfg.get("solRho", [-1.0, 0.0, 1.0]), dtype=float)
upward     = bool(cfg["upward"])

# --- 演算法與迭代參數 ---
dtau       = float(cfg["dtau"])
gamma      = float(cfg["gamma"])
iterations = int(cfg["iterations"])
plotStep   = int(cfg["plotStep"])
dt_relax   = float(cfg.get("dt_relax", 0.001))
relax_steps = int(cfg.get("relax_steps", 20000))

# --- 初始條件與檔案路徑 ---
previous_data = bool(cfg["previous_data"])
extract_ratio = float(cfg["extract_ratio"])
pad_ratio     = float(cfg["pad_ratio"])
resume_file   = cfg.get("resume_file", "")
initial_guess = cfg.get("initial_guess", "")
relaxed_file  = cfg.get("relaxed_file", "")

# --- 衍生變數 ---
s = np.linspace(0, Tmax, Ncopy)
ds = s[1] - s[0]
dnu = ds
r = dtau / dnu

print(f"Loaded config: {config_path}")
print(f"conditions: Ly,Lx,Ncopy = {Ly},{Lx},{Ncopy}, h = {h}, D = {D}, lam = {lam}, dtau = {dtau}, iterations = {iterations}, Tmax = {Tmax}")
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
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

############# PATH-TIME UPWIND MATRICES（per-mode + IMEX）##########
N_space = Ly * Lx
A_banded = np.zeros((N_space, 3, Ncopy))
B_banded = np.zeros((N_space, 3, Ncopy))

for col in range(N_space):
    stab = dtau * gamma * (D * k4_flat[col] + 2.0 * k2_flat[col])
    # A: second order + stab on diagonal
    A_banded[col, 2, :] = 1. + 3*r/2. + stab
    A_banded[col, 2, Ncopy-2] = 1. + r + stab
    A_banded[col, 2, Ncopy-1] = 1. #+ stab

    # 2. First upper diagonal
    A_banded[col, 1, 1:] = -2*r
    A_banded[col, 1, Ncopy-1] = -r

    # 3. Second upper diagonal
    A_banded[col, 0, 2:] = r/2.

    # ================= B 矩陣 (Lower Triangular) =================
    # scipy 規定下三角帶狀矩陣：row 0 是主對角線，row 1 是一階下方，row 2 是二階下方

    # 1. Main diagonal
    B_banded[col, 0, :] = 1. + 3*r/2. + stab
    B_banded[col, 0, 1] = 1. + r + stab
    B_banded[col, 0, 0] = 1.0 #+ stab 

    # 2. First lower diagonal
    B_banded[col, 1, :-1] = -2*r
    B_banded[col, 1, 0] = -r

    # 3. Second lower diagonal
    B_banded[col, 2, :-2] = r/2.

# 1. 建立長方形的 2D Laplacian (大小是 (Lx*Ly) x (Lx*Ly))
# Lap_Matrix = build_rect_2d_laplacian(Lx, Ly, h)

# 2. 建立隱式算子
# I_total = sparse.identity(Lx * Ly, format='csr')
# Operator_Matrix = I_total - dtau * D * Lap_Matrix

# 3. 預先分解
# solve_2D = factorized(Operator_Matrix)


########## ARRAY CREATION

rho   = np.zeros((Ncopy,Ly,Lx), dtype=complex)

theta = np.zeros((Ncopy,Ly,Lx), dtype=complex)

U = np.zeros((Ncopy,Ly,Lx), dtype=complex)
U_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)

V = np.zeros((Ncopy,Ly,Lx), dtype=complex)
V_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)

U2_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
V2_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)

reaction_U = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V = np.zeros((Ncopy,Ly,Lx), dtype=complex)


if(upward==True):
    rho_bg = solRho[0]    # 背景濃度 (兩邊)
    rho_bump = solRho[2]  # 突起濃度 (中間)
    rho1 = rho_bg * np.ones((Ly, Lx), dtype=complex)
    
    # 2. 計算突起區應該佔用的總網格數
    total_grids = Ly * Lx
    # 注意：分母可能會是複數，如果你確定 solRho 是實數，可以加上 .real 以免產生警告
    bump_grids = total_grids * (rho0 - rho_bg) / (rho_bump - rho_bg)
    
    # 3. 換算成 Y 軸上的寬度 w (因為 X 軸全滿，所以除以 Lx)
    # 取 int(round()) 是因為網格數必須是整數
    w = int(round(bump_grids.real / Lx))
    
    # 確保 w 不會超過系統邊界
    w = max(1, min(w, Ly - 1))
    
    # 4. 找到 Y 軸正中間的起始與結束索引
    y_start = (Ly // 2) - (w // 2)
    y_end = y_start + w
    
    # 5. 賦值：將中間這一段橫條設定為突起濃度
    rho1[y_start:y_end, :] = rho_bump
    
    # 6. 【關鍵】消除網格整數化帶來的微小誤差
    # 因為前面用了 int(round())，平均濃度可能會是 0.65001 或 0.64999
    # 直接全域平移一個極小的值，強制讓平均值精準等於 rho0
    current_mean = np.mean(rho1).real
    rho1 += (rho0 - current_mean)
    
    rho1k = np.fft.fft2(rho1)
    
    rho2 = rho0*np.ones((Ly,Lx), dtype=complex)
    rho2k = np.fft.fft2(rho2)
else:
    rho1 = solRho[0]*np.ones((Ly,Lx), dtype=complex)
    rho2 = solRho[0]*np.ones((Ly,Lx), dtype=complex)
    
    # 起點：左低右高
    # rho1[Ly//2,Lx//2] = solRho[0]
    rho1[(Ly//2-d):(Ly//2-d+w),Lx//2] = solRho[2]
    rho1k = np.fft.fft2(rho1)
    
    # 終點：左高右低
    rho2[(Ly//2):(Ly//2+w),Lx//2] = solRho[2]
    rho2[0,0] = solRho[0]
    rho2k = np.fft.fft2(rho2)
# check if mass is conserved
print("mass of rho1", np.sum(rho1))
print("mass of rho2", np.sum(rho2))
# ==========================================
# [新增] 預先放鬆 (Pre-relaxation) 區塊
# 目的：讓銳利的初始猜測自然擴散成真實的物理穩態
# ==========================================
print("Relaxing Initial and Final states to exact Model B equilibria...")

if os.path.exists(relaxed_file):
    data = np.load(relaxed_file)
    rho1 = data['rho1']
    rho2 = data['rho2']
else:	
    def relax_model_b_smart(rho_state, tol=1e-7, max_steps=500000):
        rho_2d = rho_state.copy().real
        target_mass = np.mean(rho_2d)
        implicit_denom = 1.0 + dt_relax * D * k4_2d
        
        print("開始尋找絕對物理穩態...")
        for step in range(1, max_steps + 1):
            rho_old = rho_2d.copy()
            
            # 1. 計算化學勢的顯式部分
            mu_explicit = -rho_2d + rho_2d**3+lam*(apply_grad_y(rho_2d))**2
            mu_k = sp_fft.fft2(mu_explicit)
            
            # 2. 半隱式時間推進
            lap_mu_k = -k2_2d * mu_k
            rho_k = sp_fft.fft2(rho_2d)
            rho_k_new = (rho_k + dt_relax * lap_mu_k) / implicit_denom
            
            rho_2d = sp_fft.ifft2(rho_k_new).real
            rho_2d = rho_2d - np.mean(rho_2d) + target_mass # 質量守恆
            
            # ====================================================
            # 每 1000 步進行一次「嚴格物理穩態檢測」
            # ====================================================
            if step % 1000 == 0:
                # 條件一：計算密度的最大變化率 (dRho/dt)
                max_diff = np.max(np.abs(rho_2d - rho_old)) / dt_relax
                
                # 條件二：計算真實化學勢 mu = -D*Lap(rho) - rho + rho^3 的「空間變異數 (Variance)」
                lap_rho = sp_fft.ifft2(-k2_2d * sp_fft.fft2(rho_2d)).real
                mu_full = -D * lap_rho - rho_2d + rho_2d**3+lam*(apply_grad_y(rho_2d))**2
                mu_variance = np.var(mu_full) # 如果 mu 是常數，變異數必須趨近於 0
                
                print(f"   [Step {step:5d}] dRho/dt = {max_diff:.2e} | mu 變異數 = {mu_variance:.2e}")
                
                # 當兩個指標都小於容忍值(tol)時，確認抵達絕對穩態！
                if max_diff < tol and mu_variance < tol:
                    print(f"✅ 成功！系統在第 {step} 步抵達絕對物理穩態！")
                    break
                    
        if step == max_steps:
            print("⚠️ 警告：達到最大步數但尚未完全收斂，請考慮增加 max_steps 或檢查初始物理設定。")
            
        return rho_2d + 0j

    # 取代原本的呼叫方式：
    print("--- 放鬆起點 rho1 ---")
    rho1 = relax_model_b_smart(rho1,max_steps=20000000)
    print("--- 放鬆終點 rho2 ---")
    rho2 = relax_model_b_smart(rho2,max_steps=20000000)
    np.savez(relaxed_file, rho1=rho1, rho2=rho2)

    # ==========================================
    # [新增] 視覺化：畫出平滑後的初始與終點狀態
    # 目的：檢查 Relaxation 是否成功產生物理介面 (tanh 曲線)
    # ==========================================
    fig_relax, (ax_r1, ax_r2, ax_r3) = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')

    # 1. 畫 rho1 的 2D 熱圖
    im_r1 = ax_r1.imshow(rho1.real, cmap='hot', vmin=-1.5, vmax=1.5, origin='lower', aspect='auto')
    ax_r1.set_title("Relaxed Initial State (rho1)")
    ax_r1.set_xlabel("x index")
    ax_r1.set_ylabel("y index")
    fig_relax.colorbar(im_r1, ax=ax_r1, shrink=0.8, label=r"$\rho$")

    # 2. 畫 rho2 的 2D 熱圖
    im_r2 = ax_r2.imshow(rho2.real, cmap='bwr', vmin=-1.5, vmax=1.5, origin='lower', aspect='auto')
    ax_r2.set_title("Relaxed Final State (rho2)")
    ax_r2.set_xlabel("x index")
    ax_r2.set_ylabel("y index")
    fig_relax.colorbar(im_r2, ax=ax_r2, shrink=0.8, label=r"$\rho$")

    # 3. 畫 1D 截面圖 (切在中間的 X 軸上，觀察 y 方向的介面變化)
    mid_x = Lx // 2
    ax_r3.plot(rho1.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
    ax_r3.plot(rho2.real[:, mid_x], 's-', label='rho2 (End)', color='red', markersize=4)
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
    # ==========================================

rho1k = sp_fft.fft2(rho1)
rho2k = sp_fft.fft2(rho2)
reaction_U_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)


######  INITIAL CONDITIONS 
if previous_data == True:
    if os.path.exists(initial_guess):
        print('initial_guess found')
        data = np.load(initial_guess)
        rho_old = data['rho']
        theta_old = data['theta']
        T_old = data['Tmax']
        Ncopy_old = data['Ncopy']
        Lx_old = data['Lx']
        Ly_old = data['Ly']

        # extract rho and theta from 0 to 0.9*T_old
        extract_frames = int(extract_ratio * Ncopy_old)
        rho_old = rho_old[:extract_frames,:,:]
        theta_old = theta_old[:extract_frames,:,:]
        # rho_old = rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        # theta_old = theta_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        Ncopy_old = extract_frames
        T_old = T_old * extract_ratio

        N_pad = int(Ncopy * pad_ratio)  # 停留在初始狀態的步數
        N_zoom = Ncopy - N_pad          # 剩下的步數留給過渡路徑 (舊資料)

        import scipy.ndimage as ndimage

        zoom_factors = (N_zoom / Ncopy_old, Ly / Ly_old, Lx / Lx_old)
        rho_zoomed = ndimage.zoom(rho_old.real, zoom_factors, order=1).astype(complex)
        theta_zoomed = ndimage.zoom(theta_old.real, zoom_factors, order=1).astype(complex)

        # 4. 建立全新的完整陣列，並拼裝 Padding 與 Zoomed 資料
        rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
        theta = np.zeros((Ncopy, Ly, Lx), dtype=complex)

        # 🚀 填充 t 靠近 0 的 Padding (停留在初始穩態)
        rho[:N_pad, :, :] = rho1
        theta[:N_pad, :, :] = 0.0 + 0j

        # 🚀 填充後半段的過渡路徑
        rho[N_pad:, :, :] = rho_zoomed
        theta[N_pad:, :, :] = theta_zoomed
        rho[0,:,:]       = rho1
        rho[Ncopy-1,:,:] = rho2
        theta[0,:,:]       = 0.0 + 0j
        theta[Ncopy-1,:,:] = 0.0 + 0j
        print('----------------	')
else:
    rho[0,:,:]       = rho1
    rho[Ncopy-1,:,:] = rho2
    # deterministically set the initial condition
    amp = 0.4
    y_coords = np.arange(Ly)
    x_coords = np.arange(Lx)
    Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')

    # randomly set the initial condition
    noise_amp = 0.5  # noise amplitude
    np.random.seed(42 if Lx == 1 else None)

    for j in range(1,Ncopy-1):
        tt = float(j)/Ncopy
        linear = rho1*(1-tt) + tt*rho2
        # deterministic initial condition
        bump = amp * np.square(np.sin(PI * Y / Ly)) * np.power(np.sin(PI * tt), 2)
        # random initial condition
        # bump = noise_amp*np.random.normal(0, 1, size=(Ly,Lx))*np.sin(PI*tt)
        bump = bump - np.mean(bump)
        rho[j,:,:] = linear + bump

if os.path.exists(resume_file):
    print('resume file found')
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
    # plotStep = data['plotStep']
    start_iter = end_iterations + 1
    print('----------------	resume_file found	----------------')
else:
    start_iter = 0
U = rho + theta
V = rho - theta
###### Evolve Loop (GDA Algorithm 1: path-time upwind + full reaction) ######
start_time = time.time()
print("start_iter", start_iter)
print("iterations", iterations)
i = start_iter
while i >= 0:

    # ================= UPDATE U =================
    # 1. 完整 reaction（含空間擴散 D*Lap）
    lap_rho   = apply_lap_2d(rho)
    lap_theta = apply_lap_2d(theta)
    # Model B: dH_drho = -D*lap(lap_theta) - (1-3*rho^2)*lap_theta
    dH_drho   = -D * apply_lap_2d(lap_theta) - (1 - 3*rho**2) * lap_theta-2*lam*apply_grad_y((apply_grad_y(rho)*lap_theta))
    # Model B: dH_dtheta = lap(-D*lap_rho - rho + rho^3) - aa*lap_theta
    dH_dtheta = apply_lap_2d(-D * lap_rho - rho + rho**3+lam*(apply_grad_y(rho)**2)) - aa * lap_theta
    reaction_U = dH_drho - dH_dtheta

    # 2. 空間 FFT2
    U_Fourier[:] = sp_fft.fft2(U, axes=(1, 2))
    V_Fourier[:] = sp_fft.fft2(V, axes=(1, 2))
    reaction_U_Fourier[:] = sp_fft.fft2(reaction_U, axes=(1, 2))

    # 3. 路徑時間邊界條件 (t = T)
    # U_new[Ncopy-1] = -V[Ncopy-1] + 2*rho2  => 在 Fourier 裡做
    # RHS_U_Fourier = U_Fourier + dtau * reaction_U_Fourier
    # RHS_U_Fourier[Ncopy-1, :, :] = -V_Fourier[Ncopy-1, :, :] + 2.0 * rho2k
    # # 4. 對每個空間 mode 解 A @ U_new = RHS (path-time)
    # N_space = Ly * Lx
    # RHS_flat = RHS_U_Fourier.reshape(Ncopy, -1)
    # U_new_flat = solve_triangular(A_solve_upper_adapted, RHS_flat, check_finite=False)
    # U2_Fourier[:] = U_new_flat.reshape(Ncopy, Ly, Lx)
    RHS_U_Fourier = U_Fourier + dtau * reaction_U_Fourier
    RHS_U_Fourier[Ncopy-1, :, :] = -V_Fourier[Ncopy-1, :, :] + 2.0 * rho2k
    N_space = Ly * Lx
    RHS_flat = RHS_U_Fourier.reshape(Ncopy, -1)
    U_Fourier_flat = U_Fourier.reshape(Ncopy, -1)
    U_new_flat = np.zeros_like(RHS_flat)
    for col in range(N_space):
        stab_term = gamma * (D * k4_flat[col] + 2.0 * k2_flat[col]) * U_Fourier_flat[:, col]
        RHS_col = RHS_flat[:, col] + dtau * stab_term
        RHS_col[-1] = RHS_flat[-1, col]
        U_new_flat[:, col] = solve_banded((0, 2), A_banded[col], RHS_col)
    U2_Fourier[:] = U_new_flat.reshape(Ncopy, Ly, Lx)

    U[:] = sp_fft.ifft2(U2_Fourier, axes=(1, 2)).real
    rho = 0.5 * (U + V)
    theta = 0.5 * (U - V)
    # print("rho ", np.mean(rho.real))
    # print("theta: ", np.mean(theta.real))
    
    target_mass = np.mean(rho1)
    rho = rho - np.mean(rho, axis=(1,2), keepdims=True) + target_mass
    theta = theta - np.mean(theta, axis=(1,2), keepdims=True)
    rho[0] = rho1
    rho[Ncopy-1] = rho2
    theta[0] = 0.0 + 0j       # 穩態起點絕對沒有雜訊
    theta[Ncopy-1] = 0.0 + 0j # 穩態終點絕對沒有雜訊
    U = rho + theta
    V = rho - theta

    # ================= UPDATE V =================
    lap_rho   = apply_lap_2d(rho)
    lap_theta = apply_lap_2d(theta)
    # Model B: dH_drho = -D*lap(lap_theta) - (1-3*rho^2)*lap_theta
    dH_drho   = -D * apply_lap_2d(lap_theta) - (1 - 3*rho**2) * lap_theta-2*lam*apply_grad_y((apply_grad_y(rho)*lap_theta))
    # Model B: dH_dtheta = lap(-D*lap_rho - rho + rho^3) - aa*lap_theta
    dH_dtheta = apply_lap_2d(-D * lap_rho - rho + rho**3+lam*(apply_grad_y(rho)**2)) - aa * lap_theta
    reaction_U = dH_drho - dH_dtheta
    reaction_V = dH_drho + dH_dtheta
    reaction_V_Fourier[:] = sp_fft.fft2(reaction_V, axes=(1, 2))
    U_Fourier[:] = sp_fft.fft2(U, axes=(1, 2))
    V_Fourier[:] = sp_fft.fft2(V, axes=(1, 2))

    # 邊界條件 (t = 0): V_new[0] = -U[0] + 2*rho1
    # RHS_V_Fourier = V_Fourier + dtau * reaction_V_Fourier
    # RHS_V_Fourier[0, :, :] = -U_Fourier[0, :, :] + 2.0 * rho1k

    # RHS_V_flat = RHS_V_Fourier.reshape(Ncopy, -1)
    # V_new_flat = solve_triangular(B_solve_lower_adapted, RHS_V_flat, lower=True, check_finite=False)
    # V2_Fourier[:] = V_new_flat.reshape(Ncopy, Ly, Lx)
    RHS_V_Fourier = V_Fourier + dtau * reaction_V_Fourier
    RHS_V_Fourier[0, :, :] = -U_Fourier[0, :, :] + 2.0 * rho1k

    RHS_V_flat = RHS_V_Fourier.reshape(Ncopy, -1)
    V_Fourier_flat = V_Fourier.reshape(Ncopy, -1)
    V_new_flat = np.zeros_like(RHS_V_flat)
    for col in range(N_space):
        stab_term = gamma * (D * k4_flat[col] + 2.0 * k2_flat[col]) * V_Fourier_flat[:, col]
        RHS_col = RHS_V_flat[:, col] + dtau * stab_term
        RHS_col[0] = RHS_V_flat[0, col]
        V_new_flat[:, col] = solve_banded((2, 0), B_banded[col], RHS_col)
    V2_Fourier[:] = V_new_flat.reshape(Ncopy, Ly, Lx)
    V[:] = sp_fft.ifft2(V2_Fourier, axes=(1, 2)).real
    rho = 0.5 * (U + V)
    theta = 0.5 * (U - V)
    # print("rho ", np.mean(rho.real))
    # print("theta: ", np.mean(theta.real))
    target_mass = np.mean(rho1)
    rho = rho - np.mean(rho, axis=(1,2), keepdims=True) + target_mass
    theta = theta - np.mean(theta, axis=(1,2), keepdims=True)
    # print("-----------------"+str(i)+"----------------")
    rho[0] = rho1
    rho[Ncopy-1] = rho2
    theta[0] = 0.0 + 0j       # 穩態起點絕對沒有雜訊
    theta[Ncopy-1] = 0.0 + 0j # 穩態終點絕對沒有雜訊
    U = rho + theta
    V = rho - theta
    if i > start_iter:
        # 指標一：數值穩定度 (路徑是否不再移動)
        max_diff_rho = np.max(np.abs(rho - old_rho_for_check))

        # 指標二：物理精確度 (Hamiltonian 是否平坦)
        # 1. 取得壓平的 rho 和 theta 來算整條路徑的 H
        rho_1d_check = rho.reshape(Ncopy, -1)
        theta_1d_check = theta.reshape(Ncopy, -1)
        H_path = Hamiltonian(h, rho_1d_check, theta_1d_check).real*h*aa

        # 2. 計算 H 的標準差 (跳過頭尾兩點，避免邊界差分帶來的微小數值震盪)
        delta_H = max(H_path[2:-10]) - min(H_path[2:-10])

        # 判定條件：路徑幾乎不動 ( < 1e-5 ) 且 H 非常平坦 ( 標準差 < 1e-3 )
        # if max_diff_rho < 5e-5 and H_std < Hamiltonian(h,rho_1d_check, theta_1d_check).real[2:-10].max()*h*aa*1e-2:
        #     print(f"\n✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！")
        #     print(f"最大數值誤差 dRho: {max_diff_rho:.2e} | delta_H: {delta_H:.2e}")
        #     break  # 安全跳出，完美存檔！
            
    # 紀錄當前狀態，留給下一步比對
    old_rho_for_check = rho.copy()
    ##################################################
    '''------------ THIRD: PLOT DATA ---------'''
    ##################################################	
        
    if( i%plotStep == 0):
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
        print('actionS=',actionS)
        fig.suptitle(r'$N_\mathrm{copy}=$'+str(int(Ncopy))+r', $L=$'+str(Ly)+r', $\Delta \tau=$'+str("%.1e"%dtau)+r', $D=$'+str("%.1e"%D) +r', $T_\mathrm{max}=$'+str("%.1f"%Tmax)+r', $S=$'+str("%.6f"%(actionS))+', Time '+ str(i*dtau), fontsize=20)
        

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
        mid_x = Lx // 2
        rho_slice = rho[:, :, mid_x].real.T
        t_edges = np.linspace(0, Tmax, Ncopy + 1)
        y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
        im = ax1.pcolormesh(t_edges, y_edges, rho_slice, 
                           cmap='gist_heat', 
                           shading='flat',
                           vmin=-1.5, vmax=1.5)
        cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label(r'$\rho(x_{mid}, y, t)$', fontsize=20)
        ax1.tick_params(axis='both', which='major', labelsize=15)
        ax1.set_yticks([0, Ly-1])
        ax1.set_xlabel('Time', fontsize=20)
        ax1.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)
        Lag = Lagrangian(h, dnu, rho_1d, theta_1d).real

        ### PLOT theta
        theta_map = theta_1d.real.T  # Shape: (Ly*Lx, Ncopy)
        scale = max(abs(theta_map.min()), abs(theta_map.max()))
        im2 = ax2.pcolormesh(t_edges, y_edges, theta_map, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-scale, vmax=scale)
        cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.8)
        cbar2.set_label(r'$\theta(x_{mid}, y, t)$', fontsize=20)
        ax2.tick_params(axis='both', which='major', labelsize=15)
        ax2.set_yticks([0, Ly-1])
        ax2.set_xlabel('Time', fontsize=20)
        ax2.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT Lagrangian and Hamiltonian
        ax3.set_aspect('auto')
        F_path = calculate_free_energy_path(rho, h, D)*aa*2
        dF_dt = np.diff(F_path) / dnu
        dF_dt = np.append(dF_dt, 0)
        if lam == 0:
            ax3.plot(np.linspace(0,1,Ncopy), np.maximum(dF_dt, 0), label=r'$2*\max(\dot{F}, 0)$', color='red', linestyle=':', linewidth=5)
        ax3.plot(np.linspace(0,1,Ncopy), Lag*h*aa, label=r'$L(\rho,\dot\rho)$', color='black'  ) 
        ax3.plot(np.linspace(0,1,Ncopy), Hamiltonian(h,rho_1d, theta_1d).real*h*aa, label=r'$H(\rho,\theta)$', color='brown' , linestyle='-.') 
        plt.legend(loc='best', fontsize=14)
        ax3.tick_params(axis='both', which='major', labelsize=15)
        ax3.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
        ax3.set_ylabel(r'$L$', fontsize=20)
        ax3.set_xlim(0,1)
        ax3.set_ylim(-0.001, max(Lag[2:-10].max()*h*aa, Hamiltonian(h,rho_1d, theta_1d).real[2:-10].max()*h*aa)*1.2)
        if i > start_iter:
            print('max_diff_rho, delta_H:', max_diff_rho, delta_H)
            print('Lag_max:',max(Lag*h*aa),'Lag_min',min(Lag*h*aa))
        if(upward==True):
            plt.savefig('upward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        else:
            plt.savefig('downward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        plt.clf()
        plt.close()
        np.savez_compressed(f'checkpoints/L{Ly}_N{Ncopy}_Tmax{Tmax}_h{h}_lam{lam}.npz', rho=rho, theta=theta, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, aa=aa, D=D, dtau=dtau, lam = lam, upward=upward, iterations=i, plotStep=plotStep)
    i += 1



