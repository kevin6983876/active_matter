import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
from scipy.linalg import solve_banded
from scipy.sparse import diags, bmat
from scipy.sparse.linalg import splu
import json
import argparse
import requests
start_time = time.time()
PI = math.pi
##############################
""" DEFINE FUNCTIONS """
###############################
############# 2D SPARSE SOLVER SETUP ##########

def apply_lap_2d(field):
    # 完全捨棄有限差分矩陣，改用絕對精準的傅立葉頻域計算 Laplacian
    # field 的形狀為 (N_current, Ly, Lx)
    field_k = sp_fft.fft2(field, axes=(1, 2))
    lap_k = -k2_2d * field_k
    return sp_fft.ifft2(lap_k, axes=(1, 2)).real

def apply_grad_y(field):
    """
    ∂_y field (1D along y), via FFT.
    field shape: (N_current, Ly, Lx)
    returns: same shape (real part)
    """
    field_k = sp_fft.fft2(field, axes=(1, 2))
    grad_k = 1j * np.sin(KY * h)/h * field_k         # ∂_y ↔ i*k_y
    return sp_fft.ifft2(grad_k, axes=(1, 2)).real

def kh_coefficients(rho3, m3, eps=1e-4):
    """計算 KH 模型的安全變數與二次型雜訊矩陣係數"""
    # 物理嚴謹防護：係數飽和法
    rho_safe = np.clip(rho3.real, 1e-6, 1.0 - 1e-6) + 0j
    
    # m 應該被限制在 [-rho, rho] 之間確保矩陣正定性 (可選，強烈建議)
    m_safe = np.clip(m3.real, -rho_safe.real + 1e-6, rho_safe.real - 1e-6) + 0j
    
    # 加入 eps 底噪，防止退化遷移率導致 MAM 矩陣奇異點崩潰
    C11 = rho_safe * (1.0 - rho_safe) + eps
    C12 = m_safe   * (1.0 - rho_safe)
    C22 = (rho_safe - m_safe**2) + eps
    
    return rho_safe, m_safe, C11, C12, C22


def compute_kh_derivatives(Pe, rho, m, p_rho, p_m):
    """
    計算所有的變分導數 (dH/dprho, dH_dpm, dH/drho, dH/dm)
    採用 Bounded Model B 的「通量 (Flux) 與 散度 (Divergence)」嚴謹寫法
    """
    # 【1. 計算安全變數與二次型係數】
    rho_safe, m_safe, C11, C12, C22 = kh_coefficients(rho, m)
    
    # 【2. 頻域計算空間一階梯度 (Gradients)】
    rho_k = sp_fft.fft2(rho, axes=(1, 2))
    m_k   = sp_fft.fft2(m, axes=(1, 2))
    pr_k  = sp_fft.fft2(p_rho, axes=(1, 2))
    pm_k  = sp_fft.fft2(p_m, axes=(1, 2))
    
    # (註：1j * KY 對應 ∂_y。若未來要擴充成 2D，只需加上 1j * KX 即可)
    grad_rho_y = sp_fft.ifft2(1j * KY * rho_k, axes=(1, 2)).real
    grad_m_y   = sp_fft.ifft2(1j * KY * m_k, axes=(1, 2)).real
    grad_pr_y  = sp_fft.ifft2(1j * KY * pr_k, axes=(1, 2)).real
    grad_pm_y  = sp_fft.ifft2(1j * KY * pm_k, axes=(1, 2)).real

    # 計算二階拉普拉斯 (Laplacians)
    lap_pr = apply_lap_2d(p_rho)
    lap_pm = apply_lap_2d(p_m)

    # 【3. 核心：定義物理通量 (Fluxes)】
    # J_prho = δH/δ(∇p_rho) (對應連續性方程式中的 rho 通量)
    J_prho_y = Pe * m_safe * (1.0 - rho_safe) - grad_rho_y + 2.0 * (C11 * grad_pr_y + C12 * grad_pm_y)
    
    # J_pm = δH/δ(∇p_m) (對應動量 m 的通量)
    J_pm_y = Pe * rho_safe * (1.0 - rho_safe) - grad_m_y + 2.0 * (C12 * grad_pr_y + C22 * grad_pm_y)

    # 【4. 核心：在頻域計算通量的散度 (Divergences)】
    # 這是最精準的寫法，保證 J 向量的散度在數值上絕對守恆
    J_prho_y_k = sp_fft.fft2(J_prho_y, axes=(1, 2))
    div_J_prho = sp_fft.ifft2(1j * KY * J_prho_y_k, axes=(1, 2)).real
    
    J_pm_y_k = sp_fft.fft2(J_pm_y, axes=(1, 2))
    div_J_pm = sp_fft.ifft2(1j * KY * J_pm_y_k, axes=(1, 2)).real

    # 【5. 嚴格組裝最終的變分導數】
    
    # δH/δp_rho = - ∇·(J_prho)
    # (物理意義：這是一個純散度，保證了 rho 的演化必定守恆)
    dH_dprho = -div_J_prho

    # δH/δp_m = - ∇·(J_pm) + 局部反應項
    dH_dpm = -div_J_pm - 2.0 * m_safe + 4.0 * rho_safe * p_m

    # δH/δρ = 局部反應項
    # (因為 KH 的 Action 展開中，ρ 只出現在代數係數裡，沒有嵌套的散度需要處理)
    dH_drho = (lap_pr - Pe * m_safe * grad_pr_y + Pe * (1.0 - 2.0 * rho_safe) * grad_pm_y
               + (1.0 - 2.0 * rho_safe) * grad_pr_y**2 - 2.0 * m_safe * grad_pr_y * grad_pm_y
               + 2.0 * p_m**2 + grad_pm_y**2)
    
    # KH 守恆量特有：扣除空間平均 (讓背景漲落為 0)
    S_mean = np.mean(dH_drho, axis=1, keepdims=True)
    dH_drho_fluct = dH_drho - S_mean

    # δH/δm = 局部反應項
    dH_dm = (lap_pm + Pe * (1.0 - rho_safe) * grad_pr_y - 2.0 * p_m
             + 2.0 * (1.0 - rho_safe) * grad_pr_y * grad_pm_y - 2.0 * m_safe * grad_pm_y**2)

    return dH_dprho, dH_dpm, dH_drho_fluct, dH_dm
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

    # 替換成這行！保證 Hamiltonian 算出來的值包含了 eps 正規化
    rho_safe, m_safe, C11, C12, C22 = kh_coefficients(rho3, m3)

    # Drift terms (記得把原本的 rho3, m3 改成 rho_safe, m_safe)
    term1 = gpr * (Pe * m_safe * (1.0 - rho_safe) - drho)
    term2 = gpm * (Pe * rho_safe * (1.0 - rho_safe) - dm)
    term_react = -2.0 * pm3 * m_safe

    # Conserved-noise quadratic form: (∂p)^T C (∂p) in 1D
    term_quad = C11 * (gpr**2) + 2.0 * C12 * (gpr * gpm) + C22 * (gpm**2)

    # Nonconserved piece
    term_noncons = 2.0*rho_safe * (pm3**2)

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
def physical_drift_KH(Pe, rho3, m3):
    """
    KH deterministic drift (same as relaxation.py).
    rho3, m3: shape (Ncopy, Ly, Lx)
    Returns dot_rho, dot_m: same shape, real.
    """
    lap_rho = apply_lap_2d(rho3)
    lap_m   = apply_lap_2d(m3)
    fm = m3 * (1.0 - rho3)
    fr = rho3 * (1.0 - rho3)
    grad_fm = apply_grad_y(fm)
    grad_fr = apply_grad_y(fr)
    dot_rho = lap_rho - Pe * grad_fm
    dot_m   = lap_m   - Pe * grad_fr - 2.0 * m3
    return dot_rho.real, dot_m.real


def V_phys_and_V_path(Pe, ds, rho3, m3):
    """
    Returns V_phys, V_path: shape (Ncopy,)
    V_phys = integral of (dot_rho^2 + dot_m^2) dy
    V_path = integral of (drho/ds^2 + dm/ds^2) dy
    """
    dot_rho, dot_m = physical_drift_KH(Pe, rho3, m3)
    V_phys = np.sum(dot_rho**2 + dot_m**2, axis=(1, 2)) * h

    # path velocity: same FD as Lagrangian_KH_1D
    rho1d = rho3.reshape(Ncopy, -1)
    m1d   = m3.reshape(Ncopy, -1)
    rhoDot = (np.roll(rho1d, -1, 0) - np.roll(rho1d, 1, 0)) / (2 * ds)
    mDot   = (np.roll(m1d,   -1, 0) - np.roll(m1d,   1, 0)) / (2 * ds)
    rhoDot[0]     = (np.roll(rho1d, -1, 0) - rho1d)[0] / ds
    rhoDot[-1]    = (-np.roll(rho1d, 1, 0) + rho1d)[-1] / ds
    mDot[0]       = (np.roll(m1d, -1, 0) - m1d)[0] / ds
    mDot[-1]      = (-np.roll(m1d, 1, 0) + m1d)[-1] / ds

    rhoDot3 = rhoDot.reshape(Ncopy, Ly, Lx)
    mDot3   = mDot.reshape(Ncopy, Ly, Lx)
    V_path = np.sum(rhoDot3**2 + mDot3**2, axis=(1, 2)) * h
    return V_phys, V_path
def count_sign_flips(L_history, window=20):
    """
    檢查最近的 window 步中，L 變化方向翻轉的次數
    """
    if len(L_history) < window: return False

    recent_L = np.array(L_history[-window:])
    diffs = np.diff(recent_L)

    # 檢查相鄰的差值是否異號 (diff[i] * diff[i+1] < 0)
    flips = np.sum(diffs[:-1] * diffs[1:] < 0)
    print('flips:', flips)

    # 如果翻轉次數超過 window 的一半，幾乎可以確定是高頻震盪
    return flips > Ncopy*100
def send_telegram(message):
    token = "8377200529:AAGFhPlXSot0jXgxvvYutBK05XfJ2bCcVA4"
    chat_id = "8550439334" 
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage", 
                      json={"chat_id": chat_id, "text": message})
    except:
        pass
def code_finish_note(file_name):
    token = "8377200529:AAGFhPlXSot0jXgxvvYutBK05XfJ2bCcVA4"
    chat_id = "8550439334"  
    message = f"{file_name} finished!"
    
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message}
    
    try:
        response = requests.post(url, json=payload)
    except Exception as e:
        print(e)
def code_start_note(file_name):
    token = "8377200529:AAGFhPlXSot0jXgxvvYutBK05XfJ2bCcVA4"
    chat_id = "8550439334"  
    message = f"{file_name} started!"
    
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message}
    
    try:
        response = requests.post(url, json=payload)
    except Exception as e:
        print(e)

################################
""" Start MAM """
##############################

parser = argparse.ArgumentParser(description="執行 KH 模擬模型 (讀取 JSON 設定檔)")

parser.add_argument('--config', type=str, default='KHcheckpoints/KH_input/test1.json',
                    help='input JSON config file path (e.g. KHcheckpoints/KH_input/test1.json)')

args = parser.parse_args()
print(f"loading config from: {args.config}")

with open(args.config, 'r', encoding='utf-8') as f:
    config = json.load(f)

# 2. 提取參數 (這裡為求程式碼相容性，我們將其解包回獨立變數)
Lx = config['Lx']
Ly = config['Ly']
h  = config['h']
Ncopy = config['Ncopy']
Tmax = config['Tmax']
Pe = config['Pe']

previous_data = config['previous_data']
path_reverse = config['path_reverse']
boundary_reverse = config['boundary_reverse']
threshold = config['threshold']

direction = config['direction']
rho_0 = config['rho_0']
dtau = config['dtau']
extract_ratio = config['extract_ratio']
pad_ratio = config['pad_ratio']
pad_early_time = config['pad_early_time']
spatial_asymmetry = config['spatial_asymmetry']

plotStep = config['plotStep']
resume_file = config['resume_file']
relaxed_file = config['relaxed_file']
initial_guess = config['initial_guess']
relaxed_file_rho1 = config['relaxed_file_rho1']
relaxed_file_rho2 = config['relaxed_file_rho2']

s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]

# theoreticla spinodal points
high =3/4+1/4*np.sqrt(1-16/Pe**2)
low =3/4-1/4*np.sqrt(1-16/Pe**2)
print('theoretical spinodal points: high =', high, 'low =', low)
r = dtau/dnu
# resume_file = f"KHcheckpoints/checkpoint_Ly{Ly}_N{Ncopy}_T{Tmax}_Pe{Pe}_dtau{dtau}_i1300.npz"
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
gamma_rho = config['gamma_rho']
gamma_m = config['gamma_m']
# 2D Fourier 波數（與 fft2(..., axes=(1,2)) 對應）
kx = 2 * PI * sp_fft.fftfreq(Lx, d=h)
ky = 2 * PI * sp_fft.fftfreq(Ly, d=h)
# 若 Lx 或 Ly 為 1，確保為 1D 且長度正確
if np.isscalar(kx) or kx.size == 1:
    kx = np.atleast_1d(kx)
if np.isscalar(ky) or ky.size == 1:
    ky = np.atleast_1d(ky)
KY, KX = np.meshgrid(ky, kx, indexing='ij')   # shape (Ly, Lx)

KX_mod_sq = (2.0 / h * np.sin(KX * h / 2.0))**2
KY_mod_sq = (2.0 / h * np.sin(KY * h / 2.0))**2
k2_2d = KX_mod_sq + KY_mod_sq
kx_max = np.max(np.abs(kx))
ky_max = np.max(np.abs(ky))
k_max_sq = (kx_max**2 + ky_max**2) if (kx_max**2 + ky_max**2) > 0 else 1.0
k_cutoff_sq = 0.45 * k_max_sq  # 約對應 2/3 頻率極限的平方

# 4 階指數能提供平滑邊緣，完美避免實數空間的鋸齒震盪
smooth_filter = np.exp(- (k2_2d / k_cutoff_sq)**4 )
# ----------------------------------------------------

k4_2d = k2_2d**2
k4_flat = k4_2d.ravel()   # shape (Ly*Lx,) 與 U_Fourier.reshape(Ncopy,-1) 的 column 對應
k2_flat = k2_2d.ravel()   # [新增] 準備 k2 的 flat 陣列
# ############# PATH-TIME UPWIND MATRICES（per-mode + IMEX）##########
# A_banded_rho = np.zeros((Ly, 3, Ncopy))
# A_banded_m = np.zeros((Ly, 3, Ncopy))
# B_banded_rho = np.zeros((Ly, 3, Ncopy))
# B_banded_m = np.zeros((Ly, 3, Ncopy))

# for col in range(Ly):
#     # stab_vec = dtau * gamma * (2.0 * k2_flat)
#     stab_vec_rho = dtau * gamma_rho * (2.0 * k2_flat)
#     stab_vec_m = dtau * gamma_m * (2.0 * k2_flat)
#     # A: second order + stab on diagonal
#     A_banded_rho[col, 2, :] = 1. + 3*r/2. + stab_vec_rho[col]
#     A_banded_rho[col, 2, Ncopy-2] = 1. + r + stab_vec_rho[col]
#     A_banded_rho[col, 2, Ncopy-1] = 1. 

#     # 2. First upper diagonal
#     A_banded_rho[col, 1, 1:] = -2*r
#     A_banded_rho[col, 1, Ncopy-1] = -r

#     # 3. Second upper diagonal
#     A_banded_rho[col, 0, 2:] = r/2.

#     A_banded_m[col, 2, :] = 1. + 3*r/2. + stab_vec_m[col]
#     A_banded_m[col, 2, Ncopy-2] = 1. + r + stab_vec_m[col]
#     A_banded_m[col, 2, Ncopy-1] = 1. 

#     # 2. First upper diagonal
#     A_banded_m[col, 1, 1:] = -2*r
#     A_banded_m[col, 1, Ncopy-1] = -r

#     # 3. Second upper diagonal
#     A_banded_m[col, 0, 2:] = r/2.

#     # ================= B 矩陣 (Lower Triangular) =================
#     # scipy 規定下三角帶狀矩陣：row 0 是主對角線，row 1 是一階下方，row 2 是二階下方

#     # 1. Main diagonal
#     B_banded_rho[col, 0, :] = 1. + 3*r/2. + stab_vec_rho[col]
#     B_banded_rho[col, 0, 1] = 1. + r + stab_vec_rho[col]
#     B_banded_rho[col, 0, 0] = 1.0  

#     # 2. First lower diagonal
#     B_banded_rho[col, 1, :-1] = -2*r
#     B_banded_rho[col, 1, 0] = -r

#     # 3. Second lower diagonal
#     B_banded_rho[col, 2, :-2] = r/2.

#     B_banded_m[col, 0, :] = 1. + 3*r/2. + stab_vec_m[col]
#     B_banded_m[col, 0, 1] = 1. + r + stab_vec_m[col]
#     B_banded_m[col, 0, 0] = 1.0  

#     # 2. First lower diagonal
#     B_banded_m[col, 1, :-1] = -2*r
#     B_banded_m[col, 1, 0] = -r

#     # 3. Second lower diagonal
#     B_banded_m[col, 2, :-2] = r/2.

############# CROSS-COUPLED IMPLICIT BLOCK MATRICES ##########
# 取代原本的 A_banded 與 B_banded，並徹底捨棄 gamma 人工穩定參數
# LU_solvers = []
LU_solvers_rho = []
LU_solvers_m = []
for col in range(Ly):
    k2 = k2_flat[col]

    # --- 計算各自的人工穩定項 ---
    stab_vec_rho = dtau * gamma_rho * (2.0 * k2) 
    stab_vec_m   = dtau * gamma_m   * (2.0 * k2) 
    
    
    # === B 矩陣 for rho ===
    main_B_rho = np.full(Ncopy, 1.0 + 3*r/2.0) + stab_vec_rho
    main_B_rho[1] = 1.0 + r + stab_vec_rho[1]
    main_B_rho[0] = 1.0 
    low1_B_rho = np.full(Ncopy-1, -2*r)
    low1_B_rho[0] = -r
    low2_B_rho = np.full(Ncopy-2, r/2.0)
    B_sparse_rho = diags([main_B_rho, low1_B_rho, low2_B_rho], [0, -1, -2], format='csc')
    A_sparse_rho = B_sparse_rho.transpose().tocsc()
    
    # === B 矩陣 for m ===
    main_B_m = np.full(Ncopy, 1.0 + 3*r/2.0) + stab_vec_m
    main_B_m[1] = 1.0 + r + stab_vec_m[1]
    main_B_m[0] = 1.0 
    low1_B_m = np.full(Ncopy-1, -2*r)
    low1_B_m[0] = -r
    low2_B_m = np.full(Ncopy-2, r/2.0)
    B_sparse_m = diags([main_B_m, low1_B_m, low2_B_m], [0, -1, -2], format='csc')
    A_sparse_m = B_sparse_m.transpose().tocsc()
    # # === B 矩陣 (下三角，對應 V 演化的迎風格式) ===
    # main_B = np.full(Ncopy, 1.0 + 3*r/2.0)
    # main_B[1] = 1.0 + r
    # main_B[0] = 1.0  # V 的時間起點 (t=0) 邊界條件
    
    # low1_B = np.full(Ncopy-1, -2*r)
    # low1_B[0] = -r
    
    # low2_B = np.full(Ncopy-2, r/2.0)
    
    # # 建立稀疏格式的 B 矩陣
    # B_sparse = diags([main_B, low1_B, low2_B], [0, -1, -2], format='csc')
    
    # # === A 矩陣 (上三角，對應 U 演化) ===
    # # 物理上 A 就是 B 的轉置 (時間反向演化)
    # A_sparse = B_sparse.transpose().tocsc()
    
    # === 交叉耦合擴散項 (Cross terms) ===
    # 這就是讓系統「無條件穩定」的魔法，將高頻擴散項移到隱式求解
    c = dtau * k2
    cross_V_diag = np.full(Ncopy, c)
    cross_V_diag[0] = 0.0  # t=0 的 V 邊界不參與耦合
    
    cross_U_diag = np.full(Ncopy, -c)
    cross_U_diag[-1] = 0.0 # t=Tmax 的 U 邊界不參與耦合
    
    cross_V = diags([cross_V_diag], [0], format='csc')
    cross_U = diags([cross_U_diag], [0], format='csc')
    
    # === 組裝 2N x 2N 區塊矩陣 ===
    # M = [   B       c*I  ]
    #     [ -c*I       A   ]
    # M_block = bmat([[B_sparse, cross_V], [cross_U, A_sparse]], format='csc')
    # M_block = M_block.astype(complex)
    
    # # 預先進行 LU 分解 (SuperLU)，後續演化迴圈中每次只需 O(N) 的極速代入！
    # LU_solvers.append(splu(M_block))
    # === 分別組裝並儲存 LU 分解 ===
    M_block_rho = bmat([[B_sparse_rho, cross_V], [cross_U, A_sparse_rho]], format='csc').astype(complex)
    LU_solvers_rho.append(splu(M_block_rho))
    
    M_block_m = bmat([[B_sparse_m, cross_V], [cross_U, A_sparse_m]], format='csc').astype(complex)
    LU_solvers_m.append(splu(M_block_m))

########## ARRAY CREATION

rho   = np.zeros((Ncopy, Ly, Lx), dtype=complex)
m     = np.zeros((Ncopy, Ly, Lx), dtype=complex)
p_rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
p_m   = np.zeros((Ncopy, Ly, Lx), dtype=complex)

# 兩套 U/V（每個 (q,p) 一套）
U_rho = rho + p_rho
V_rho = rho - p_rho
U_m   = m + p_m
V_m   = m - p_m

U_rho_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
V_rho_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
U_m_Fourier   = np.zeros((Ncopy,Ly,Lx), dtype=complex)
V_m_Fourier   = np.zeros((Ncopy,Ly,Lx), dtype=complex)

reaction_U_rho = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_rho = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_U_m   = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_m   = np.zeros((Ncopy,Ly,Lx), dtype=complex)

reaction_U_rho_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_rho_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_U_m_Fourier   = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_m_Fourier   = np.zeros((Ncopy,Ly,Lx), dtype=complex)

if os.path.exists(relaxed_file):
    data = np.load(relaxed_file)
    if boundary_reverse == True:
        rho1 = data['rho2']
        rho2 = data['rho1']
        m1 = data['m2']
        m2 = data['m1']
        rho1k = sp_fft.fft2(rho1)
        rho2k = sp_fft.fft2(rho2)
        m1k = sp_fft.fft2(m1)
        m2k = sp_fft.fft2(m2)
    else:
        rho1 = data['rho1']
        rho2 = data['rho2']
        m1 = data['m1']
        m2 = data['m2']
        rho1k = sp_fft.fft2(rho1)
        rho2k = sp_fft.fft2(rho2)
        m1k = sp_fft.fft2(m1)
        m2k = sp_fft.fft2(m2)
elif os.path.exists(relaxed_file_rho1):
    data1 = np.load(relaxed_file_rho1)
    data2 = np.load(relaxed_file_rho2)
    rho_ref = np.ones((Ly, Lx), dtype=complex)
    if 'profile' in relaxed_file_rho1:
        rho1 = data1['rho_profile']
        time_array = data1['time_array']
        ## change the shape of rho2 from (N,) to (N,1)
        # 檢查大小是否相同
        if rho1.shape != rho_ref.flatten().shape:
            # 建立一個新的 x 軸 (時間陣列)，長度與 rho1 相同，範圍與原始 time_array 相同
            new_time_array = np.linspace(time_array[0], time_array[-1], len(rho_ref.flatten()))
            # 進行插值：以新的時間陣列來重新採樣 rho2
            rho1 = np.interp(new_time_array, time_array, rho1)
    else:
        rho1 = data1['rho1']
        print('unchanged')
        print(rho1.shape)
    if 'profile' in relaxed_file_rho2:
        rho2 = data2['rho_profile']
        time_array = data2['time_array']
        ## change the shape of rho2 from (N,) to (N,1)
        # 檢查大小是否相同
        if rho2.shape != rho_ref.flatten().shape:
            # 建立一個新的 x 軸 (時間陣列)，長度與 rho1 相同，範圍與原始 time_array 相同
            new_time_array = np.linspace(time_array[0], time_array[-1], len(rho_ref.flatten()))
            # 進行插值：以新的時間陣列來重新採樣 rho2
            rho2 = np.interp(new_time_array, time_array, rho2)
    else:
        rho2 = data2['rho1']
    # rho2 = np.roll(rho2, shift=Ly//4, axis=0)
    if 'profile' in relaxed_file_rho1:
        m1 = np.gradient(rho1, new_time_array, edge_order=2)/(Pe*(1-rho1))
        rho1 = rho1.reshape(-1,1)
        m1 = m1.reshape(-1,1)
    else:
        m1 = data1['m1']
    if 'profile' in relaxed_file_rho2:
        m2 = np.gradient(rho2, new_time_array, edge_order=2)/(Pe*(1-rho2))
        rho2 = rho2.reshape(-1,1)
        m2 = m2.reshape(-1,1)
    else:
        m2 = data2['m1']
    # m2 = np.roll(m2, shift=Ly//4, axis=0)
    rho1k = sp_fft.fft2(rho1)
    rho2k = sp_fft.fft2(rho2)
    m1k = sp_fft.fft2(m1)
    m2k = sp_fft.fft2(m2)
target_mass = rho_0#np.mean(rho2)
print(rho_0)
rho1 = rho1 - np.mean(rho1) + target_mass
rho2 = rho2 - np.mean(rho2) + target_mass
rho1[0, 0] += (np.sum(rho2) - np.sum(rho1))

######  Initial guess 
if previous_data == True:
    if os.path.exists(initial_guess):
        data = np.load(initial_guess)
        rho_old = data['rho']
        m_old = data['m']
        p_rho_old = data['p_rho']
        p_m_old = data['p_m']
        T_old = data['Tmax']
        Ncopy_old = data['Ncopy']
        Lx_old = data['Lx']
        Ly_old = data['Ly']

        # extract rho and theta from 0 to 0.9*T_old
        extract_frames = int(extract_ratio * Ncopy_old)
        rho_old = rho_old[:extract_frames,:,:]
        m_old = m_old[:extract_frames,:,:]
        p_rho_old = p_rho_old[:extract_frames,:,:]
        p_m_old = p_m_old[:extract_frames,:,:]
        # rho_old = rho_old[int(round((1-extract_ratio)*Ncopy_old)):,:,:]
        # m_old = m_old[int(round((1-extract_ratio)*Ncopy_old)):,:,:]
        # p_rho_old = p_rho_old[int(round((1-extract_ratio)*Ncopy_old)):,:,:]
        # p_m_old = p_m_old[int(round((1-extract_ratio)*Ncopy_old)):,:,:]
        # # --- 定義切分點 ---
        # # 前面 50% 的終點
        # idx_45 = int(round(0.4 * Ncopy_old))
        # # 後面 20% 的起點 (即從 0.8 開始)
        # idx_75 = int(round(0.8 * Ncopy_old))

        # # --- 使用 np.concatenate 將 0.0~0.5 與 0.8~1.0 的部分拼接 ---
        # rho_old = np.concatenate((rho_old[:idx_45, :, :], rho_old[idx_75:, :, :]), axis=0)
        # m_old = np.concatenate((m_old[:idx_45, :, :], m_old[idx_75:, :, :]), axis=0)
        # p_rho_old = np.concatenate((p_rho_old[:idx_45, :, :], p_rho_old[idx_75:, :, :]), axis=0)
        # p_m_old = np.concatenate((p_m_old[:idx_45, :, :], p_m_old[idx_75:, :, :]), axis=0)
        Ncopy_old = extract_frames
        T_old = T_old * extract_ratio

        N_pad = int(Ncopy * pad_ratio)  # 停留在初始狀態的步數
        N_zoom = Ncopy - N_pad          # 剩下的步數留給過渡路徑 (舊資料)

        import scipy.ndimage as ndimage

        zoom_factors = (N_zoom / Ncopy_old, Ly / Ly_old, Lx / Lx_old)
        rho_zoomed = ndimage.zoom(rho_old.real, zoom_factors, order=1).astype(complex)
        m_zoomed = ndimage.zoom(m_old.real, zoom_factors, order=1).astype(complex)
        p_rho_zoomed = ndimage.zoom(p_rho_old.real, zoom_factors, order=1).astype(complex)
        p_m_zoomed = ndimage.zoom(p_m_old.real, zoom_factors, order=1).astype(complex)

        # 4. 建立全新的完整陣列，並拼裝 Padding 與 Zoomed 資料
        rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
        m = np.zeros((Ncopy, Ly, Lx), dtype=complex)
        p_rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
        p_m = np.zeros((Ncopy, Ly, Lx), dtype=complex)

        if pad_early_time == True:
            # 🚀 填充 t 靠近 0 的 Padding (停留在初始穩態)
            rho[:N_pad, :, :] = rho1
            m[:N_pad, :, :] = m1
            # 物理關鍵：在初始穩態時系統是靜止的，不需要抵抗雜訊，所以動量絕對為 0
            p_rho[:N_pad, :, :] = 0.0  
            p_m[:N_pad, :, :] = 0.0    

            # 🚀 填充後半段的過渡路徑
            rho[N_pad:, :, :] = rho_zoomed
            m[N_pad:, :, :] = m_zoomed
            p_rho[N_pad:, :, :] = p_rho_zoomed
            p_m[N_pad:, :, :] = p_m_zoomed
            # rho[(Ncopy//2-20):(Ncopy//2+20), (Ly//8*3-10):(Ly//8*3+10), :] = 0.9
            # m[(Ncopy//2-20):(Ncopy//2+20), (Ly//8*3-10):(Ly//8*3+10), :] = 0.9
        else:
            rho[(Ncopy-N_pad):, :, :] = rho2
            m[(Ncopy-N_pad):, :, :] = m2
            p_rho[(Ncopy-N_pad):, :, :] = 0.0
            p_m[(Ncopy-N_pad):, :, :] = 0.0
            rho[:(Ncopy-N_pad), :, :] = rho_zoomed
            m[:(Ncopy-N_pad), :, :] = m_zoomed
            p_rho[:(Ncopy-N_pad), :, :] = p_rho_zoomed
            p_m[:(Ncopy-N_pad), :, :] = p_m_zoomed
        if path_reverse == True:
            # reverse rho in time
            rho = rho[::-1,:,:]
            m = m[::-1,:,:]
            p_rho = p_rho[::-1,:,:]
            p_m = p_m[::-1,:,:]
        rho[0,:,:]       = rho1
        rho[Ncopy-1,:,:] = rho2
        m[0,:,:]       = m1
        m[Ncopy-1,:,:] = m2
else:
    if spatial_asymmetry == True:
        amp = 0.4
        y_coords = np.arange(Ly)
        x_coords = np.arange(Lx)
        Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')
        asym_amp = 0.3 
        spatial_asymmetry = np.sin(2 * np.pi * Y / Ly + np.pi / 4)

        for j in range(1, Ncopy-1):
            tt = float(j) / Ncopy
            
            # 原本的對稱線性插值
            linear_rho = rho1 * (1 - tt) + tt * rho2
            linear_m = m1 * (1 - tt) + tt * m2
            
            # 加入在路徑中段 (tt=0.5) 最大的非對稱空間擾動
            bump = asym_amp * spatial_asymmetry * np.sin(np.pi * tt)
            
            rho[j,:,:] = linear_rho + bump
            m[j,:,:] = linear_m + bump
    else:
        # deterministically set the initial condition
        # amp = 0.4
        y_coords = np.arange(Ly)
        x_coords = np.arange(Lx)
        Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')

        # randomly set the initial condition
        noise_amp = 0.0  # noise amplitude
        np.random.seed(42 if Lx == 1 else None)

        for j in range(1,Ncopy-1):
            tt = float(j)/Ncopy
            linear_rho = rho1*(1-tt) + tt*rho2
            bump = noise_amp*np.random.normal(0, 1, size=(Ly,Lx))*np.sin(PI*tt)
            rho[j,:,:] = linear_rho+bump
            linear_m = m1*(1-tt) + tt*m2
            bump = noise_amp*np.random.normal(0, 1, size=(Ly,Lx))*np.sin(PI*tt)
            m[j,:,:] = linear_m+bump
        # from scipy.ndimage import shift

        # noise_amp = 0.0  # noise amplitude
        # np.random.seed(42 if Lx == 1 else None)

        # # --- 1. 計算背景密度與分離波峰 ---
        # # 假設你的 2-bump 分佈在上下兩半，且背景密度約為平均值
        # rho_00 = np.mean(rho1)
        # delta_rho = rho1 - rho_00  # 只提取「波峰」的波動部分

        # # 建立遮罩 (Mask) 將空間切成上下兩半 (假設波峰分別在 Ly/4 與 3Ly/4)
        # mask_top = np.zeros_like(rho1)
        # mask_top[:Ly//2, :] = 1.0
        # mask_bot = 1.0 - mask_top

        # delta_rho_top = delta_rho * mask_top
        # delta_rho_bot = delta_rho * mask_bot

        # m1_top = m1 * mask_top
        # m1_bot = m1 * mask_bot

        # # 決定最大平移距離：如果波峰在 Y=100 和 Y=300，要在 Y=200 合併，各需移動 Ly/4
        # max_shift = Ly / 4.0 

        # # --- 2. 構造平移合併的初始路徑 ---
        # for j in range(1, Ncopy-1):
        #     tt = float(j) / Ncopy
            
        #     # 計算當下這一步該平移多少像素
        #     current_shift = max_shift * tt
            
        #     # 利用 ndimage.shift 進行空間平移 (shift 參數為 [Y方向, X方向])
        #     # 上半部波峰往下 (+Y) 移，下半部波峰往上 (-Y) 移
        #     shifted_rho_top = shift(delta_rho_top, shift=(-current_shift, 0), mode='wrap')
        #     shifted_rho_bot = shift(delta_rho_bot, shift=(+current_shift, 0), mode='wrap')
        #     # shifted_rho_top = shift(delta_rho_top, shift=(current_shift, 0), mode='wrap')
        #     # shifted_rho_bot = shift(delta_rho_bot, shift=(-current_shift, 0), mode='wrap')
            
        #     # 組合出「平移合併中」的密度分佈
        #     rho_merged = rho_00 + shifted_rho_top + shifted_rho_bot
            
        #     # 關鍵：將「平移構造的狀態」與「真實的終點 rho2」進行線性混合
        #     # 這樣既能保持波峰靠近的拓樸特徵，又能確保最終完美抵達 rho2
        #     linear_rho = (1 - tt) * rho_merged + tt * rho2
            
        #     bump = noise_amp * np.random.normal(0, 1, size=(Ly, Lx)) * np.sin(np.pi * tt)
        #     rho[j, :, :] = linear_rho + bump
            
        #     # --- 同樣對動量場 m 做平移處理 ---
        #     shifted_m_top = shift(m1_top, shift=(-current_shift, 0), mode='wrap')
        #     shifted_m_bot = shift(m1_bot, shift=(+current_shift, 0), mode='wrap')
        #     # shifted_m_top = shift(m1_top, shift=(current_shift, 0), mode='wrap')
        #     # shifted_m_bot = shift(m1_bot, shift=(-current_shift, 0), mode='wrap')
        #     m_merged = shifted_m_top + shifted_m_bot
            
        #     linear_m = (1 - tt) * m_merged + tt * m2
        #     bump_m = noise_amp * np.random.normal(0, 1, size=(Ly, Lx)) * np.sin(np.pi * tt)
        #     m[j, :, :] = linear_m + bump_m
        
U_rho = rho + p_rho
U_m = m + p_m	
V_rho = rho - p_rho
V_m = m - p_m

if os.path.exists(resume_file):
    data = np.load(resume_file)
    rho = data['rho']
    m = data['m']
    p_rho = data['p_rho']
    p_m = data['p_m']
    iteration = data['iteration']
    Lx = data['Lx']
    Ly = data['Ly']
    h = data['h']
    Ncopy = data['Ncopy']
    Tmax = data['Tmax']
    Pe = data['Pe']
    # dtau = data['dtau']
    end_iterations = data['iterations']
    # plotStep = data['plotStep']
    start_iter = end_iterations + 1
else:
    start_iter = 0

###### Evolve Loop (GDA Algorithm 1: path-time upwind + full reaction) ######
start_time = time.time()
print("start_iter", start_iter)
U_rho_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
U_m_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
V_rho_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
V_m_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
L_log = []
code_start_note('active_modelB_1_5D_updated.py')
send_telegram(f"conditions: Ly,Lx,Ncopy = {Ly,Lx,Ncopy}, h = {h}, rho_0 = {rho_0}, Pe = {Pe}, dtau = {dtau}, Tmax = {Tmax}")
import datetime
max_diff_rho_min = float('inf')
max_diff_rho_min_step = 0
prev_H_std = float('inf')
tolerance = config['tolerance']
stable_steps_count = 0
required_steps = config['required_steps']      
with open(f"KHcheckpoints/instanton_Pe{int(Pe)}_{rho_0}_{direction}/Ly{Ly}_N{Ncopy}_Tmax{Tmax}_h{h}.txt", 'w', encoding='utf-8') as f:
    f.write(f"staring at {datetime.datetime.now()}\n")
    f.write(f"config file name: {args.config}\n")
    f.write(f"Ly = {Ly}, Lx = {Lx}, N_t = {Ncopy}, h = {h}, Pe = {Pe}, dtau = {dtau}, Tmax = {Tmax}\n")
    i = start_iter
    if 'end_time' in config:
        end_time = config['end_time']
    else:
        end_time = None
    while i >= 0:
        # ================= UNIFIED UPDATE (CROSS-COUPLED) =================
        # 1. 在當前狀態 (k步) 一次算好所有的物理變分導數
        dH_dprho, dH_dpm, dH_drho_fluct, dH_dm = compute_kh_derivatives(Pe, rho, m, p_rho, p_m)

        reaction_U_rho = dH_drho_fluct - dH_dprho
        reaction_V_rho = dH_drho_fluct + dH_dprho
        reaction_U_m   = dH_dm - dH_dpm
        reaction_V_m   = dH_dm + dH_dpm

        # 2. 空間 FFT2 (取得頻域狀態)
        U_rho_F = sp_fft.fft2(rho + p_rho, axes=(1, 2))
        V_rho_F = sp_fft.fft2(rho - p_rho, axes=(1, 2))
        U_m_F   = sp_fft.fft2(m + p_m, axes=(1, 2))
        V_m_F   = sp_fft.fft2(m - p_m, axes=(1, 2))

        react_U_rho_F = sp_fft.fft2(reaction_U_rho, axes=(1, 2))
        react_V_rho_F = sp_fft.fft2(reaction_V_rho, axes=(1, 2))
        react_U_m_F   = sp_fft.fft2(reaction_U_m, axes=(1, 2))
        react_V_m_F   = sp_fft.fft2(reaction_V_m, axes=(1, 2))

        # 3. 【核心數學修正】：剝離線性擴散項，萃取純非線性項 (Non-Linear parts)
        # 反應項原本內含了擴散效應(lap)，我們將其扣除，交給左側隱式矩陣嚴格處理
        NL_U_rho_F = react_U_rho_F - k2_2d * V_rho_F
        NL_V_rho_F = react_V_rho_F + k2_2d * U_rho_F
        NL_U_m_F   = react_U_m_F - k2_2d * V_m_F
        NL_V_m_F   = react_V_m_F + k2_2d * U_m_F

        # 4. 構造右側向量，補償隱式矩陣中的人工穩定項
        stab_compensation_V_rho = dtau * gamma_rho * 2.0 * k2_2d * V_rho_F
        stab_compensation_U_rho = dtau * gamma_rho * 2.0 * k2_2d * U_rho_F
        
        stab_compensation_V_m   = dtau * gamma_m   * 2.0 * k2_2d * V_m_F
        stab_compensation_U_m   = dtau * gamma_m   * 2.0 * k2_2d * U_m_F

        RHS_V_rho = V_rho_F + dtau * NL_V_rho_F + stab_compensation_V_rho
        RHS_U_rho = U_rho_F + dtau * NL_U_rho_F + stab_compensation_U_rho
        RHS_V_m   = V_m_F   + dtau * NL_V_m_F   + stab_compensation_V_m
        RHS_U_m   = U_m_F   + dtau * NL_U_m_F   + stab_compensation_U_m

        # # 4. 構造右側向量 (RHS) = 舊狀態 + dtau * 純非線性項
        # RHS_V_rho = V_rho_F + dtau * NL_V_rho_F
        # RHS_U_rho = U_rho_F + dtau * NL_U_rho_F
        # RHS_V_m   = V_m_F + dtau * NL_V_m_F
        # RHS_U_m   = U_m_F + dtau * NL_U_m_F

        # 5. 強制施加邊界條件 (此時對應的左側矩陣列已被設為對角 1.0)
        # V 的邊界在 t=0，U 的邊界在 t=Tmax
        RHS_V_rho[0, :, :] = -U_rho_F[0, :, :] + 2.0 * rho1k
        RHS_U_rho[-1, :, :] = -V_rho_F[-1, :, :] + 2.0 * rho2k
        RHS_V_m[0, :, :] = -U_m_F[0, :, :] + 2.0 * m1k
        RHS_U_m[-1, :, :] = -V_m_F[-1, :, :] + 2.0 * m2k

        # 展平為 (Ncopy, Ly*Lx) 以利迴圈求解
        RHS_V_rho_flat = RHS_V_rho.reshape(Ncopy, -1)
        RHS_U_rho_flat = RHS_U_rho.reshape(Ncopy, -1)
        RHS_V_m_flat   = RHS_V_m.reshape(Ncopy, -1)
        RHS_U_m_flat   = RHS_U_m.reshape(Ncopy, -1)

        V_rho_new_flat = np.zeros_like(RHS_V_rho_flat)
        U_rho_new_flat = np.zeros_like(RHS_U_rho_flat)
        V_m_new_flat   = np.zeros_like(RHS_V_m_flat)
        U_m_new_flat   = np.zeros_like(RHS_U_m_flat)

        # 6. 依賴預先算好的 LU 分解，極速求解聯立區塊矩陣
        for col in range(Ly):
            # 將 V 和 U 的 RHS 上下串聯成 2N 長度的向量
            rhs_rho_col = np.concatenate((RHS_V_rho_flat[:, col], RHS_U_rho_flat[:, col]))
            sol_rho = LU_solvers_rho[col].solve(rhs_rho_col)
            # 切割出算好的 V 與 U
            V_rho_new_flat[:, col] = sol_rho[:Ncopy]
            U_rho_new_flat[:, col] = sol_rho[Ncopy:]

            rhs_m_col = np.concatenate((RHS_V_m_flat[:, col], RHS_U_m_flat[:, col]))
            sol_m = LU_solvers[col].solve(rhs_m_col)
            V_m_new_flat[:, col] = sol_m[:Ncopy]
            U_m_new_flat[:, col] = sol_m[Ncopy:]

        # 7. 回復形狀並施加高頻平滑濾波
        U_rho_F[:] = U_rho_new_flat.reshape(Ncopy, Ly, Lx) * smooth_filter
        V_rho_F[:] = V_rho_new_flat.reshape(Ncopy, Ly, Lx) * smooth_filter
        U_m_F[:]   = U_m_new_flat.reshape(Ncopy, Ly, Lx) * smooth_filter
        V_m_F[:]   = V_m_new_flat.reshape(Ncopy, Ly, Lx) * smooth_filter

        # 8. IFFT 轉回實數空間
        U_rho[:] = sp_fft.ifft2(U_rho_F, axes=(1, 2)).real
        V_rho[:] = sp_fft.ifft2(V_rho_F, axes=(1, 2)).real
        U_m[:]   = sp_fft.ifft2(U_m_F, axes=(1, 2)).real
        V_m[:]   = sp_fft.ifft2(V_m_F, axes=(1, 2)).real

        # 9. 重建物理量並施加全域限制
        rho   = 0.5 * (U_rho + V_rho)
        p_rho = 0.5 * (U_rho - V_rho)
        m     = 0.5 * (U_m + V_m)
        p_m   = 0.5 * (U_m - V_m)

        # 質量守恆修正
        rho_mean_y = np.mean(rho, axis=1, keepdims=True)
        rho = rho - rho_mean_y + rho_0
        p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
        p_rho = p_rho - p_rho_mean_y

        # 固定物理邊界狀態
        p_rho[0] = 0.0 + 0j
        p_m[0] = 0.0 + 0j
        p_rho[Ncopy-1] = 0.0 + 0j
        p_m[Ncopy-1] = 0.0 + 0j
        rho[0] = rho1
        m[0] = m1
        rho[-1] = rho2
        m[-1] = m2
        
        # 覆寫回 U, V 確保後續迴圈的一致性
        U_rho[:] = rho + p_rho
        U_m[:]   = m + p_m
        V_rho[:] = rho - p_rho
        V_m[:]   = m - p_m
        # U_rho[:] = rho + p_rho
        # U_m[:] = m + p_m
        # V_rho[:] = rho - p_rho
        # V_m[:] = m - p_m
        # # ================= UPDATE U =================
        # dH_dprho, dH_dpm, dH_drho_fluct, dH_dm = compute_kh_derivatives(Pe, rho, m, p_rho, p_m)
        # reaction_U_rho = dH_drho_fluct - dH_dprho
        # reaction_U_m   = dH_dm - dH_dpm

        # # 2. 空間 FFT2
        # U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
        # U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
        # V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
        # V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))
        # reaction_U_rho_Fourier[:] = sp_fft.fft2(reaction_U_rho, axes=(1, 2))
        # reaction_U_m_Fourier[:] = sp_fft.fft2(reaction_U_m, axes=(1, 2))

        # RHS_U_rho_Fourier = U_rho_Fourier + dtau * reaction_U_rho_Fourier
        # RHS_U_rho_Fourier[Ncopy-1, :, :] = -V_rho_Fourier[Ncopy-1, :, :] + 2.0 * rho2k
        # RHS_U_m_Fourier = U_m_Fourier + dtau * reaction_U_m_Fourier
        # RHS_U_m_Fourier[Ncopy-1, :, :] = -V_m_Fourier[Ncopy-1, :, :] + 2.0 * m2k
        # RHS_U_rho_flat = RHS_U_rho_Fourier.reshape(Ncopy, -1)
        # RHS_U_m_flat = RHS_U_m_Fourier.reshape(Ncopy, -1)
        # U_rho_Fourier_flat = U_rho_Fourier.reshape(Ncopy, -1)
        # U_m_Fourier_flat = U_m_Fourier.reshape(Ncopy, -1)
        # U_rho_new_flat = np.zeros_like(RHS_U_rho_flat)
        # U_m_new_flat = np.zeros_like(RHS_U_m_flat)
        # for col in range(Ly):
        #     stab_term_rho = gamma_rho * (2.0 * k2_flat[col]) * U_rho_Fourier_flat[:, col]
        #     RHS_col = RHS_U_rho_flat[:, col] + dtau * stab_term_rho
        #     RHS_col[-1] = RHS_U_rho_flat[-1, col]
        #     U_rho_new_flat[:, col] = solve_banded((0, 2), A_banded_rho[col], RHS_col)
        #     stab_term_m = gamma_m * (2.0 * k2_flat[col]) * U_m_Fourier_flat[:, col]
        #     RHS_col = RHS_U_m_flat[:, col] + dtau * stab_term_m
        #     RHS_col[-1] = RHS_U_m_flat[-1, col]
        #     U_m_new_flat[:, col] = solve_banded((0, 2), A_banded_m[col], RHS_col)
        # U_rho_Fourier[:] = U_rho_new_flat.reshape(Ncopy, Ly, Lx)* smooth_filter
        # U_m_Fourier[:] = U_m_new_flat.reshape(Ncopy, Ly, Lx)* smooth_filter

        # U_rho[:] = sp_fft.ifft2(U_rho_Fourier, axes=(1, 2)).real
        # U_m[:] = sp_fft.ifft2(U_m_Fourier, axes=(1, 2)).real
        # rho   = 0.5 * (U_rho + V_rho)
        # p_rho = 0.5 * (U_rho - V_rho)
        # m     = 0.5 * (U_m + V_m)
        # p_m   = 0.5 * (U_m - V_m)
        # # Each time make sure rho slice mass is conserved
        # rho_mean_y = np.mean(rho, axis=1, keepdims=True)
        # rho = rho - rho_mean_y + rho_0
        # p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
        # p_rho = p_rho - p_rho_mean_y
        # rho[0] = rho1
        # m[0] = m1
        # rho[Ncopy-1] = rho2
        # m[Ncopy-1] = m2
        # # p_rho[0] = 0.0 + 0j
        # # p_m[0] = 0.0 + 0j
        # # p_rho[Ncopy-1] = 0.0 + 0j
        # # p_m[Ncopy-1] = 0.0 + 0j
        # # p_rho[0] = p_rho[1]
        # # p_m[0] = p_m[1]
        # # p_rho[Ncopy-1] = p_rho[Ncopy-2]
        # # p_m[Ncopy-1] = p_m[Ncopy-2]
        # U_rho[:] = rho + p_rho
        # U_m[:] = m + p_m
        # V_rho[:] = rho - p_rho
        # V_m[:] = m - p_m
        # # ================= UPDATE V =================
        # dH_dprho, dH_dpm, dH_drho_fluct, dH_dm = compute_kh_derivatives(Pe, rho, m, p_rho, p_m)

        # reaction_V_rho = dH_drho_fluct + dH_dprho
        # reaction_V_m   = dH_dm + dH_dpm
        # reaction_V_rho_Fourier[:] = sp_fft.fft2(reaction_V_rho, axes=(1, 2))
        # reaction_V_m_Fourier[:] = sp_fft.fft2(reaction_V_m, axes=(1, 2))
        # U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
        # U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
        # V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
        # V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))

        # RHS_V_rho_Fourier = V_rho_Fourier + dtau * reaction_V_rho_Fourier
        # RHS_V_rho_Fourier[0, :, :] = -U_rho_Fourier[0, :, :] + 2.0 * rho1k
        # RHS_V_m_Fourier = V_m_Fourier + dtau * reaction_V_m_Fourier
        # RHS_V_m_Fourier[0, :, :] = -U_m_Fourier[0, :, :] + 2.0 * m1k
        

        # RHS_V_rho_flat = RHS_V_rho_Fourier.reshape(Ncopy, -1)
        # RHS_V_m_flat = RHS_V_m_Fourier.reshape(Ncopy, -1)
        # V_rho_Fourier_flat = V_rho_Fourier.reshape(Ncopy, -1)
        # V_m_Fourier_flat = V_m_Fourier.reshape(Ncopy, -1)
        # V_rho_new_flat = np.zeros_like(RHS_V_rho_flat)
        # V_m_new_flat = np.zeros_like(RHS_V_m_flat)
        # for col in range(Ly):
        #     stab_term_rho = gamma_rho * (2.0 * k2_flat[col]) * V_rho_Fourier_flat[:, col]
        #     RHS_col = RHS_V_rho_flat[:, col] + dtau * stab_term_rho
        #     RHS_col[0] = RHS_V_rho_flat[0, col]
        #     V_rho_new_flat[:, col] = solve_banded((2, 0), B_banded_rho[col], RHS_col)
        #     stab_term_m = gamma_m * (2.0 * k2_flat[col]) * V_m_Fourier_flat[:, col]
        #     RHS_col = RHS_V_m_flat[:, col] + dtau * stab_term_m
        #     RHS_col[0] = RHS_V_m_flat[0, col]
        #     V_m_new_flat[:, col] = solve_banded((2, 0), B_banded_m[col], RHS_col)
        # V_rho_Fourier[:] = V_rho_new_flat.reshape(Ncopy, Ly, Lx)* smooth_filter
        # V_m_Fourier[:] = V_m_new_flat.reshape(Ncopy, Ly, Lx)* smooth_filter
        # V_rho[:] = sp_fft.ifft2(V_rho_Fourier, axes=(1, 2)).real
        # V_m[:] = sp_fft.ifft2(V_m_Fourier, axes=(1, 2)).real
        # rho   = 0.5 * (U_rho + V_rho)
        # p_rho = 0.5 * (U_rho - V_rho)
        # m     = 0.5 * (U_m + V_m)
        # p_m   = 0.5 * (U_m - V_m)
        # # Each time make sure rho slice mass is conserved
        # rho_mean_y = np.mean(rho, axis=1, keepdims=True)
        # rho = rho - rho_mean_y + rho_0
        # p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
        # p_rho = p_rho - p_rho_mean_y
        # rho[0] = rho1
        # m[0] = m1
        # rho[Ncopy-1] = rho2
        # m[Ncopy-1] = m2
        # # p_rho[0] = 0.0 + 0j
        # # p_m[0] = 0.0 + 0j
        # # p_rho[Ncopy-1] = 0.0 + 0j
        # # p_m[Ncopy-1] = 0.0 + 0j
        # # p_rho[0] = p_rho[1]
        # # p_m[0] = p_m[1]
        # # p_rho[Ncopy-1] = p_rho[Ncopy-2]
        # # p_m[Ncopy-1] = p_m[Ncopy-2]
        # U_rho[:] = rho + p_rho
        # U_m[:] = m + p_m
        # V_rho[:] = rho - p_rho
        # V_m[:] = m - p_m
        rho_1d = rho.reshape(Ncopy, -1)
        m_1d = m.reshape(Ncopy, -1)
        pr_1d = p_rho.reshape(Ncopy, -1)
        pm_1d = p_m.reshape(Ncopy, -1)
        Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
        if i > start_iter:
            # 指標一：數值穩定度 (路徑是否不再移動)
            max_diff_rho = np.max(np.abs(rho - old_rho_for_check))
            max_diff_m = np.max(np.abs(m - old_m_for_check))
            max_diff_pr = np.max(np.abs(p_rho - old_pr_for_check))
            max_diff_pm = np.max(np.abs(p_m - old_pm_for_check))
            # 指標二：物理精確度 (Hamiltonian 是否平坦)	
            # 1. 取得壓平的 rho 和 theta 來算整條路徑的 H
            rho_1d_check = rho.reshape(Ncopy, -1)
            m_1d_check = m.reshape(Ncopy, -1)
            pr_1d_check = p_rho.reshape(Ncopy, -1)
            pm_1d_check = p_m.reshape(Ncopy, -1)

            H_path = Hamiltonian_KH_1D(Pe, rho_1d_check, m_1d_check, pr_1d_check, pm_1d_check).real

            delta_H = max(H_path[2:-10]) - min(H_path[2:-10])
            if max_diff_rho < tolerance:
                stable_steps_count += 1
            else:
                stable_steps_count = 0
            if stable_steps_count >= required_steps:
                print(f"delta_H 已經連續 {required_steps} 步變化小於 {tolerance}，達成收斂條件！")
                np.savez_compressed(f'KHcheckpoints/instanton_Pe{int(Pe)}_{rho_0}_{direction}/Ly{Ly}_N{Ncopy}_Tmax{Tmax}_h{h}.npz', rho=rho, m=m, p_rho=p_rho, p_m=p_m, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, Pe=Pe, dtau=dtau, iterations=i, plotStep=plotStep)
                f.write(f"\n✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！")
                f.write(f"最大數值誤差 dRho: {max_diff_rho:.2e} | 最大數值誤差 dM: {max_diff_m:.2e} | 物理守恆 H 標準差: {delta_H:.2e}")
                send_telegram(f"✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！\n最大數值誤差 dRho: {max_diff_rho:.2e} | 最大數值誤差 dM: {max_diff_m:.2e} | 物理守恆 H 標準差: {delta_H:.2e}")
                code_finish_note('active_modelB_1_5D_updated.py')
                break
                
            prev_delta_H = delta_H
            Lag = Lagrangian_KH_1D(Pe, ds, rho_1d_check, m_1d_check, pr_1d_check, pm_1d_check).real
            L_log.append(Lag)
            if len(L_log) > 50:  # 只要保留最近 50 個點就夠偵測了
                L_log.pop(0)     # 刪除最舊的一個
            if i % 100 == 0 and i > 400:
                if count_sign_flips(L_log, window=20):
                    f.write(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!\n")
                    f.write("建議: 降低 dtau 或檢查 N_x 解析度。\n")
                    send_telegram(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!\n建議: 降低 dtau 或檢查 N_x 解析度。")
                    code_finish_note('active_modelB_1_5D_updated.py')
                    break
            # if delta_H become stable for 300 steps, break
            if max_diff_rho < max_diff_rho_min:
                max_diff_rho_min = max_diff_rho
                max_diff_rho_min_step = i
            
        # 紀錄當前狀態，留給下一步比對
        old_rho_for_check = rho.copy()
        old_m_for_check = m.copy()
        old_pr_for_check = p_rho.copy()
        old_pm_for_check = p_m.copy()
        ##################################################
        '''------------ THIRD: PLOT DATA ---------'''
        ##################################################	
            
        if( i%plotStep == 0):
            print(f"plotting at step {i}")
            if i > start_iter:
                H_path = Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real*h
                delta_H = max(H_path[2:-10]) - min(H_path[2:-10])
                f.write(f"max_diff_rho, delta_H: {max_diff_rho}, {delta_H}\n")
                print(f"max_diff_rho, delta_H: {max_diff_rho}, {delta_H}")
            # Flatten space to (Ncopy, Ly*Lx) for Lagrangian/Hamiltonian and plots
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
            V_phys, V_path = V_phys_and_V_path(Pe, ds, rho, m)
            actionS = dnu* np.sum(Lag)*h
            
            
            fig.suptitle(r'$N_t=$'+str(int(Ncopy))+r', $N_x=$'+str(Ly)+', h='+str(h)+r', $\Delta \tau=$'+str("%.1e"%dtau)+r', $Pe=$'+str(Pe) +'\n'+r'$T_\mathrm{max}=$'+str("%.3f"%Tmax)+r', $S=$'+str("%.10f"%(actionS))+r', $\tau=$ '+ str(i*dtau), fontsize=20)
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
            ax0.set_ylim(0.545,0.555)
            # ax0.legend(loc='best', fontsize=12)
            ## colorbar
            cbar1 = fig.colorbar(im1, ax=ax0, shrink=0.8)
            cbar1.set_label(r'$t$', fontsize=20)

            ### PLOT rho
            mid_x = Lx // 2
            rho_slice = rho[:, :, mid_x].real.T
            t_edges = np.linspace(0, 1, Ncopy + 1)
            y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
            im = ax1.pcolormesh(t_edges, y_edges, rho_slice, 
                            cmap='jet', 
                            shading='flat',
                            vmin=0.4, vmax=0.96)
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
            t_edges = np.linspace(0, 1, Ncopy + 1)
            y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
            im2 = ax2.pcolormesh(t_edges, y_edges, m_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-0.15, vmax=0.15)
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
                                vmin=-0.005, vmax=0.005)
            cbar3 = fig.colorbar(im3, ax=ax3, shrink=0.8)
            cbar3.set_label(r'$p_\rho(x_{mid}, y, t)$', fontsize=20)
            ax3.tick_params(axis='both', which='major', labelsize=15)
            ax3.set_yticks([0, Ly-1])
            ax3.set_xticks([0, 0.1, 0.4, 0.6, 0.8, 1.0])
            ax3.set_xlabel('Time/Tmax', fontsize=20)
            ax3.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

            ### PLOT p_m
            p_m_slice = p_m[:, :, mid_x].real.T
            im4 = ax4.pcolormesh(t_edges, y_edges, p_m_slice, 
                                cmap='bwr', 
                                shading='flat',
                                vmin=-0.001, vmax=0.001)
            cbar4 = fig.colorbar(im4, ax=ax4, shrink=0.8)
            cbar4.set_label(r'$p_m(x_{mid}, y, t)$', fontsize=20)
            ax4.tick_params(axis='both', which='major', labelsize=15)
            ax4.set_yticks([0, Ly-1])
            ax4.set_xlabel('Time/Tmax', fontsize=20)
            ax4.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

            ### PLOT Lagrangian and Hamiltonian
            ax5.set_aspect('auto')
            ax5.plot(np.linspace(0,1,Ncopy), Lag*h, label=r'$L$', color='black'  ) 
            ax5.plot(np.linspace(0,1,Ncopy), Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real*h, label='H', color='blue' , linestyle='-') 
            ax5.plot(np.linspace(0,1,Ncopy), V_phys, label='V_phys', color='red' , linestyle='-') 
            ax5.plot(np.linspace(0,1,Ncopy), np.zeros_like(V_path), color='gray' , linestyle='--') 
            ax5.grid(True, linestyle='-', alpha=1.0)
            # plt.legend(loc='lower right', fontsize=14)
            ax5.tick_params(axis='both', which='major', labelsize=15)
            ax5.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
            ax5.set_ylabel(r'$L$', fontsize=20)
            ax5.set_xlim(0,1)
            ax5.set_ylim(-0.0001, 0.0001)
            if i > start_iter:
                Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
                f.write(f'Lag max, min: {Lag.max()*h}, {Lag.min()*h}\n')
                f.write(f'actionS: {actionS}\n')
                print(f'Lag max, min: {Lag.max()*h}, {Lag.min()*h}')
                print(f'actionS: {actionS}')
            plt.savefig('upward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            np.savez_compressed(f'KHcheckpoints/Ly{Ly}_N{Ncopy}_Tmax{Tmax}_h{h}.npz', rho=rho, m=m, p_rho=p_rho, p_m=p_m, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, Pe=Pe, dtau=dtau, iterations=i, plotStep=plotStep)
            f.write(f"Time taken: {time.time() - start_time} seconds, iteration {i}\n")
            f.write("--------------------------------"+"\n")
            plt.clf()
            plt.close()
        i += 1
    f.write(f"finished at {datetime.datetime.now()}\n")
send_telegram("Maximum iteration reached!")
code_finish_note('active_modelB_1_5D_updated.py')