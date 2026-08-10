import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy import fft as sp_fft
from scipy.linalg import solve_banded
import numba as nb
from numba import njit, prange
import requests
start_time = time.time()
PI = math.pi
##############################
""" DEFINE FUNCTIONS """
###############################
############# 2D SPARSE SOLVER SETUP ##########

@njit(fastmath=True)
def update_U_batch(A_banded, RHS_base, U_old, stab_vec, out):
    Ncopy = RHS_base.shape[0]
    Ly = RHS_base.shape[1]
    
    # prange 啟動多核心平行處理所有的 col
    for col in prange(Ly):
        stab_factor = stab_vec[col]
        
        # 反向代入：從最後一個時間點 (Ncopy-1) 算回 0
        for i in range(Ncopy - 1, -1, -1):
            # 1. 組合 RHS (最後一點是邊界條件，不加穩定項)
            if i == Ncopy - 1:
                val = RHS_base[i, col]
            else:
                val = RHS_base[i, col] + stab_factor * U_old[i, col]
            
            # 2. 減去已經算出的未來時間點 (Upper diagonals)
            if i + 1 < Ncopy:
                val -= A_banded[col, 1, i + 1] * out[i + 1, col]
            if i + 2 < Ncopy:
                val -= A_banded[col, 0, i + 2] * out[i + 2, col]
            
            # 3. 除以主對角線
            out[i, col] = val / A_banded[col, 2, i]

@njit(fastmath=True)
def update_V_batch(B_banded, RHS_base, V_old, k2_flat, dtau_gamma_2, out):
    """ V 變數：純下三角矩陣 (正向代入 Forward Substitution) """
    Ncopy = RHS_base.shape[0]
    Ly = RHS_base.shape[1]
    
    for col in prange(Ly):
        stab_factor = dtau_gamma_2 * k2_flat[col]
        
        # 正向代入：從時間點 0 算到 Ncopy-1
        for i in range(Ncopy):
            # 1. 組合 RHS (第 0 點是邊界條件，不加穩定項)
            if i == 0:
                val = RHS_base[i, col]
            else:
                val = RHS_base[i, col] + stab_factor * V_old[i, col]
            
            # 2. 減去已經算出的過去時間點 (Lower diagonals)
            if i - 1 >= 0:
                val -= B_banded[col, 1, i - 1] * out[i - 1, col]
            if i - 2 >= 0:
                val -= B_banded[col, 2, i - 2] * out[i - 2, col]
            
            # 3. 除以主對角線
            out[i, col] = val / B_banded[col, 0, i]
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
        # print(f"status: {response.status_code}")
        # print(response.json())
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
        # print(f"status: {response.status_code}")
        # print(response.json())
    except Exception as e:
        print(e)

################################
""" Start MAM """
##############################

Lx = 1
Ly = 450
h  = 0.05
Ncopy = 400
Tmax = 500.

s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
# aa = 2.   #noise amplitude
Pe = 6.0   # TODO: pick your Péclet-like parameter (must match KH paper's convention)


upward = True # choose if path from -1 to +1 (upward), or the opposite
previous_data = True
path_reverse = False
boundary_reverse = False
threshold = 1000

rho_0 = 0.55
dtau = 0.1
extract_ratio = 1.0
pad_ratio = 0.0
pad_early_time = True

iterations = 80000
plotStep   = 1000
# old_ref_peak_idx_1 = 640
# old_ref_peak_idx_2 = 1480
ref_peak_idx_1 = 102
ref_peak_idx_2 = 192
# ref_peak_idx_3 = 420
def _top1_peak_indices_from_lagrangian(lag_arr, ref_peak_idx_1=None):
    """
    輸入: lag_arr (shape: [Ncopy,], e.g. Lagrangian_KH_1D(...).real)
    輸出:
      peak1: 第一高點
      peak2: 第二高點（嚴格在第一高點之後）
      lag:   原始實數訊號
    """
    lag = np.asarray(lag_arr).real
    Nt = lag.shape[0]
    # 至少需要 interior 點
    if Nt < 3:
        idx = 0
        return idx, idx, lag
    # --- 第一峰 ---
    if ref_peak_idx_1 is not None:
        s1 = max(1, int(ref_peak_idx_1 // 2))
        e1 = min(Nt - 1, int(ref_peak_idx_1 * 2))
        if e1 <= s1:
            s1, e1 = 1, Nt - 1
        seg1 = lag[s1:e1]   # end-exclusive, 已避開 Nt-1
        peak1 = int(np.argmax(seg1) + s1) if seg1.size > 0 else int(np.argmax(lag[1:-1]) + 1)
    else:
        # 前半段找第一峰
        peak1 = int(np.argmax(lag[1:Nt//2]) + 1)
    return peak1, lag
def _top2_peak_indices_from_lagrangian(lag_arr, ref_peak_idx_1=None, ref_peak_idx_2=None):
    """
    輸入: lag_arr (shape: [Ncopy,], e.g. Lagrangian_KH_1D(...).real)
    輸出:
      peak1: 第一高點
      peak2: 第二高點（嚴格在第一高點之後）
      lag:   原始實數訊號
    """
    lag = np.asarray(lag_arr).real
    Nt = lag.shape[0]
    # 至少需要 interior 點
    if Nt < 3:
        idx = 0
        return idx, idx, lag
    # --- 第一峰 ---
    if ref_peak_idx_1 is not None:
        s1 = max(1, int(ref_peak_idx_1 // 2))
        e1 = min(Nt - 1, int(ref_peak_idx_1 * 2))
        if e1 <= s1:
            s1, e1 = 1, Nt - 1
        seg1 = lag[s1:e1]   # end-exclusive, 已避開 Nt-1
        peak1 = int(np.argmax(seg1) + s1) if seg1.size > 0 else int(np.argmax(lag[1:-1]) + 1)
    else:
        # 前半段找第一峰
        peak1 = int(np.argmax(lag[1:Nt//2]) + 1)
    # --- 第二峰（嚴格在第一峰之後）---
    # 若有 ref_peak_idx_2，維持你原本「在 ref2 附近找」的策略，但要保證 > peak1
    if ref_peak_idx_2 is not None:
        s2 = max(peak1 + 1, max(1, int(ref_peak_idx_2 - 10)))
        e2 = min(Nt - 1, int(ref_peak_idx_2 + 10))  # 不含 Nt-1
    else:
        # 嚴格在第一峰之後，直到 Nt-2
        s2 = min(peak1 + 50, Nt - 2)
        e2 = Nt - 1
    seg2 = lag[s2:e2]
    if seg2.size > 0:
        peak2 = int(np.argmax(seg2) + s2)
    else:
        # 保底
        peak2 = Nt - 2
        if peak2 <= peak1:
            peak2 = peak1
    return peak1, peak2, lag
# theoreticla spinodal points
high =3/4+1/4*np.sqrt(1-16/Pe**2)
low =3/4-1/4*np.sqrt(1-16/Pe**2)
print('theoretical spinodal points: high =', high, 'low =', low)
r = dtau/dnu
resume_file = "KHcheckpoints/checkpoint.npz"
relaxed_file = 'KHcheckpoints/relaxed.npz'
initial_guess = 'KHcheckpoints/instanton_Pe6_0.55_evaporation/checkpoint1_4_11.npz'
relaxed_file_rho1 = 'KHcheckpoints/relaxation_Pe6_0.55/relaxed_states_Pe6.0_37.npz'
relaxed_file_rho2 = 'KHcheckpoints/relaxation_Pe6_0.55/relaxed_states_Pe6.0_36.npz'
print('conditions: Ly,Lx,Ncopy =', Ly,Lx,Ncopy, 'h =', h, 'Pe =', Pe, 'dtau =', dtau, 'iterations =', iterations, 'Tmax =', Tmax)
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
gamma = 1.5   # 與 modified 相同，壓制高頻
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
A_banded = np.zeros((Ly, 3, Ncopy))
B_banded = np.zeros((Ly, 3, Ncopy))

print('r =', r)
for col in range(Ly):
    stab_vec = dtau * gamma * (2.0 * k2_flat)
    # A: second order + stab on diagonal
    A_banded[col, 2, :] = 1. + 3*r/2. + stab_vec[col]
    A_banded[col, 2, Ncopy-2] = 1. + r + stab_vec[col]
    A_banded[col, 2, Ncopy-1] = 1. 

    # 2. First upper diagonal
    A_banded[col, 1, 1:] = -2*r
    A_banded[col, 1, Ncopy-1] = -r

    # 3. Second upper diagonal
    A_banded[col, 0, 2:] = r/2.

    # ================= B 矩陣 (Lower Triangular) =================
    # scipy 規定下三角帶狀矩陣：row 0 是主對角線，row 1 是一階下方，row 2 是二階下方

    # 1. Main diagonal
    B_banded[col, 0, :] = 1. + 3*r/2. + stab_vec[col]
    B_banded[col, 0, 1] = 1. + r + stab_vec[col]
    B_banded[col, 0, 0] = 1.0  

    # 2. First lower diagonal
    B_banded[col, 1, :-1] = -2*r
    B_banded[col, 1, 0] = -r

    # 3. Second lower diagonal
    B_banded[col, 2, :-2] = r/2.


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

# ==========================================
# [新增] 預先放鬆 (Pre-relaxation) 區塊
# 目的：讓銳利的初始猜測自然擴散成真實的物理穩態
# ==========================================
print("Relaxing Initial and Final states to exact Model B equilibria...")
dt_relax = 0.001  # 對於你設定的 h=0.3, D=0.002，這個步長非常安全
relax_steps = 20000	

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
    print("loading relaxed states from", relaxed_file_rho1, "and", relaxed_file_rho2)
    data1 = np.load(relaxed_file_rho1)
    data2 = np.load(relaxed_file_rho2)
    rho1 = data1['rho1']
    rho2 = data2['rho1']
    rho2 = np.roll(rho2, shift=Ly//8, axis=0)
    m1 = data1['m1']
    m2 = data2['m1']
    m2 = np.roll(m2, shift=Ly//8, axis=0)
    rho1k = sp_fft.fft2(rho1)
    rho2k = sp_fft.fft2(rho2)
    m1k = sp_fft.fft2(m1)
    m2k = sp_fft.fft2(m2)
target_mass = np.mean(rho2)
rho1 = rho1 - np.mean(rho1) + target_mass
rho1[0, 0] += (np.sum(rho2) - np.sum(rho1))
print("mass of rho1", np.sum(rho1))
print("mass of rho2", np.sum(rho2))
print("mass of m1", np.sum(m1))
print("mass of m2", np.sum(m2))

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
        # rho_old = rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        # m_old = m_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        # p_rho_old = p_rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        # p_m_old = p_m_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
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
        print("rho shape", rho.shape)
        print("m shape", m.shape)
        print("p_rho shape", p_rho.shape)
        print("p_m shape", p_m.shape)
else:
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
        linear_rho = rho1*(1-tt) + tt*rho2
        rho[j,:,:] = linear_rho
        linear_m = m1*(1-tt) + tt*m2
        m[j,:,:] = linear_m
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
    upward = data['upward']
    end_iterations = data['iterations']
    # plotStep = data['plotStep']
    start_iter = end_iterations + 1
else:
    start_iter = 0

###### Evolve Loop (GDA Algorithm 1: path-time upwind + full reaction) ######
start_time = time.time()
print("start_iter", start_iter)
print("iterations", iterations)
U_rho_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
U_m_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
V_rho_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
V_m_new_flat = np.zeros((Ncopy, Ly*Lx), dtype=complex)
dtau_gamma_2 = dtau * gamma * 2.0  # 預先算好常數
L_log = []
code_start_note('active_modelB_1_5D_updated.py')
send_telegram(f"conditions: Ly,Lx,Ncopy = {Ly,Lx,Ncopy}, h = {h}, rho_0 = {rho_0}, Pe = {Pe}, dtau = {dtau}, iterations = {iterations}, Tmax = {Tmax}")
def _resize_time_axis_complex(arr, target_len, order=1):
    """
    用 ndimage.zoom 只縮放 time 軸，並保證回傳 shape[0] == target_len。
    """
    src_len = arr.shape[0]
    if src_len == target_len:
        return arr.copy()
    zoom_factors = (target_len / src_len, 1.0, 1.0)
    out = ndimage.zoom(arr.real, zoom_factors, order=order).astype(complex)
    # 防止 zoom 四捨五入造成長度誤差
    if out.shape[0] > target_len:
        out = out[:target_len]
    elif out.shape[0] < target_len:
        pad = target_len - out.shape[0]
        tail = np.repeat(out[-1:, :, :], pad, axis=0)
        out = np.concatenate([out, tail], axis=0)
    return out
def _align_one_peak_with_zoom(arr, src_idx, dst_idx):
    """
    把 arr 的「變化峰值」從 src_idx 對齊到 dst_idx。
    做法：以峰值為分界，左右兩段各自用 ndimage.zoom 重採樣。
    """
    Nt = arr.shape[0]
    if src_idx == dst_idx:
        return arr
    # 邊界情況保底
    src_idx = int(np.clip(src_idx, 1, Nt - 2))
    dst_idx = int(np.clip(dst_idx, 1, Nt - 2))
    left_src  = arr[:src_idx + 1]      # [0 ... src_idx]
    right_src = arr[src_idx:]          # [src_idx ... Nt-1]
    left_tgt_len  = dst_idx + 1
    right_tgt_len = Nt - dst_idx
    left_new  = _resize_time_axis_complex(left_src,  left_tgt_len,  order=1)
    right_new = _resize_time_axis_complex(right_src, right_tgt_len, order=1)
    out = np.zeros_like(arr)
    out[:left_tgt_len] = left_new
    out[dst_idx:]      = right_new
    return out
def _align_two_peaks_with_zoom(arr, src_i1, src_i2, dst_i1, dst_i2):
    """
    三段式時間重採樣，讓兩個峰同時對齊:
      [0..src_i1]       -> [0..dst_i1]
      [src_i1..src_i2]  -> [dst_i1..dst_i2]
      [src_i2..Nt-1]    -> [dst_i2..Nt-1]
    """
    Nt = arr.shape[0]
    # 夾住範圍，避免碰端點
    src_i1 = int(np.clip(src_i1, 1, Nt - 3))
    src_i2 = int(np.clip(src_i2, src_i1 + 1, Nt - 2))
    dst_i1 = int(np.clip(dst_i1, 1, Nt - 3))
    dst_i2 = int(np.clip(dst_i2, dst_i1 + 1, Nt - 2))
    # 若本來就對齊，直接回傳
    if (src_i1 == dst_i1) and (src_i2 == dst_i2):
        return arr
    # 三段來源
    seg1 = arr[:src_i1 + 1]      # [0 .. src_i1]
    seg2 = arr[src_i1:src_i2 + 1]# [src_i1 .. src_i2]
    seg3 = arr[src_i2:]          # [src_i2 .. Nt-1]
    # 三段目標長度
    len1 = dst_i1 + 1
    len2 = dst_i2 - dst_i1 + 1
    len3 = Nt - dst_i2
    seg1_new = _resize_time_axis_complex(seg1, len1, order=1)
    seg2_new = _resize_time_axis_complex(seg2, len2, order=1)
    seg3_new = _resize_time_axis_complex(seg3, len3, order=1)
    out = np.zeros_like(arr)
    # 先放第一段
    out[:len1] = seg1_new
    # 第二段與第一段共享一個錨點，跳過 seg2_new[0]
    out[dst_i1:dst_i2 + 1] = seg2_new
    # 第三段與第二段共享一個錨點，直接覆蓋即可（錨點一致）
    out[dst_i2:] = seg3_new
    return out

# def _align_three_peaks_with_zoom(arr, src_i1, src_i2, src_i3, dst_i1, dst_i2, dst_i3):
#     """
#     三段式時間重採樣，讓兩個峰同時對齊:
#       [0..src_i1]       -> [0..dst_i1]
#       [src_i1..src_i2]  -> [dst_i1..dst_i2]
#       [src_i2..Nt-1]    -> [dst_i2..Nt-1]
#     """
#     Nt = arr.shape[0]
#     # 夾住範圍，避免碰端點
#     src_i1 = int(np.clip(src_i1, 1, Nt - 3))
#     src_i2 = int(np.clip(src_i2, src_i1 + 1, Nt - 2))
#     src_i3 = int(np.clip(src_i3, src_i2 + 1, Nt - 2))
#     dst_i1 = int(np.clip(dst_i1, 1, Nt - 3))
#     dst_i2 = int(np.clip(dst_i2, dst_i1 + 1, Nt - 2))
#     dst_i3 = int(np.clip(dst_i3, dst_i2 + 1, Nt - 2))
#     # 若本來就對齊，直接回傳
#     if (src_i1 == dst_i1) and (src_i2 == dst_i2) and (src_i3 == dst_i3):
#         return arr
#     # 四段來源
#     seg1 = arr[:src_i1 + 1]      # [0 .. src_i1]
#     seg2 = arr[src_i1:src_i2 + 1]# [src_i1 .. src_i2]
#     seg3 = arr[src_i2:src_i3 + 1]# [src_i2 .. src_i3]
#     seg4 = arr[src_i3:]          # [src_i3 .. Nt-1]
#     # 四段目標長度
#     len1 = dst_i1 + 1
#     len2 = dst_i2 - dst_i1 + 1
#     len3 = dst_i3 - dst_i2 + 1
#     len4 = Nt - dst_i3
#     seg1_new = _resize_time_axis_complex(seg1, len1, order=1)
#     seg2_new = _resize_time_axis_complex(seg2, len2, order=1)
#     seg3_new = _resize_time_axis_complex(seg3, len3, order=1)
#     seg4_new = _resize_time_axis_complex(seg4, len4, order=1)
#     out = np.zeros_like(arr)
#     # 先放第一段
#     out[:len1] = seg1_new
#     # 第二段與第一段共享一個錨點，跳過 seg2_new[0]
#     out[dst_i1:dst_i2 + 1] = seg2_new
#     # 第三段與第二段共享一個錨點，跳過 seg3_new[0]
#     out[dst_i2:dst_i3 + 1] = seg3_new
#     # 第四段與第三段共享一個錨點，直接覆蓋即可
#     out[dst_i3:] = seg4_new
#     return out

# # 找到空間中點
# half_y = Ly // 2

# # ---------------------------------------------------------
# # 1. 擷取右半段 (作為我們唯一的基準)
# # ---------------------------------------------------------
# rho_right = rho[:, half_y:, :]
# p_rho_right = p_rho[:, half_y:, :]
# m_right = m[:, half_y:, :]
# p_m_right = p_m[:, half_y:, :]

# # ---------------------------------------------------------
# # 2. 製作全新的左半段 (反轉，並嚴格遵守物理宇稱)
# # ---------------------------------------------------------
# # 純量場 (Even Parity)：純反轉
# rho_left_new = np.flip(rho_right, axis=1)
# p_rho_left_new = np.flip(p_rho_right, axis=1)

# # 向量場 (Odd Parity)：反轉後，必須乘上 -1 ！！！
# m_left_new = -np.flip(m_right, axis=1)
# p_m_left_new = -np.flip(p_m_right, axis=1)

# # ---------------------------------------------------------
# # 3. 拼裝出完美的對稱全空間
# # ---------------------------------------------------------
# rho = np.concatenate([rho_left_new, rho_right], axis=1)
# p_rho = np.concatenate([p_rho_left_new, p_rho_right], axis=1)
# m = np.concatenate([m_left_new, m_right], axis=1)
# p_m = np.concatenate([p_m_left_new, p_m_right], axis=1)
# ===== 在進入主迴圈前，鎖定 reference peak index =====
rho_1d = rho.reshape(Ncopy, -1)
m_1d = m.reshape(Ncopy, -1)
pr_1d = p_rho.reshape(Ncopy, -1)
pm_1d = p_m.reshape(Ncopy, -1)
Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
# find index of when (m_1d.real[:,Ly//2+1]) turn from positive to negative
# for i in range(Ncopy):
#     if (m_1d.real[:,Ly//2+1])[i] > 0 and (m_1d.real[:,Ly//2+1])[i+1] < 0:
#         ref_peak_idx_2 = i
#         break
# print("ref_peak_idx_2", ref_peak_idx_2)
# old_ref_peak_idx_1, old_ref_peak_idx_2, old_ref_peak_idx_3, ref_activity = _top3_peak_indices_from_lagrangian(Lag)
# print(f"[align] reference peak#1 = {old_ref_peak_idx_1}, peak#2 = {old_ref_peak_idx_2}, peak#3 = {old_ref_peak_idx_3}")
# old_ref_peak_idx_1, ref_activity = _top1_peak_indices_from_lagrangian(Lag)
# print(f"[align] reference peak index = {old_ref_peak_idx_1}")
old_ref_peak_idx_1, old_ref_peak_idx_2, ref_activity = _top2_peak_indices_from_lagrangian(Lag)
print(f"[align] reference peak1 index = {old_ref_peak_idx_1}, peak2 index {old_ref_peak_idx_2}")
rho_mean_y = np.mean(rho, axis=1, keepdims=True)
rho_mean_list = np.mean(rho.real, axis=1, keepdims=True).tolist()
print("rho_mean_list", min(rho_mean_list), max(rho_mean_list))
rho = rho - rho_mean_y + rho_0
m_mean_y = np.mean(m, axis=1, keepdims=True)
m_mean_list = np.mean(m.real, axis=1, keepdims=True).tolist()
print("m_mean_list", min(m_mean_list), max(m_mean_list))
m = m - m_mean_y
p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
p_rho_mean_list = np.mean(p_rho.real, axis=1, keepdims=True).tolist()
print("p_rho_mean_list", min(p_rho_mean_list), max(p_rho_mean_list))
p_rho = p_rho - p_rho_mean_y
p_m_mean_y = np.mean(p_m, axis=1, keepdims=True)
p_m_mean_list = np.mean(p_m.real, axis=1, keepdims=True).tolist()
print("p_m_mean_list", min(p_m_mean_list), max(p_m_mean_list))
p_m = p_m - p_m_mean_y
for i in range(start_iter, iterations+1):
    U_rho[:] = rho + p_rho
    U_m[:] = m + p_m
    V_rho[:] = rho - p_rho
    V_m[:] = m - p_m
    # ================= UPDATE U =================
    # 1. 完整 reaction（含空間擴散 D*Lap）
    # lap_rho   = apply_lap_2d(rho)
    # lap_theta = apply_lap_2d(theta)
    rho_prime = apply_grad_y(rho)
    m_prime   = apply_grad_y(m)
    pr_prime  = apply_grad_y(p_rho)
    pm_prime  = apply_grad_y(p_m)
    lap_pr = apply_lap_2d(p_rho)  # = ∂_y^2 p_rho (因 Lx=1)
    lap_pm = apply_lap_2d(p_m)    # = ∂_y^2 p_m
    # =========================================================
    # 🛡️ 物理嚴謹防護：係數飽和法 (不會改變真實 rho，質量 100% 守恆)
    # =========================================================
    # 建立一個安全的替身，用來計算物理係數，避免出現負的擴散率
    rho_safe = rho.real+0j#np.clip(rho.real, 1e-5, 1.0 - 1e-5) + 0j
    m_safe   = m.real+0j#np.clip(m.real, -rho_safe.real + 1e-5, rho_safe.real - 1e-5) + 0j
    # spatial_axes 會自動抓取除了時間 (第0維) 以外的所有空間維度
    spatial_axes = tuple(range(1, rho.ndim))

    # 找出所有發生越界的時間切片 index (0 ~ Nt-1)
    bad_rho_upper = np.where(np.any(rho.real > 1.0 - 1e-5, axis=spatial_axes))[0]
    bad_rho_lower = np.where(np.any(rho.real < 1e-5, axis=spatial_axes))[0]
    bad_m_upper   = np.where(np.any(m.real > rho.real - 1e-5, axis=spatial_axes))[0]
    bad_m_lower   = np.where(np.any(m.real < -rho.real + 1e-5, axis=spatial_axes))[0]

    # 印出結果 (只在真的發生越界時印出)
    if len(bad_rho_upper) > 0: print(f"Iter {i} | 🚨 rho > 1 at slices: {bad_rho_upper}")
    if len(bad_rho_lower) > 0: print(f"Iter {i} | 🚨 rho < 0 at slices: {bad_rho_lower}")
    if len(bad_m_upper) > 0:   print(f"Iter {i} | ⚠️ m > +rho at slices: {bad_m_upper}")
    if len(bad_m_lower) > 0:   print(f"Iter {i} | ⚠️ m < -rho at slices: {bad_m_lower}")
    # 所有的非線性係數 (C11, C12, 以及對流項) 都使用「安全替身」來計算
    C11 = rho_safe * (1.0 - rho_safe)
    C12 = m_safe   * (1.0 - rho_safe)
    C22 = rho_safe-m_safe**2

    # δH/δp_rho
    bracket_1 = Pe * m_safe * (1.0 - rho_safe) - rho_prime + 2.0 * (C11 * pr_prime + C12 * pm_prime)
    dH_dprho = -apply_grad_y(bracket_1)

    # δH/δp_m
    bracket_2 = Pe * rho_safe * (1.0 - rho_safe) - m_prime + 2.0 * (C12 * pr_prime + C22 * pm_prime)
    dH_dpm = -apply_grad_y(bracket_2) - 2.0*m_safe + 4.0*rho_safe*p_m

    # δH/δρ
    dH_drho = lap_pr- Pe * m_safe * pr_prime+ Pe * (1.0 - 2.0 * rho_safe) * pm_prime+ (1.0 - 2.0 * rho_safe) * pr_prime**2- 2.0 * m_safe * pr_prime * pm_prime+ 2*p_m**2+pm_prime**2
    S_mean = np.mean(dH_drho, axis=1, keepdims=True)
    dH_drho_fluct = dH_drho - S_mean
    # δH/δm
    dH_dm = lap_pm+ Pe * (1.0 - rho_safe) * pr_prime- 2.0 * p_m+ 2.0 * (1.0 - rho_safe) * pr_prime * pm_prime-2.0*m_safe*pm_prime**2

    # reaction_U = dH_drho - dH_dtheta
    reaction_U_rho = dH_drho_fluct - dH_dprho
    reaction_U_m   = dH_dm - dH_dpm

    # 2. 空間 FFT2
    U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
    U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
    V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
    V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))
    reaction_U_rho_Fourier[:] = sp_fft.fft2(reaction_U_rho, axes=(1, 2))
    reaction_U_m_Fourier[:] = sp_fft.fft2(reaction_U_m, axes=(1, 2))

    RHS_U_rho_Fourier = U_rho_Fourier + dtau * reaction_U_rho_Fourier
    RHS_U_rho_Fourier[Ncopy-1, :, :] = -V_rho_Fourier[Ncopy-1, :, :] + 2.0 * rho2k
    RHS_U_m_Fourier = U_m_Fourier + dtau * reaction_U_m_Fourier
    RHS_U_m_Fourier[Ncopy-1, :, :] = -V_m_Fourier[Ncopy-1, :, :] + 2.0 * m2k
    # RHS_flat = RHS_U_Fourier.reshape(Ncopy, -1)
    RHS_U_rho_flat = RHS_U_rho_Fourier.reshape(Ncopy, -1)
    RHS_U_m_flat = RHS_U_m_Fourier.reshape(Ncopy, -1)
    # U_Fourier_flat = U_Fourier.reshape(Ncopy, -1)
    U_rho_Fourier_flat = U_rho_Fourier.reshape(Ncopy, -1)
    U_m_Fourier_flat = U_m_Fourier.reshape(Ncopy, -1)
    # U_new_flat = np.zeros_like(RHS_flat)
    # U_rho_new_flat = np.zeros_like(RHS_U_rho_flat)
    # U_m_new_flat = np.zeros_like(RHS_U_m_flat)
    # for col in range(Ly):
    # 	stab_term = gamma * (2.0 * k2_flat[col]) * U_rho_Fourier_flat[:, col]
    # 	RHS_col = RHS_U_rho_flat[:, col] + dtau * stab_term
    # 	RHS_col[-1] = RHS_U_rho_flat[-1, col]
    # 	U_rho_new_flat[:, col] = solve_banded((0, 2), A_banded[col], RHS_col)
    # 	stab_term = gamma * (2.0 * k2_flat[col]) * U_m_Fourier_flat[:, col]
    # 	RHS_col = RHS_U_m_flat[:, col] + dtau * stab_term
    # 	RHS_col[-1] = RHS_U_m_flat[-1, col]
    # 	U_m_new_flat[:, col] = solve_banded((0, 2), A_banded[col], RHS_col)
    stab_vec = dtau * gamma * (2.0 * k2_flat)
    # update_U_batch(A_banded, RHS_U_rho_flat, U_rho_Fourier_flat, k2_flat, dtau_gamma_2, U_rho_new_flat)
    # update_U_batch(A_banded, RHS_U_m_flat, U_m_Fourier_flat, k2_flat, dtau_gamma_2, U_m_new_flat)
    update_U_batch(A_banded, RHS_U_rho_flat, U_rho_Fourier_flat, stab_vec, U_rho_new_flat)
    update_U_batch(A_banded, RHS_U_m_flat, U_m_Fourier_flat, stab_vec, U_m_new_flat)
    # U2_Fourier[:] = U_new_flat.reshape(Ncopy, Ly, Lx)
    U_rho_Fourier[:] = U_rho_new_flat.reshape(Ncopy, Ly, Lx)
    U_m_Fourier[:] = U_m_new_flat.reshape(Ncopy, Ly, Lx)

    U_rho[:] = sp_fft.ifft2(U_rho_Fourier, axes=(1, 2)).real
    U_m[:] = sp_fft.ifft2(U_m_Fourier, axes=(1, 2)).real
    rho   = 0.5 * (U_rho + V_rho)
    p_rho = 0.5 * (U_rho - V_rho)
    m     = 0.5 * (U_m + V_m)
    p_m   = 0.5 * (U_m - V_m)
    # Each time make sure rho slice mass is conserved
    rho_mean_y = np.mean(rho, axis=1, keepdims=True)
    rho_mean_list = np.mean(rho.real, axis=1, keepdims=True).tolist()
    # print("rho_mean_list after update U", min(rho_mean_list), max(rho_mean_list))
    rho = rho - rho_mean_y + rho_0
    m_mean_y = np.mean(m, axis=1, keepdims=True)
    m_mean_list = np.mean(m.real, axis=1, keepdims=True).tolist()
    # print("m_mean_list after update U", min(m_mean_list), max(m_mean_list))
    m = m - m_mean_y
    p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
    p_rho_mean_list = np.mean(p_rho.real, axis=1, keepdims=True).tolist()
    # print("p_rho_mean_list after update U", min(p_rho_mean_list), max(p_rho_mean_list))
    p_rho = p_rho - p_rho_mean_y
    p_m_mean_list = np.mean(p_m.real, axis=1, keepdims=True).tolist()
    # print("p_m_mean_list after update U", min(p_m_mean_list), max(p_m_mean_list))
    p_m_mean_y = np.mean(p_m, axis=1, keepdims=True)
    p_m = p_m - p_m_mean_y
    rho[0] = rho1
    m[0] = m1
    rho[Ncopy-1] = rho2
    m[Ncopy-1] = m2
    p_rho[0] = 0.0 + 0j
    p_m[0] = 0.0 + 0j
    p_rho[Ncopy-1] = 0.0 + 0j
    p_m[Ncopy-1] = 0.0 + 0j
    U_rho[:] = rho + p_rho
    U_m[:] = m + p_m
    V_rho[:] = rho - p_rho
    V_m[:] = m - p_m

    # ================= UPDATE V =================
    rho_prime = apply_grad_y(rho)
    m_prime   = apply_grad_y(m)
    pr_prime  = apply_grad_y(p_rho)
    pm_prime  = apply_grad_y(p_m)
    lap_pr = apply_lap_2d(p_rho)  # = ∂_y^2 p_rho (因 Lx=1)
    lap_pm = apply_lap_2d(p_m)    # = ∂_y^2 p_m
    # =========================================================
    # 🛡️ 物理嚴謹防護：係數飽和法 (不會改變真實 rho，質量 100% 守恆)
    # =========================================================
    # 建立一個安全的替身，用來計算物理係數，避免出現負的擴散率
    rho_safe = rho.real+0j#np.clip(rho.real, 1e-5, 1.0 - 1e-5) + 0j
    m_safe   = m.real+0j#np.clip(m.real, -rho_safe.real + 1e-5, rho_safe.real - 1e-5) + 0j
    # spatial_axes 會自動抓取除了時間 (第0維) 以外的所有空間維度
    spatial_axes = tuple(range(1, rho.ndim))

    # 找出所有發生越界的時間切片 index (0 ~ Nt-1)
    bad_rho_upper = np.where(np.any(rho.real > 1.0 - 1e-5, axis=spatial_axes))[0]
    bad_rho_lower = np.where(np.any(rho.real < 1e-5, axis=spatial_axes))[0]
    bad_m_upper   = np.where(np.any(m.real > rho.real - 1e-5, axis=spatial_axes))[0]
    bad_m_lower   = np.where(np.any(m.real < -rho.real + 1e-5, axis=spatial_axes))[0]

    # 印出結果 (只在真的發生越界時印出)
    if len(bad_rho_upper) > 0: print(f"Iter {i} | 🚨 rho > 1 at slices: {bad_rho_upper}")
    if len(bad_rho_lower) > 0: print(f"Iter {i} | 🚨 rho < 0 at slices: {bad_rho_lower}")
    if len(bad_m_upper) > 0:   print(f"Iter {i} | ⚠️ m > +rho at slices: {bad_m_upper}")
    if len(bad_m_lower) > 0:   print(f"Iter {i} | ⚠️ m < -rho at slices: {bad_m_lower}")
    # 所有的非線性係數 (C11, C12, 以及對流項) 都使用「安全替身」來計算
    C11 = rho_safe * (1.0 - rho_safe)
    C12 = m_safe   * (1.0 - rho_safe)
    C22 = rho_safe-m_safe**2

    # δH/δp_rho
    bracket_1 = Pe * m_safe * (1.0 - rho_safe) - rho_prime + 2.0 * (C11 * pr_prime + C12 * pm_prime)
    dH_dprho = -apply_grad_y(bracket_1)

    # δH/δp_m
    bracket_2 = Pe * rho_safe * (1.0 - rho_safe) - m_prime + 2.0 * (C12 * pr_prime + C22 * pm_prime)
    dH_dpm = -apply_grad_y(bracket_2) - 2.0*m_safe + 4.0*rho_safe*p_m

    # δH/δρ
    dH_drho = lap_pr- Pe * m_safe * pr_prime+ Pe * (1.0 - 2.0 * rho_safe) * pm_prime+ (1.0 - 2.0 * rho_safe) * pr_prime**2- 2.0 * m_safe * pr_prime * pm_prime+ 2*p_m**2+pm_prime**2
    S_mean = np.mean(dH_drho, axis=1, keepdims=True)
    dH_drho_fluct = dH_drho - S_mean
    # δH/δm
    dH_dm = lap_pm+ Pe * (1.0 - rho_safe) * pr_prime- 2.0 * p_m+ 2.0 * (1.0 - rho_safe) * pr_prime * pm_prime-2.0*m_safe*pm_prime**2
    
    reaction_V_rho = dH_drho_fluct + dH_dprho
    reaction_V_m   = dH_dm + dH_dpm
    reaction_V_rho_Fourier[:] = sp_fft.fft2(reaction_V_rho, axes=(1, 2))
    reaction_V_m_Fourier[:] = sp_fft.fft2(reaction_V_m, axes=(1, 2))
    U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
    U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
    V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
    V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))

    RHS_V_rho_Fourier = V_rho_Fourier + dtau * reaction_V_rho_Fourier
    RHS_V_rho_Fourier[0, :, :] = -U_rho_Fourier[0, :, :] + 2.0 * rho1k
    RHS_V_m_Fourier = V_m_Fourier + dtau * reaction_V_m_Fourier
    RHS_V_m_Fourier[0, :, :] = -U_m_Fourier[0, :, :] + 2.0 * m1k
    

    RHS_V_rho_flat = RHS_V_rho_Fourier.reshape(Ncopy, -1)
    RHS_V_m_flat = RHS_V_m_Fourier.reshape(Ncopy, -1)
    V_rho_Fourier_flat = V_rho_Fourier.reshape(Ncopy, -1)
    V_m_Fourier_flat = V_m_Fourier.reshape(Ncopy, -1)
    # V_rho_new_flat = np.zeros_like(RHS_V_rho_flat)
    # V_m_new_flat = np.zeros_like(RHS_V_m_flat)
    # for col in range(Ly):
    # 	stab_term = gamma * (2.0 * k2_flat[col]) * V_rho_Fourier_flat[:, col]
    # 	RHS_col = RHS_V_rho_flat[:, col] + dtau * stab_term
    # 	RHS_col[0] = RHS_V_rho_flat[0, col]
    # 	V_rho_new_flat[:, col] = solve_banded((2, 0), B_banded[col], RHS_col)
    # 	stab_term = gamma * (2.0 * k2_flat[col]) * V_m_Fourier_flat[:, col]
    # 	RHS_col = RHS_V_m_flat[:, col] + dtau * stab_term
    # 	RHS_col[0] = RHS_V_m_flat[0, col]
    # 	V_m_new_flat[:, col] = solve_banded((2, 0), B_banded[col], RHS_col)
    # === 原本的 for col in range(Ly) 求解區塊，替換成以下兩行 ===
    update_V_batch(B_banded, RHS_V_rho_flat, V_rho_Fourier_flat, k2_flat, dtau_gamma_2, V_rho_new_flat)
    update_V_batch(B_banded, RHS_V_m_flat, V_m_Fourier_flat, k2_flat, dtau_gamma_2, V_m_new_flat)
    V_rho_Fourier[:] = V_rho_new_flat.reshape(Ncopy, Ly, Lx)
    V_m_Fourier[:] = V_m_new_flat.reshape(Ncopy, Ly, Lx)
    V_rho[:] = sp_fft.ifft2(V_rho_Fourier, axes=(1, 2)).real
    V_m[:] = sp_fft.ifft2(V_m_Fourier, axes=(1, 2)).real
    rho   = 0.5 * (U_rho + V_rho)
    p_rho = 0.5 * (U_rho - V_rho)
    m     = 0.5 * (U_m + V_m)
    p_m   = 0.5 * (U_m - V_m)
    # Each time make sure rho slice mass is conserved
    rho_mean_y = np.mean(rho, axis=1, keepdims=True)
    rho_mean_list = np.mean(rho.real, axis=1, keepdims=True).tolist()
    # print("rho_mean_list after update U", min(rho_mean_list), max(rho_mean_list))
    rho = rho - rho_mean_y + rho_0
    m_mean_y = np.mean(m, axis=1, keepdims=True)
    m_mean_list = np.mean(m.real, axis=1, keepdims=True).tolist()
    # print("m_mean_list after update U", min(m_mean_list), max(m_mean_list))
    m = m - m_mean_y
    p_rho_mean_y = np.mean(p_rho, axis=1, keepdims=True)
    p_rho_mean_list = np.mean(p_rho.real, axis=1, keepdims=True).tolist()
    # print("p_rho_mean_list after update U", min(p_rho_mean_list), max(p_rho_mean_list))
    p_rho = p_rho - p_rho_mean_y
    p_m_mean_list = np.mean(p_m.real, axis=1, keepdims=True).tolist()
    # print("p_m_mean_list after update U", min(p_m_mean_list), max(p_m_mean_list))
    p_m_mean_y = np.mean(p_m, axis=1, keepdims=True)
    p_m = p_m - p_m_mean_y
    rho[0] = rho1
    m[0] = m1
    rho[Ncopy-1] = rho2
    m[Ncopy-1] = m2
    p_rho[0] = 0.0 + 0j
    p_m[0] = 0.0 + 0j
    p_rho[Ncopy-1] = 0.0 + 0j
    p_m[Ncopy-1] = 0.0 + 0j
    U_rho[:] = rho + p_rho
    U_m[:] = m + p_m
    V_rho[:] = rho - p_rho
    V_m[:] = m - p_m
    # ===== 每一步都將當前峰值對齊到 reference index =====
    rho_1d = rho.reshape(Ncopy, -1)
    m_1d = m.reshape(Ncopy, -1)
    pr_1d = p_rho.reshape(Ncopy, -1)
    pm_1d = p_m.reshape(Ncopy, -1)
    Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
    # cur_peak_idx_1, cur_peak_idx_2,_ = _top2_peak_indices_from_lagrangian(Lag)
    # # print(f"[align] current peak#1 = {cur_peak_idx_1}, peak#2 = {cur_peak_idx_2}")
    # if (cur_peak_idx_1 != ref_peak_idx_1) or (cur_peak_idx_2 != ref_peak_idx_2):
    #     rho   = _align_two_peaks_with_zoom(
    #         rho, cur_peak_idx_1, cur_peak_idx_2, ref_peak_idx_1, ref_peak_idx_2, 
    #     )
    #     m     = _align_two_peaks_with_zoom(
    #         m, cur_peak_idx_1, cur_peak_idx_2, ref_peak_idx_1, ref_peak_idx_2, 
    #     )
    #     p_rho = _align_two_peaks_with_zoom(
    #         p_rho, cur_peak_idx_1, cur_peak_idx_2, ref_peak_idx_1, ref_peak_idx_2, 
    #     )
    #     p_m   = _align_two_peaks_with_zoom(
    #         p_m, cur_peak_idx_1, cur_peak_idx_2, ref_peak_idx_1, ref_peak_idx_2, 
    #     )
    #     # 對齊後重設邊界條件
    #     rho[0], rho[-1] = rho1, rho2
    #     m[0],   m[-1]   = m1, m2
    #     p_rho[0], p_rho[-1] = 0.0 + 0j, 0.0 + 0j
    #     p_m[0],   p_m[-1]   = 0.0 + 0j, 0.0 + 0j
    #     U_rho[:] = rho + p_rho
    #     U_m[:]   = m + p_m
    #     V_rho[:] = rho - p_rho
    #     V_m[:]   = m - p_m
    cur_peak_idx_1, _ = _top1_peak_indices_from_lagrangian(Lag)
    if (cur_peak_idx_1 != ref_peak_idx_1) :
        rho   = _align_one_peak_with_zoom(
            rho, cur_peak_idx_1, ref_peak_idx_1
        )
        m     = _align_one_peak_with_zoom(
            m, cur_peak_idx_1, ref_peak_idx_1
        )
        p_rho = _align_one_peak_with_zoom(
            p_rho, cur_peak_idx_1, ref_peak_idx_1
        )
        p_m   = _align_one_peak_with_zoom(
            p_m, cur_peak_idx_1, ref_peak_idx_1
        )
        # 對齊後重設邊界條件
        rho[0], rho[-1] = rho1, rho2
        m[0],   m[-1]   = m1, m2
        p_rho[0], p_rho[-1] = 0.0 + 0j, 0.0 + 0j
        p_m[0],   p_m[-1]   = 0.0 + 0j, 0.0 + 0j
        U_rho[:] = rho + p_rho
        U_m[:]   = m + p_m
        V_rho[:] = rho - p_rho
        V_m[:]   = m - p_m
    
    # if i % 10 == 0:
    #     # 找到空間中點
    #     half_y = Ly // 2

    #     # ---------------------------------------------------------
    #     # 1. 擷取右半段 (作為我們唯一的基準)
    #     # ---------------------------------------------------------
    #     rho_right = rho[:, half_y:, :]
    #     p_rho_right = p_rho[:, half_y:, :]
    #     m_right = m[:, half_y:, :]
    #     p_m_right = p_m[:, half_y:, :]

    #     # ---------------------------------------------------------
    #     # 2. 製作全新的左半段 (反轉，並嚴格遵守物理宇稱)
    #     # ---------------------------------------------------------
    #     # 純量場 (Even Parity)：純反轉
    #     rho_left_new = np.flip(rho_right, axis=1)
    #     p_rho_left_new = np.flip(p_rho_right, axis=1)

    #     # 向量場 (Odd Parity)：反轉後，必須乘上 -1 ！！！
    #     m_left_new = -np.flip(m_right, axis=1)
    #     p_m_left_new = -np.flip(p_m_right, axis=1)

    #     # ---------------------------------------------------------
    #     # 3. 拼裝出完美的對稱全空間
    #     # ---------------------------------------------------------
    #     rho = np.concatenate([rho_left_new, rho_right], axis=1)
    #     p_rho = np.concatenate([p_rho_left_new, p_rho_right], axis=1)
    #     m = np.concatenate([m_left_new, m_right], axis=1)
    #     p_m = np.concatenate([p_m_left_new, p_m_right], axis=1)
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
        # theta_1d_check = theta.reshape(Ncopy, -1)
        pr_1d_check = p_rho.reshape(Ncopy, -1)
        pm_1d_check = p_m.reshape(Ncopy, -1)

        H_path = Hamiltonian_KH_1D(Pe, rho_1d_check, m_1d_check, pr_1d_check, pm_1d_check).real

        # 2. 計算 H 的標準差 (跳過頭尾兩點，避免邊界差分帶來的微小數值震盪)
        H_std = np.std(H_path[2:-10])

        # 判定條件：路徑幾乎不動 ( < 1e-5 ) 且 H 非常平坦 ( 標準差 < 1e-3 )
        if max_diff_rho < 5e-5 and H_std < Hamiltonian_KH_1D(Pe, rho_1d_check, m_1d_check, pr_1d_check, pm_1d_check).real[2:-10].max()*1e-2:
            print(f"\n✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！")
            print(f"最大數值誤差 dRho: {max_diff_rho:.2e} | 最大數值誤差 dM: {max_diff_m:.2e} | 物理守恆 H 標準差: {H_std:.2e}")
            send_telegram(f"✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！\n最大數值誤差 dRho: {max_diff_rho:.2e} | 最大數值誤差 dM: {max_diff_m:.2e} | 物理守恆 H 標準差: {H_std:.2e}")
            code_finish_note('active_modelB_1_5D_updated.py')
            break  # 安全跳出，完美存檔！
        Lag = Lagrangian_KH_1D(Pe, ds, rho_1d_check, m_1d_check, pr_1d_check, pm_1d_check).real
        L_log.append(Lag)
        if len(L_log) > 50:  # 只要保留最近 50 個點就夠偵測了
            L_log.pop(0)     # 刪除最舊的一個
        if i % 100 == 0 and i > 400:
            if count_sign_flips(L_log, window=20):
                print(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!")
                print("建議: 降低 dtau 或檢查 N_x 解析度。")
                send_telegram(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!\n建議: 降低 dtau 或檢查 N_x 解析度。")
                # code_finish_note('active_modelB_1_5D_updated.py')
                # break
                # 你甚至可以加上自動縮小步長的邏輯：
                # dtau *= 0.5
    # 紀錄當前狀態，留給下一步比對
    old_rho_for_check = rho.copy()
    old_m_for_check = m.copy()
    old_pr_for_check = p_rho.copy()
    old_pm_for_check = p_m.copy()
    ##################################################
    '''------------ THIRD: PLOT DATA ---------'''
    ##################################################	
        
    if( i%plotStep == 0):
        if i > start_iter:
            print('max_diff_rho, H_std:', max_diff_rho, H_std)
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
        actionS = dnu* np.sum(Lag)*h
        
        
        fig.suptitle(r'$N_t=$'+str(int(Ncopy))+r', $N_x=$'+str(Ly)+', h='+str(h)+r', $\Delta \tau=$'+str("%.1e"%dtau)+r', $Pe=$'+str(Pe) +'\n'+r'$T_\mathrm{max}=$'+str("%.1f"%Tmax)+r', $S=$'+str("%.6f"%(actionS))+r', $\tau=$ '+ str(i*dtau), fontsize=20)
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
        # current_peak_i_1, current_peak_i_2, current_peak_i_3, _ = _top3_peak_indices_from_lagrangian(Lag)
        # ax1.plot([t_edges[current_peak_i_1], t_edges[current_peak_i_1]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        # ax1.plot([t_edges[current_peak_i_2], t_edges[current_peak_i_2]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        # ax1.plot([t_edges[current_peak_i_3], t_edges[current_peak_i_3]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        # current_peak_i_1, _ = _top1_peak_indices_from_lagrangian(Lag)
        # print(f"[align] current peak#1 = {current_peak_i_1}")
        current_peak_i_1, current_peak_i_2, _ = _top2_peak_indices_from_lagrangian(Lag)
        print(f"[align] current peak#1 = {current_peak_i_1}, peak#2 = {current_peak_i_2}")
        ax1.plot([t_edges[current_peak_i_1], t_edges[current_peak_i_1]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        ax1.plot([t_edges[current_peak_i_2], t_edges[current_peak_i_2]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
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
                           vmin=-0.2, vmax=0.2)
        # ax2.plot([t_edges[current_peak_i_1], t_edges[current_peak_i_1]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        # ax2.plot([t_edges[current_peak_i_2], t_edges[current_peak_i_2]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
        # ax2.plot([t_edges[current_peak_i_3], t_edges[current_peak_i_3]], [0,Ly-1], color='red', linewidth=2, linestyle='--')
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
        im3 = ax3.pcolormesh(t_edges/Tmax, y_edges, p_rho_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-0.02, vmax=0.02)
        # ax3.plot([np.linspace(0,1,Ncopy)[current_peak_i_1], np.linspace(0,1,Ncopy)[current_peak_i_1]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        # ax3.plot([np.linspace(0,1,Ncopy)[current_peak_i_2], np.linspace(0,1,Ncopy)[current_peak_i_2]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        # ax3.plot([np.linspace(0,1,Ncopy)[current_peak_i_3], np.linspace(0,1,Ncopy)[current_peak_i_3]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        cbar3 = fig.colorbar(im3, ax=ax3, shrink=0.8)
        cbar3.set_label(r'$p_\rho(x_{mid}, y, t)$', fontsize=20)
        ax3.tick_params(axis='both', which='major', labelsize=15)
        ax3.set_yticks([0, Ly-1])
        ax3.set_xticks([0, 0.1, 0.4, 0.6, 0.8, 1.0])
        ax3.set_xlabel('Time/Tmax', fontsize=20)
        ax3.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT p_m
        p_m_slice = p_m[:, :, mid_x].real.T
        im4 = ax4.pcolormesh(t_edges/Tmax, y_edges, p_m_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-0.001, vmax=0.001)
        # ax4.plot([np.linspace(0,1,Ncopy)[current_peak_i_1], np.linspace(0,1,Ncopy)[current_peak_i_1]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        # ax4.plot([np.linspace(0,1,Ncopy)[current_peak_i_2], np.linspace(0,1,Ncopy)[current_peak_i_2]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        # ax4.plot([np.linspace(0,1,Ncopy)[current_peak_i_3], np.linspace(0,1,Ncopy)[current_peak_i_3]], [0,Ly-1], color='red', linewidth=2,linestyle='--')
        cbar4 = fig.colorbar(im4, ax=ax4, shrink=0.8)
        cbar4.set_label(r'$p_m(x_{mid}, y, t)$', fontsize=20)
        ax4.tick_params(axis='both', which='major', labelsize=15)
        ax4.set_yticks([0, Ly-1])
        ax4.set_xlabel('Time/Tmax', fontsize=20)
        ax4.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT Lagrangian and Hamiltonian
        ax5.set_aspect('auto')
        ax5.plot(np.linspace(0,1,Ncopy), Lag*h, label=r'$L(\rho,\dot\rho)$', color='black'  ) 
        ax5.plot(np.linspace(0,1,Ncopy), Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real*h, label=r'$H(\rho,m,\dot\rho,\dot m)$', color='brown' , linestyle='-.') 
        # ax5.plot([np.linspace(0,1,Ncopy)[current_peak_i_1], np.linspace(0,1,Ncopy)[current_peak_i_1]], [-1,1], color='red', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[current_peak_i_2], np.linspace(0,1,Ncopy)[current_peak_i_2]], [-1,1], color='red', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[current_peak_i_3], np.linspace(0,1,Ncopy)[current_peak_i_3]], [-1,1], color='red', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[ref_peak_idx_1], np.linspace(0,1,Ncopy)[ref_peak_idx_1]], [-1,1], color='black', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[ref_peak_idx_2], np.linspace(0,1,Ncopy)[ref_peak_idx_2]], [-1,1], color='black', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[ref_peak_idx_3], np.linspace(0,1,Ncopy)[ref_peak_idx_3]], [-1,1], color='black', linewidth=2,linestyle='--')
        # ax5.plot([np.linspace(0,1,Ncopy)[current_peak_i_1], np.linspace(0,1,Ncopy)[current_peak_i_1]], [-1,1], color='red', linewidth=2, linestyle='--')
        # rhoDot_1d = (np.roll(rho_1d, -1, axis=0) - np.roll(rho_1d, 1, axis=0)) / (2*ds)
        # mDot_1d = (np.roll(m_1d, -1, axis=0) - np.roll(m_1d, 1, axis=0)) / (2*ds)
        # kin = np.sum(rhoDot_1d * pr_1d + mDot_1d * pm_1d, axis=1)
        # ax5.plot(np.linspace(0,1,Ncopy), kin, 'b', label=r'Kinetic $\sum p \dot{q}$')
        plt.legend(loc='best', fontsize=14)
        ax5.tick_params(axis='both', which='major', labelsize=15)
        ax5.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
        ax5.set_ylabel(r'$L$', fontsize=20)
        ax5.set_xlim(0,1)
        # ax5.set_ylim(1.1*min(Lag[2:-10].min()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].min()*h), max(Lag[2:-10].max()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].max()*h)*2.0)
        ax5.set_ylim(-0.004,0.03)

        
        if i > start_iter:
            Lag = Lagrangian_KH_1D(Pe, ds, rho_1d, m_1d, pr_1d, pm_1d).real
            print('Lag max, min:', Lag.max()*h, Lag.min()*h)
        if(upward==True):
            plt.savefig('upward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        else:
            plt.savefig('downward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        plt.clf()
        plt.close()
        np.savez_compressed(f'KHcheckpoints/checkpoint_{i}.npz', rho=rho, m=m, p_rho=p_rho, p_m=p_m, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, Pe=Pe, dtau=dtau, upward=upward, iterations=i, plotStep=plotStep)
send_telegram("Maximum iteration reached!")
code_finish_note('active_modelB_1_5D_updated.py')
# def animate_2d_heatmap(rho, m, p_rho, p_m, filename="2d_evolution.mp4", dnu=None, skip=1, fps=30):
#     """
#     2D Heatmap Animation for both rho and m
#     rho, theta shape: (Ncopy, Ly, Lx)
#     """
#     rho = np.asarray(rho).real
#     m = np.asarray(m).real
#     p_rho = np.asarray(p_rho).real
#     p_m = np.asarray(p_m).real
#     Nt, Ly, Lx = rho.shape

#     if dnu is None:
#         dnu = 1.0 / max(Nt - 1, 1)

#     # Downsample frames
#     indices = np.arange(0, Nt, skip)
#     if len(indices) > 300: # 限制最大幀數以免檔案太大
#         indices = np.linspace(0, Nt - 1, 200, dtype=int)

#     rho_sub = rho[indices]
#     m_sub = m[indices]
#     p_rho_sub = p_rho[indices]
#     p_m_sub = p_m[indices]
#     n_frames = len(indices)

#     # 既然是曲線圖，4 列 1 欄 (4 rows, 1 column) 是最適合觀察介面波動的佈局
#     fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 12), layout='constrained')

#     # 準備 X 軸數據（即 y 方向的座標）
#     y_points = np.arange(Ly)

#     # ---------------------------------------------------------
#     # 1. 初始化 Rho 曲線
#     # ---------------------------------------------------------
#     # rho_sub[0] 的形狀是 (Ly, 1)，我們取 [:, 0] 轉成 1D 向量
#     line1, = ax1.plot(y_points, rho_sub[0].real[:, 0], color='red', lw=2)
#     ax1.set_ylim(-0.1, 1.1)  # Rho 通常在 0~1 之間
#     ax1.set_title(r"Density $\rho$")
#     ax1.set_ylabel(r"Value")
#     ax1.grid(True, alpha=0.3)

#     # ---------------------------------------------------------
#     # 2. 初始化 M 曲線
#     # ---------------------------------------------------------
#     m_max = max(np.abs(m).max(), 0.01) * 1.2 # 給一點邊界緩衝
#     line2, = ax2.plot(y_points, m_sub[0].real[:, 0], color='blue', lw=2)
#     ax2.set_ylim(-m_max, m_max)
#     ax2.set_title(r"Momentum $m$")
#     ax2.set_ylabel(r"Value")
#     ax2.grid(True, alpha=0.3)

#     # ---------------------------------------------------------
#     # 3. 初始化 P_rho 曲線
#     # ---------------------------------------------------------
#     p_rho_max = max(np.abs(p_rho).max(), 0.01) * 1.2
#     line3, = ax3.plot(y_points, p_rho_sub[0].real[:, 0], color='green', lw=2)
#     ax3.set_ylim(-p_rho_max, p_rho_max)
#     ax3.set_title(r"Momentum $p_\rho$")
#     ax3.set_ylabel(r"Value")
#     ax3.grid(True, alpha=0.3)

#     # ---------------------------------------------------------
#     # 4. 初始化 P_m 曲線
#     # ---------------------------------------------------------
#     p_m_max = max(np.abs(p_m).max(), 0.01) * 1.2
#     line4, = ax4.plot(y_points, p_m_sub[0].real[:, 0], color='purple', lw=2)
#     ax4.set_ylim(-p_m_max, p_m_max)
#     ax4.set_title(r"Momentum $p_m$")
#     ax4.set_ylabel(r"Value")
#     ax4.set_xlabel("y coordinate")
#     ax4.grid(True, alpha=0.3)

#     # 共同大標題
#     fig.suptitle(f"Time: 0.00 | Profile Evolution", fontsize=16)
#     def update(frame_idx):
#         # 更新各條曲線的數據
#         line1.set_ydata(rho_sub[frame_idx].real[:, 0])
#         line2.set_ydata(m_sub[frame_idx].real[:, 0])
#         line3.set_ydata(p_rho_sub[frame_idx].real[:, 0])
#         line4.set_ydata(p_m_sub[frame_idx].real[:, 0])
        
#         t = indices[frame_idx] * dnu
#         fig.suptitle(f"Time: {t:.2f} | Profile Evolution")
        
#         return line1, line2, line3, line4

#     # 注意：這裡把 blit 改成 False，因為我們要更新 fig.suptitle
#     anim = FuncAnimation(fig, update, frames=n_frames, blit=False, interval=1000.0/fps)

#     # Save
#     ext = filename.rsplit(".", 1)[-1].lower()
#     if ext == "mp4":
#         try:
#             anim.save(filename, writer="ffmpeg", fps=fps, dpi=100)
#         except:
#             anim.save(filename.replace(".mp4", ".gif"), writer="pillow", fps=fps)
#     else:
#         anim.save(filename, writer="pillow", fps=fps)
        
#     plt.close(fig)
#     print(f"Saved 2D animation: {filename}")


# # 傳入原始的 3D rho (Ncopy, Ly, Lx)
# animate_2d_heatmap(rho, m, p_rho, p_m, filename=f"KH_2d_sim_Lx{int(Lx)}_Ly{int(Ly)}.mp4", dnu=dnu, skip=4, fps=10)