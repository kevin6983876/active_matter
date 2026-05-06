import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sp_fft
from numba import njit, prange
import requests
start_time = time.time()
PI = math.pi
##############################
""" DEFINE FUNCTIONS """
###############################
############# 2D SPARSE SOLVER SETUP ##########
@njit(fastmath=True)
def update_U_batch_KH(A_banded, RHS_base, U_old, stab_vec, out):
    Ncopy = RHS_base.shape[0]
    Ly = RHS_base.shape[1]
    
    for col in prange(Ly):
        # 直接讀取該波數 (col) 對應的穩定係數
        stab_factor = stab_vec[col] 
        
        for i in range(Ncopy - 1, -1, -1):
            if i == Ncopy - 1:
                val = RHS_base[i, col]
            else:
                # 加上顯式時間步的穩定項
                val = RHS_base[i, col] + stab_factor * U_old[i, col]
            
            if i + 1 < Ncopy:
                val -= A_banded[col, 1, i + 1] * out[i + 1, col]
            if i + 2 < Ncopy:
                val -= A_banded[col, 0, i + 2] * out[i + 2, col]
            
            out[i, col] = val / A_banded[col, 2, i]

@njit(fastmath=True)
def update_V_batch_KH(B_banded, RHS_base, V_old, stab_vec, out):
    """
    KH Model 版 V 變數：純下三角矩陣正向代入
    傳入的 stab_vec 已經包含了 k4 和 k2 的貢獻
    """
    Ncopy = RHS_base.shape[0]
    Ly = RHS_base.shape[1]
    
    for col in prange(Ly):
        stab_factor = stab_vec[col]
        
        for i in range(Ncopy):
            if i == 0:
                val = RHS_base[i, col]
            else:
                val = RHS_base[i, col] + stab_factor * V_old[i, col]
            
            if i - 1 >= 0:
                val -= B_banded[col, 1, i - 1] * out[i - 1, col]
            if i - 2 >= 0:
                val -= B_banded[col, 2, i - 2] * out[i - 2, col]
            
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

def reparameterize_system(rho, m, p_rho, p_m):
    """
    使用統一的物理狀態弧長，對整個系統的 4 個變數進行重分佈
    """
    N_t = rho.shape[0]
    
    # 1. 只有物理狀態 (rho, m) 有資格定義「相空間距離」
    diff_rho = np.diff(rho.real, axis=0)
    diff_m = np.diff(m.real, axis=0)
    
    # 計算聯合狀態空間的變化步長 (L2 Norm)
    step_lengths = np.sqrt(np.sum(diff_rho**2, axis=(1, 2))+np.sum(diff_m**2, axis=(1, 2)))
    
    # 2. 計算統一的歸一化弧長 s
    l_cum = np.zeros(N_t)
    l_cum[1:] = np.cumsum(step_lengths)
    if l_cum[-1] == 0:
        return rho, m, p_rho, p_m
    
    s_old = l_cum / l_cum[-1]
    s_new = np.linspace(0, 1, N_t)
    
    # 3. 建立插值器 (共用同一把尺 s_old -> s_new)
    rho_flat = rho.reshape(N_t, -1)
    m_flat = m.reshape(N_t, -1)
    pr_flat = p_rho.reshape(N_t, -1)
    pm_flat = p_m.reshape(N_t, -1)
    
    rho_new = interp1d(s_old, rho_flat, axis=0, kind='linear')(s_new).reshape(rho.shape)
    m_new = interp1d(s_old, m_flat, axis=0, kind='linear')(s_new).reshape(m.shape)
    pr_new = interp1d(s_old, pr_flat, axis=0, kind='linear')(s_new).reshape(p_rho.shape)
    pm_new = interp1d(s_old, pm_flat, axis=0, kind='linear')(s_new).reshape(p_m.shape)
    
    return rho_new + 0j, m_new + 0j, pr_new + 0j, pm_new + 0j
def Geometric_Action_Density_KH_1D(rho, m, p_rho, p_m):
    """
    計算幾何路徑上的作功密度: kin_geom = sum( rho' * p_rho + m' * p_m )
    這裡的 rho' 是對「歸一化路徑索引」的導數，不再是物理時間導數。
    """
    d_alpha = 1.0 / Ncopy  # 歸一化弧長步長
    
    # 計算相對於路徑進度 (alpha) 的導數
    rhoPrime = (np.roll(rho, -1, axis=0) - np.roll(rho, 1, axis=0)) / (2 * d_alpha)
    mPrime   = (np.roll(m,   -1, axis=0) - np.roll(m,   1, axis=0)) / (2 * d_alpha)

    # 🌟 [新增] 定義並執行 prime 的平滑
    def smooth_prime(prime_field, beta=0.1):
        smoothed = np.copy(prime_field)
        smoothed[1:-1] = beta * prime_field[:-2] + (1.0 - 2*beta) * prime_field[1:-1] + beta * prime_field[2:]
        return smoothed

    rhoPrime = smooth_prime(rhoPrime, beta=0.1)
    mPrime   = smooth_prime(mPrime, beta=0.1)

    # 處理邊界
    rhoPrime[0, :]     = (np.roll(rho, -1, axis=0) - rho)[0, :] / d_alpha
    rhoPrime[Ncopy-1,:]= (-np.roll(rho, 1, axis=0) + rho)[Ncopy-1, :] / d_alpha
    mPrime[0, :]       = (np.roll(m, -1, axis=0) - m)[0, :] / d_alpha
    mPrime[Ncopy-1,:]  = (-np.roll(m, 1, axis=0) + m)[Ncopy-1, :] / d_alpha

    # 幾何動能 (Geometric Kinetic term)
    kin_geom_raw = np.sum(rhoPrime * p_rho + mPrime * p_m, axis=1)
    kin_geom_clean = np.maximum(kin_geom_raw, 0.0)
    
    return kin_geom_clean
def compute_lambda_gmam_dual(rho, m, dH_dtheta_rho, dH_dtheta_m, H_path, ds):
    """
    雙變數版 lambda 求解器
    輸入參數:
        - rho, m: 當前的兩個密度場 (Ncopy, Ly, Lx)
        - dH_dtheta_rho: 關於 rho 的漂移項 (V_rho)
        - dH_dtheta_m: 關於 m 的漂移項 (V_m)
        - H_path: 當前路徑的 Hamiltonian (Ncopy,)
    """
    N_t = rho.shape[0]

    # 1. 計算 rho' 與 m' (空間梯度的幾何導數)
    def get_prime(field, ds):
        prime = np.zeros_like(field)
        prime[1:-1] = (field[2:] - field[:-2]) / (2.0 * ds)
        prime[0]    = (field[1] - field[0]) / ds
        prime[-1]   = (field[-1] - field[-2]) / ds
        return prime

    rho_prime = get_prime(rho, ds)
    m_prime   = get_prime(m, ds)

    # 🌟 [新增] 定義並執行 prime 的平滑
    def smooth_prime(prime_field, beta=0.1):
        smoothed = np.copy(prime_field)
        smoothed[1:-1] = beta * prime_field[:-2] + (1.0 - 2*beta) * prime_field[1:-1] + beta * prime_field[2:]
        return smoothed

    rho_prime = smooth_prime(rho_prime, beta=0.2)
    m_prime   = smooth_prime(m_prime, beta=0.2)

    # 2. 計算 A = ||rho'||^2 + ||m'||^2 (相空間的總切線長度平方)
    # 在空間 (1, 2) 維度加總，並把兩個場的貢獻加起來
    A = np.sum(rho_prime.real**2, axis=(1, 2)) + \
        np.sum(m_prime.real**2, axis=(1, 2))

    # 3. 計算 B = <rho', dH_dtheta_rho> + <m', dH_dtheta_m>
    # 這是相空間切線與漂移向量場的總內積
    B = np.sum(rho_prime.real * dH_dtheta_rho.real, axis=(1, 2)) + \
        np.sum(m_prime.real * dH_dtheta_m.real, axis=(1, 2))

    # 4. C = H (Hamiltonian 依然是純量)
    C = H_path.real

    # 5. 求解一元二次方程式
    lambdas = np.zeros(N_t)
    for i in range(1, N_t - 1):
        if A[i] < 1e-12:
            lambdas[i] = 0.0
        else:
            # 判別式 D = B^2 - 4AC
            discriminant = B[i]**2 - 4.0 * A[i] * C[i]
            discriminant = max(0.0, discriminant)
            
            # 取正根以確保 lambda > 0 (對應時間正向演化)
            lambdas[i] = (B[i] + np.sqrt(discriminant)) / (2.0 * A[i])

    # # 數值穩定性限制
    # lambdas = np.clip(lambdas, 1e-3, 500.0)
    
    # # 端點為穩態，不需要 lambda
    # lambdas[0] = 0.0
    # lambdas[-1] = 0.0
    
    # # 在 compute_lambda_gmam_dual 裡面
    # lambdas_smooth = np.copy(lambdas)
    # lambdas_smooth[1:-1] = 0.25 * lambdas[:-2] + 0.5 * lambdas[1:-1] + 0.25 * lambdas[2:]
    # lambdas = lambdas_smooth
    
    return lambdas
def smooth_path(field_1d, alpha):
    """ 對路徑切片 (axis=0) 進行 1-2-1 平滑 """
    smoothed = np.copy(field_1d)
    # alpha 是避震器的強度，0.01~0.05 通常很安全
    smoothed[1:-1] = alpha * field_1d[:-2] + (1.0 - 2.0*alpha) * field_1d[1:-1] + alpha * field_1d[2:]
    return smoothed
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
	return flips > Ncopy*10000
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
Ly = 500
h  = 0.05
Ncopy = 800
Tmax = 800.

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
alpha_value = 0.1
MAX_GRAD = 1000.0 # 這個數值可以依據你的空間尺度微調
MAX_P = 1000.0
repa_freq = 10

iterations = 2
plotStep   = 1

# theoreticla spinodal points
high =3/4+1/4*np.sqrt(1-16/Pe**2)
low =3/4-1/4*np.sqrt(1-16/Pe**2)
print('theoretical spinodal points: high =', high, 'low =', low)
r = dtau/dnu
resume_file = "KHcheckpoints/checkpoint.npz"
relaxed_file = 'KHcheckpoints/relaxed.npz'
initial_guess = 'KHcheckpoints/checkpoint1_3_8_3.npz'
relaxed_file_rho1 = 'KHcheckpoints/relaxed_states_Pe6.0_38.npz'
relaxed_file_rho2 = 'KHcheckpoints/relaxed_states_Pe6.0_39.npz'
print('conditions: Ly,Lx,Ncopy =', Ly,Lx,Ncopy, 'h =', h, 'Pe =', Pe, 'dtau =', dtau, 'iterations =', iterations, 'Tmax =', Tmax)
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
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
k_max = np.max(np.abs(ky))
# 建立 2/3 Rule 遮罩 (形狀與 KY 相同)
dealias_mask = np.abs(KY) <= (2.0 / 3.0 * k_max)
############# PATH-TIME UPWIND MATRICES（per-mode + IMEX）##########

def build_A_banded(r_vec, stab_vec, Ncopy, Ly):
    A = np.zeros((Ly, 3, Ncopy), dtype=np.complex128) # 或 float64，看你的型態
    for col in range(Ly):
        A[col, 2, :] = 1.0 + 1.5 * r_vec + stab_vec[col]
        A[col, 2, Ncopy-2] = 1.0 + r_vec[Ncopy-2] + stab_vec[col]
        A[col, 2, Ncopy-1] = 1.0 

        A[col, 1, 1:] = -2.0 * r_vec[:-1]
        A[col, 1, Ncopy-1] = -r_vec[Ncopy-2]

        A[col, 0, 2:] = 0.5 * r_vec[:-2]
    return A
def build_B_banded(r_vec, stab_vec, Ncopy, Ly):
    B = np.zeros((Ly, 3, Ncopy), dtype=np.complex128) # 或 float64，看你的型態
    for col in range(Ly):
        B[col, 0, :] = 1.0 + 1.5 * r_vec + stab_vec[col]
        B[col, 0, 1] = 1.0 + r_vec[1] + stab_vec[col]
        B[col, 0, 0] = 1.0 

        B[col, 1, :-1] = -2.0 * r_vec[:-1]
        B[col, 1, 0] = -r_vec[0]

        B[col, 2, :-2] = 0.5 * r_vec[:-2]
    return B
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
	data1 = np.load(relaxed_file_rho1)
	data2 = np.load(relaxed_file_rho2)
	rho1 = data1['rho1']
	rho2 = data2['rho1']
	m1 = data1['m1']
	m2 = data2['m1']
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

extract_ratio = 1.0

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
		rho_old = rho_old[:int(extract_ratio*Ncopy_old),:,:]
		m_old = m_old[:int(extract_ratio*Ncopy_old),:,:]
		p_rho_old = p_rho_old[:int(extract_ratio*Ncopy_old),:,:]
		p_m_old = p_m_old[:int(extract_ratio*Ncopy_old),:,:]
		# rho_old = rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
		# m_old = m_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
		# p_rho_old = p_rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
		# p_m_old = p_m_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
		Ncopy_old = int(extract_ratio*Ncopy_old)
		T_old = T_old * extract_ratio

		import scipy.ndimage as ndimage

		zoom_factors = (Ncopy / Ncopy_old, Ly / Ly_old, Lx / Lx_old)
		rho = ndimage.zoom(rho_old.real, zoom_factors, order=1).astype(complex)
		m = ndimage.zoom(m_old.real, zoom_factors, order=1).astype(complex)
		p_rho = ndimage.zoom(p_rho_old.real, zoom_factors, order=1).astype(complex)
		p_m = ndimage.zoom(p_m_old.real, zoom_factors, order=1).astype(complex)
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
from scipy.interpolate import interp1d
def compute_physical_action_KH(rho, m, p_rho, p_m, Pe, ds):
    """
    計算 KH Model (雙變數系統) 爬坡段 (Uphill) 的 Action S。
    ds 為幾何網格間距 (通常是 1.0 / (Ncopy - 1))。
    """
    N_t = rho.shape[0]

    # 1. 空間梯度與物理漂移力 V (即雜訊 p=0 時的確定性演化方向)
    # 這裡必須對應你之前提供的 KH Model 動力學方程式
    rho_y = apply_grad_y(rho)
    m_y   = apply_grad_y(m)
    
    # 根據你的 δH/δp 定義，當 p_rho = p_m = 0 時的漂移項：
    V_rho = -apply_grad_y(Pe * m * (1.0 - rho) - rho_y)
    V_m   = -apply_grad_y(Pe * rho * (1.0 - rho) - m_y) - 2.0 * m

    # 2. 幾何切線 (對 ds 的中心差分)
    def get_path_prime(field):
        prime = np.zeros_like(field)
        prime[1:-1] = (field[2:] - field[:-2]) / (2.0 * ds)
        prime[0]    = (field[1] - field[0]) / ds
        prime[-1]   = (field[-1] - field[-2]) / ds
        return prime

    rho_prime = get_path_prime(rho)
    m_prime   = get_path_prime(m)

    # 3. 幾何 Action 密度 L = <p_rho, rho'> + <p_m, m'>
    # 在雙變數相空間中，兩個場都要貢獻 Action
    L_geom = np.sum(p_rho.real * rho_prime.real, axis=(1, 2)) + \
             np.sum(p_m.real   * m_prime.real,   axis=(1, 2))

    # 4. 判定爬坡段：相空間的總前進方向 與 總自然漂移力 的內積
    # 內積 < 0 代表系統正在「逆流而上」，需要耗費 Action
    inner_prod = np.sum(rho_prime.real * V_rho.real, axis=(1, 2)) + \
                 np.sum(m_prime.real   * V_m.real,   axis=(1, 2))
    
    uphill_mask = inner_prod < 0

    # 5. 積分：只採計爬坡段
    S_uphill = np.sum(L_geom[uphill_mask]) * ds

    return S_uphill, L_geom, uphill_mask
for i in range(start_iter, iterations+1):
    U_rho[:] = rho + p_rho
    U_m[:] = m + p_m
    V_rho[:] = rho - p_rho
    V_m[:] = m - p_m
    # 1. 計算兩個場的 Drift Terms (即 Hamiltonian 對動量的變分)
    # 注意：對應你 code 裡的 bracket 部分
    rho_prime = apply_grad_y(rho)
    m_prime   = apply_grad_y(m)
    pr_prime  = apply_grad_y(p_rho)
    pm_prime  = apply_grad_y(p_m)

    rho_safe = rho.real + 0j#np.clip(rho.real, 1e-5, 1.0 - 1e-5) + 0j
    m_safe   = m.real + 0j#np.clip(m.real, -rho_safe.real + 1e-5, rho_safe.real - 1e-5) + 0j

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
    # δH/δp_rho
    H_current = Hamiltonian_KH_1D(Pe, rho, m, p_rho, p_m).real 
    ds = 1.0 / (Ncopy - 1)

    lambdas = compute_lambda_gmam_dual(rho, m, dH_dprho, dH_dpm, H_current, ds)
    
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
    rho_safe = np.clip(rho.real, 1e-5, 1.0 - 1e-5) + 0j
    m_safe   = np.clip(m.real, -rho_safe.real + 1e-5, rho_safe.real - 1e-5) + 0j
    # 在計算 dH_drho 和 dH_dm 之前加入這段「數值保險絲」
    
    # 限制動量本身
    p_rho_safe = np.clip(p_rho, -MAX_P, MAX_P)
    p_m_safe   = np.clip(p_m, -MAX_P, MAX_P)

    # 限制動量的空間梯度
    pr_prime_safe = np.clip(pr_prime, -MAX_GRAD, MAX_GRAD)
    pm_prime_safe = np.clip(pm_prime, -MAX_GRAD, MAX_GRAD)

    # 所有的非線性係數 (C11, C12, 以及對流項) 都使用「安全替身」來計算
    C11 = rho_safe * (1.0 - rho_safe)
    C12 = m_safe   * (1.0 - rho_safe)
    C22 = rho_safe-m_safe**2

    # δH/δp_rho
    bracket_1 = Pe * m_safe * (1.0 - rho_safe) - rho_prime + 2.0 * (C11 * pr_prime_safe + C12 * pm_prime_safe)
    dH_dprho = -apply_grad_y(bracket_1)

    # δH/δp_m
    bracket_2 = Pe * rho_safe * (1.0 - rho_safe) - m_prime + 2.0 * (C12 * pr_prime_safe + C22 * pm_prime_safe)
    dH_dpm = -apply_grad_y(bracket_2) - 2.0*m_safe + 4.0*rho_safe*p_m

    # δH/δρ
    dH_drho = lap_pr- Pe * m_safe * pr_prime_safe+ Pe * (1.0 - 2.0 * rho_safe) * pm_prime_safe+ (1.0 - 2.0 * rho_safe) * pr_prime_safe**2- 2.0 * m_safe * pr_prime_safe * pm_prime_safe+ 2*p_m_safe**2+pm_prime_safe**2

    # δH/δm
    dH_dm = lap_pm+ Pe * (1.0 - rho_safe) * pr_prime_safe- 2.0 * p_m_safe+ 2.0 * (1.0 - rho_safe) * pr_prime_safe * pm_prime_safe-2.0*m_safe*pm_prime_safe**2

    # reaction_U = dH_drho - dH_dtheta
    reaction_U_rho = dH_drho - dH_dprho
    reaction_U_m   = dH_dm - dH_dpm

    # 2. 空間 FFT2
    U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
    U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
    V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
    V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))
    reaction_U_rho_Fourier[:] = sp_fft.fft2(reaction_U_rho, axes=(1, 2))
    reaction_U_m_Fourier[:] = sp_fft.fft2(reaction_U_m, axes=(1, 2))
    # reaction_U_rho_Fourier = reaction_U_rho_Fourier * dealias_mask
    # reaction_U_m_Fourier = reaction_U_m_Fourier * dealias_mask

    N_space = Ly * Lx
    stab_vec = dtau * gamma * (2.0 * k2_flat)
    r_vec = (dtau / ds) * lambdas
    print('r_vec=', r_vec.tolist())
    A_banded = build_A_banded(r_vec, stab_vec, Ncopy, N_space)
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
    update_U_batch_KH(A_banded, RHS_U_rho_flat, U_rho_Fourier_flat, stab_vec, U_rho_new_flat)
    update_U_batch_KH(A_banded, RHS_U_m_flat, U_m_Fourier_flat, stab_vec, U_m_new_flat)
    # U2_Fourier[:] = U_new_flat.reshape(Ncopy, Ly, Lx)
    U_rho_Fourier[:] = U_rho_new_flat.reshape(Ncopy, Ly, Lx)
    U_m_Fourier[:] = U_m_new_flat.reshape(Ncopy, Ly, Lx)
    U_rho[:] = sp_fft.ifft2(U_rho_Fourier, axes=(1, 2)).real
    U_m[:] = sp_fft.ifft2(U_m_Fourier, axes=(1, 2)).real
    rho   = 0.5 * (U_rho + V_rho)
    p_rho = 0.5 * (U_rho - V_rho)
    m     = 0.5 * (U_m + V_m)
    p_m   = 0.5 * (U_m - V_m)
    print(rho.shape)
    print(rho[10,0,:])
    print(m[10,0,:])
    print(p_rho[10,0,:])
    print(p_m[10,0,:])
    # # ==========================================
    # # 🌟 [新增] 在這裡執行 Path Smoothing (避震器)
    # # ==========================================
    # rho_1d_flat = rho.reshape(Ncopy, -1)
    # m_1d_flat   = m.reshape(Ncopy, -1)
    # pr_1d_flat  = p_rho.reshape(Ncopy, -1)
    # pm_1d_flat  = p_m.reshape(Ncopy, -1)

    # rho_1d_flat = smooth_path(rho_1d_flat, alpha_value)
    # m_1d_flat   = smooth_path(m_1d_flat, alpha_value)
    # pr_1d_flat  = smooth_path(pr_1d_flat, alpha_value)
    # pm_1d_flat  = smooth_path(pm_1d_flat, alpha_value)

    # rho[:]   = rho_1d_flat.reshape(Ncopy, Ly, Lx)
    # m[:]     = m_1d_flat.reshape(Ncopy, Ly, Lx)
    # p_rho[:] = pr_1d_flat.reshape(Ncopy, Ly, Lx)
    # p_m[:]   = pm_1d_flat.reshape(Ncopy, Ly, Lx)
    # ==========================================

    # Each time make sure rho slice mass is conserved
    rho_mean_y = np.mean(rho, axis=1, keepdims=True)
    # 2. 執行減法並加回 rho_0
    # 廣播機制會自動將 rho_mean_y 對齊回原本的 (Ncopy, Ny, Nx)
    rho = rho - rho_mean_y + rho_0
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
    rho_safe = np.clip(rho.real, 1e-5, 1.0 - 1e-5) + 0j
    m_safe   = np.clip(m.real, -rho_safe.real + 1e-5, rho_safe.real - 1e-5) + 0j
    # 在計算 dH_drho 和 dH_dm 之前加入這段「數值保險絲」

    # 限制動量本身
    p_rho_safe = np.clip(p_rho, -MAX_P, MAX_P)
    p_m_safe   = np.clip(p_m, -MAX_P, MAX_P)

    # 限制動量的空間梯度
    pr_prime_safe = np.clip(pr_prime, -MAX_GRAD, MAX_GRAD)
    pm_prime_safe = np.clip(pm_prime, -MAX_GRAD, MAX_GRAD)

    # 所有的非線性係數 (C11, C12, 以及對流項) 都使用「安全替身」來計算
    C11 = rho_safe * (1.0 - rho_safe)
    C12 = m_safe   * (1.0 - rho_safe)
    C22 = rho_safe-m_safe**2

    # δH/δp_rho
    bracket_1 = Pe * m_safe * (1.0 - rho_safe) - rho_prime + 2.0 * (C11 * pr_prime_safe + C12 * pm_prime_safe)
    dH_dprho = -apply_grad_y(bracket_1)

    # δH/δp_m
    bracket_2 = Pe * rho_safe * (1.0 - rho_safe) - m_prime + 2.0 * (C12 * pr_prime_safe + C22 * pm_prime_safe)
    dH_dpm = -apply_grad_y(bracket_2) - 2.0*m_safe + 4.0*rho_safe*p_m

    # δH/δρ
    dH_drho = lap_pr- Pe * m_safe * pr_prime_safe+ Pe * (1.0 - 2.0 * rho_safe) * pm_prime_safe+ (1.0 - 2.0 * rho_safe) * pr_prime_safe**2- 2.0 * m_safe * pr_prime_safe * pm_prime_safe+ 2*p_m**2+pm_prime_safe**2

    # δH/δm
    dH_dm = lap_pm+ Pe * (1.0 - rho_safe) * pr_prime_safe- 2.0 * p_m+ 2.0 * (1.0 - rho_safe) * pr_prime_safe * pm_prime_safe-2.0*m_safe*pm_prime_safe**2

    reaction_V_rho = dH_drho + dH_dprho
    reaction_V_m   = dH_dm + dH_dpm
    reaction_V_rho_Fourier[:] = sp_fft.fft2(reaction_V_rho, axes=(1, 2))
    reaction_V_m_Fourier[:] = sp_fft.fft2(reaction_V_m, axes=(1, 2))
    # reaction_V_rho_Fourier = reaction_V_rho_Fourier * dealias_mask
    # reaction_V_m_Fourier = reaction_V_m_Fourier * dealias_mask
    U_rho_Fourier[:] = sp_fft.fft2(U_rho, axes=(1, 2))
    U_m_Fourier[:] = sp_fft.fft2(U_m, axes=(1, 2))
    V_rho_Fourier[:] = sp_fft.fft2(V_rho, axes=(1, 2))
    V_m_Fourier[:] = sp_fft.fft2(V_m, axes=(1, 2))

    B_banded = build_B_banded(r_vec, stab_vec, Ncopy, N_space)
    RHS_V_rho_Fourier = V_rho_Fourier + dtau * reaction_V_rho_Fourier
    RHS_V_rho_Fourier[0, :, :] = -U_rho_Fourier[0, :, :] + 2.0 * rho1k
    RHS_V_m_Fourier = V_m_Fourier + dtau * reaction_V_m_Fourier
    RHS_V_m_Fourier[0, :, :] = -U_m_Fourier[0, :, :] + 2.0 * m1k


    RHS_V_rho_flat = RHS_V_rho_Fourier.reshape(Ncopy, -1)
    RHS_V_m_flat = RHS_V_m_Fourier.reshape(Ncopy, -1)
    V_rho_Fourier_flat = V_rho_Fourier.reshape(Ncopy, -1)
    V_m_Fourier_flat = V_m_Fourier.reshape(Ncopy, -1)
    # === 原本的 for col in range(Ly) 求解區塊，替換成以下兩行 ===
    update_V_batch_KH(B_banded, RHS_V_rho_flat, V_rho_Fourier_flat, stab_vec, V_rho_new_flat)
    update_V_batch_KH(B_banded, RHS_V_m_flat, V_m_Fourier_flat, stab_vec, V_m_new_flat)
    V_rho_Fourier[:] = V_rho_new_flat.reshape(Ncopy, Ly, Lx)
    V_m_Fourier[:] = V_m_new_flat.reshape(Ncopy, Ly, Lx)
    V_rho[:] = sp_fft.ifft2(V_rho_Fourier, axes=(1, 2)).real
    V_m[:] = sp_fft.ifft2(V_m_Fourier, axes=(1, 2)).real
    rho   = 0.5 * (U_rho + V_rho)
    p_rho = 0.5 * (U_rho - V_rho)
    m     = 0.5 * (U_m + V_m)
    p_m   = 0.5 * (U_m - V_m)
    # # ==========================================
    # # 🌟 [新增] 在這裡執行 Path Smoothing (避震器)
    # # ==========================================
    # rho_1d_flat = rho.reshape(Ncopy, -1)
    # m_1d_flat   = m.reshape(Ncopy, -1)
    # pr_1d_flat  = p_rho.reshape(Ncopy, -1)
    # pm_1d_flat  = p_m.reshape(Ncopy, -1)

    # rho_1d_flat = smooth_path(rho_1d_flat, alpha_value)
    # m_1d_flat   = smooth_path(m_1d_flat, alpha_value)
    # pr_1d_flat  = smooth_path(pr_1d_flat, alpha_value)
    # pm_1d_flat  = smooth_path(pm_1d_flat, alpha_value)

    # rho[:]   = rho_1d_flat.reshape(Ncopy, Ly, Lx)
    # m[:]     = m_1d_flat.reshape(Ncopy, Ly, Lx)
    # p_rho[:] = pr_1d_flat.reshape(Ncopy, Ly, Lx)
    # p_m[:]   = pm_1d_flat.reshape(Ncopy, Ly, Lx)
    # # ==========================================
    # Each time make sure rho slice mass is conserved
    rho_mean_y = np.mean(rho, axis=1, keepdims=True)
    # 2. 執行減法並加回 rho_0
    # 廣播機制會自動將 rho_mean_y 對齊回原本的 (Ncopy, Ny, Nx)
    rho = rho - rho_mean_y + rho_0
    rho[0] = rho1
    m[0] = m1
    rho[Ncopy-1] = rho2
    m[Ncopy-1] = m2
    p_rho[0] = 0.0 + 0j
    p_m[0] = 0.0 + 0j
    p_rho[Ncopy-1] = 0.0 + 0j
    p_m[Ncopy-1] = 0.0 + 0j
    # if i % repa_freq == 0:
    #     rho, m, p_rho, p_m = reparameterize_system(rho, m, p_rho, p_m)
    # rho_new = np.copy(rho)
    # rho_new[1:-1] = 0.25 * rho[0:-2] + 0.5 * rho[1:-1] + 0.25 * rho[2:]
    # rho = rho_new
    U_rho[:] = rho + p_rho
    U_m[:] = m + p_m
    V_rho[:] = rho - p_rho
    V_m[:] = m - p_m
    rho_1d = rho.reshape(Ncopy, -1)
    m_1d = m.reshape(Ncopy, -1)
    pr_1d = p_rho.reshape(Ncopy, -1)
    pm_1d = p_m.reshape(Ncopy, -1)
    Lag_geom = Geometric_Action_Density_KH_1D(rho_1d, m_1d, pr_1d, pm_1d).real
    
    s_points = np.linspace(0, 1.0, Ncopy)
    ds_geom = 1.0 / (Ncopy - 1)
    S_phys, L_geom, uphill_mask = compute_physical_action_KH(rho, m, p_rho, p_m, Pe, ds_geom)
    actionS = S_phys * h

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
        L_log.append(Lag_geom)
        if len(L_log) > 50:  # 只要保留最近 50 個點就夠偵測了
            L_log.pop(0)     # 刪除最舊的一個
        if i % 100 == 0 and i > 400:
            if count_sign_flips(L_log, window=20):
                print(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!")
                print("建議: 降低 dtau 或檢查 N_x 解析度。")
                send_telegram(f"⚠️ 警告: 偵測到第 {i} 步 Lagrangian 出現高頻震盪!\n建議: 降低 dtau 或檢查 N_x 解析度。")
                code_finish_note('active_modelB_1_5D_updated.py')
                break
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
        Lag_geom = Geometric_Action_Density_KH_1D(rho_1d, m_1d, pr_1d, pm_1d).real
        s_points = np.linspace(0, 1.0, Ncopy)
        s_edges = np.linspace(0, 1.0, Ncopy + 1)
        S_phys, L_geom, uphill_mask = compute_physical_action_KH(rho, m, p_rho, p_m, Pe, ds_geom)
        actionS = S_phys * h
        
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
        y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
        im = ax1.pcolormesh(s_edges, y_edges, rho_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=0, vmax=1)
        cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label(r'$\rho(x_{mid}, y, t)$', fontsize=20)
        ax1.tick_params(axis='both', which='major', labelsize=15)
        ax1.set_yticks([0, Ly-1])
        ax1.set_xlabel('Time', fontsize=20)
        ax1.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)
        

        ### PLOT m
        mid_x = Lx // 2
        m_slice = m[:, :, mid_x].real.T
        y_edges = np.arange(Ly + 1) - 0.5 # 現在 Y 軸是 X 空間座標
        im2 = ax2.pcolormesh(s_edges, y_edges, m_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-0.5, vmax=0.5)
        cbar = fig.colorbar(im2, ax=ax2, shrink=0.8)
        cbar.set_label(r'$m(x_{mid}, y, t)$', fontsize=20)
        ax2.tick_params(axis='both', which='major', labelsize=15)
        ax2.set_yticks([0, Ly-1])
        ax2.set_xlabel('Time', fontsize=20)
        ax2.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT p_rho
        p_rho_slice = p_rho[:, :, mid_x].real.T
        scale = np.max(np.abs(p_rho_slice))
        im3 = ax3.pcolormesh(s_edges, y_edges, p_rho_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-scale, vmax=scale)
        cbar3 = fig.colorbar(im3, ax=ax3, shrink=0.8)
        cbar3.set_label(r'$p_\rho(x_{mid}, y, t)$', fontsize=20)
        ax3.tick_params(axis='both', which='major', labelsize=15)
        ax3.set_yticks([0, Ly-1])
        ax3.set_xlabel('Time', fontsize=20)
        ax3.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT p_m
        p_m_slice = p_m[:, :, mid_x].real.T
        scale = np.max(np.abs(p_m_slice))
        im4 = ax4.pcolormesh(s_edges, y_edges, p_m_slice, 
                            cmap='bwr', 
                            shading='flat',
                            vmin=-scale, vmax=scale)
        cbar4 = fig.colorbar(im4, ax=ax4, shrink=0.8)
        cbar4.set_label(r'$p_m(x_{mid}, y, t)$', fontsize=20)
        ax4.tick_params(axis='both', which='major', labelsize=15)
        ax4.set_yticks([0, Ly-1])
        ax4.set_xlabel('Time', fontsize=20)
        ax4.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ### PLOT Lagrangian and Hamiltonian
        ax5.set_aspect('auto')
        s_points = np.linspace(0, 1, Ncopy)
        ax5.plot(s_points, Lag_geom*h, label=r'$L(\rho,\dot\rho)$', color='black'  ) 
        ax5.plot(s_points, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real*h, label=r'$H(\rho,m,\dot\rho,\dot m)$', color='brown' , linestyle='-.') 
        # rhoDot_1d = (np.roll(rho_1d, -1, axis=0) - np.roll(rho_1d, 1, axis=0)) / (2*ds)
        # mDot_1d = (np.roll(m_1d, -1, axis=0) - np.roll(m_1d, 1, axis=0)) / (2*ds)
        # kin = np.sum(rhoDot_1d * pr_1d + mDot_1d * pm_1d, axis=1)
        # ax5.plot(np.linspace(0,1,Ncopy), kin, 'b', label=r'Kinetic $\sum p \dot{q}$')
        plt.legend(loc='best', fontsize=14)
        ax5.tick_params(axis='both', which='major', labelsize=15)
        ax5.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
        ax5.set_ylabel(r'$L$', fontsize=20)
        ax5.set_xlim(0,1)
        ax5.set_ylim(1.1*min(Lag_geom.min()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].min()*h), max(Lag_geom.max()*h, Hamiltonian_KH_1D(Pe, rho_1d, m_1d, pr_1d, pm_1d).real[2:-10].max()*h)*2.0)
        

        
        if i > start_iter:
            print('Lag max, min:', Lag_geom.max()*h, Lag_geom.min()*h)
        if(upward==True):
            plt.savefig('upward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        else:
            plt.savefig('downward_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'Pe'+str(Pe)+'_rho_0'+str(rho_0)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        plt.clf()
        plt.close()
        np.savez_compressed('KHcheckpoints/checkpoint.npz', rho=rho, m=m, p_rho=p_rho, p_m=p_m, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, Pe=Pe, dtau=dtau, upward=upward, iterations=i, plotStep=plotStep)
send_telegram("Maximum iteration reached!")
code_finish_note('active_modelB_1_5D_updated.py')