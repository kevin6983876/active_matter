import numpy as np
from scipy.optimize import minimize
from scipy.integrate import trapezoid
import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as sp_fft
import time
start_time = time.time()

PI = math.pi


##############################
""" DEFINE FUNCTIONS """
###############################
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
    rho3 = rho.reshape(-1, Ly, Lx)
    m3   = m.reshape(-1, Ly, Lx)
    pr3  = p_rho.reshape(-1, Ly, Lx)
    pm3  = p_m.reshape(-1, Ly, Lx)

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


from scipy.interpolate import CubicSpline

def get_exact_derivatives(s_array, field_1d):
    """
    使用三次樣條插值來獲取極度精確的時間導數，
    消除中央差分在陡峭峰值處的低估誤差。
    """
    # 對時間軸 s 建立三次樣條函數
    cs = CubicSpline(s_array, field_1d, axis=0)
    # 直接回傳解析的一階導數
    return cs.derivative(1)(s_array)
def Lagrangian_KH_1D(Pe, s, rho, m, p_rho, p_m):
    """
    L = sum( rhoDot*p_rho + mDot*p_m ) - H
    All inputs: (Ncopy, Ly*Lx)
    Returns L per slice: shape (Ncopy,)
    """
    # rhoDot = (np.roll(rho, -1, axis=0) - np.roll(rho, 1, axis=0)) / (2*ds)
    # mDot   = (np.roll(m,   -1, axis=0) - np.roll(m,   1, axis=0)) / (2*ds)

    # rhoDot[0, :]     = (np.roll(rho, -1, axis=0) - rho)[0, :] / ds
    # rhoDot[Ncopy-1,:]= (-np.roll(rho, 1, axis=0) + rho)[Ncopy-1, :] / ds
    # mDot[0, :]       = (np.roll(m, -1, axis=0) - m)[0, :] / ds
    # mDot[Ncopy-1,:]  = (-np.roll(m, 1, axis=0) + m)[Ncopy-1, :] / ds
    rhoDot = get_exact_derivatives(s, rho)
    mDot = get_exact_derivatives(s, m)

    Ham = Hamiltonian_KH_1D(Pe, rho, m, p_rho, p_m)
    kin = np.sum(rhoDot * p_rho + mDot * p_m, axis=1)
    return kin - Ham


start_time = time.time()
resume_file = "KHcheckpoints/instanton_Pe6_0.55_nucleation/checkpoint1_3_6_2.npz"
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
rho_0 = np.round(np.mean(rho.real),2)
dnu = Tmax/Ncopy
r = dtau/dnu
s_array = np.linspace(0,Tmax,Ncopy)
rho_reverse = rho[::-1,:,:]
m_reverse = m[::-1,:,:]

# ==========================================
# 步驟 1：準備「倒轉的」Nucleation 路徑 (數值試探解)
# 假設你跑出來的 nucleation 結果是 rho_nuc, m_nuc
# ==========================================
# 時間倒放
rho_guess = rho_reverse.reshape(Ncopy, -1)
# 時間倒放時，極化向量/通量必須反轉方向！
m_guess = m_reverse.reshape(Ncopy, -1)

# ==========================================
# 步驟 2：使用你的 CubicSpline 計算精確的時間導數
# ==========================================
rho_dot = get_exact_derivatives(s_array, rho_guess)
m_dot = get_exact_derivatives(s_array, m_guess)

# 準備儲存每個時間切片的最佳 L
Ncopy = rho_guess.shape[0]
Nspace = rho_guess.shape[1] # Ly * Lx
L_max_array = np.zeros(Ncopy)

# 💡 [新增] 準備儲存最佳化出來的 p_rho 和 p_m
p_rho_opt_array = np.zeros_like(rho_guess)
p_m_opt_array = np.zeros_like(m_guess)

# 初始化 p 的猜測值
p_opt = np.zeros(2 * Nspace)

print("開始計算 Reversed Path 的 Action 上限...")

# ==========================================
# 步驟 3：逐一時間切片 (slice) 尋找讓 L 最大的 p
# ==========================================
for i in range(Ncopy):
    # 為了能套用你原本的函數，保持第一維 Ncopy=1 的形狀
    r_slice  = rho_guess[i:i+1, :]
    m_slice  = m_guess[i:i+1, :]
    rd_slice = rho_dot[i:i+1, :]
    md_slice = m_dot[i:i+1, :]
    
    # 定義 SciPy 的目標函數 (我們要 maximize L，所以 minimize -L)
    def objective_L(p_flat):
        # 拆解出 p_rho 和 p_m，並恢復 (1, Ly*Lx) 形狀
        pr_slice = p_flat[:Nspace].reshape(1, Nspace)
        pm_slice = p_flat[Nspace:].reshape(1, Nspace)
        
        # 呼叫你寫好的 Hamiltonian (回傳的是 array，取 [0] 拿數值)
        H_val = Hamiltonian_KH_1D(Pe, r_slice, m_slice, pr_slice, pm_slice)[0]
        
        # 計算 kin = p_rho * dot_rho + p_m * dot_m
        kin_val = np.sum(rd_slice * pr_slice + md_slice * pm_slice, axis=1)[0]
        
        # L = kin - H
        L_val = kin_val - H_val
        return -L_val # 回傳負值供 minimize 使用

    # 執行數值最佳化 (L-BFGS-B 處理這類有很多變數的問題非常快)
    # 我們把上一個時間點找到的 p_opt 當作下一個時間點的初始猜測，可以大幅加速收斂！
    res = minimize(objective_L, p_opt, method='L-BFGS-B', options={'disp': False})
    
    # 更新 p_opt 給下一步當初始值
    p_opt = res.x
    L_max_array[i] = -res.fun
    # 💡 [新增] 記錄這個切片算出來的最佳 p_rho 與 p_m
    p_rho_opt_array[i, :] = p_opt[:Nspace]
    p_m_opt_array[i, :] = p_opt[Nspace:]
    
    if i % 10 == 0:
        print(f"Slice {i}/{Ncopy} completed, Max L = {L_max_array[i]:.6f}")
        print(f"Time taken: {time.time() - start_time:.2f} seconds")
# ==========================================
# 步驟 4：沿著時間/弧長 s 積分，算出總 Action
# ==========================================
# 使用 scipy 的梯形積分
Action_upper_bound = trapezoid(L_max_array, s_array)
print("========================================")
print(f"成功！Reversed Nucleation Path 的 Action 上限 = {Action_upper_bound:.6f}")
print("========================================")

rho_final_3d = rho_guess.reshape(Ncopy, Ly, Lx)
m_final_3d   = m_guess.reshape(Ncopy, Ly, Lx)
pr_final_3d  = p_rho_opt_array.reshape(Ncopy, Ly, Lx)
pm_final_3d  = p_m_opt_array.reshape(Ncopy, Ly, Lx)

# 建立存檔檔名 (自動標註 Ly 與算出的 Action)
save_filename = f"reverse_path/Ly{Ly}_Pe{Pe}_h{h:.2f}_N{Ncopy}_Tmax{int(Tmax)}_rho{rho_0:.2f}.npz"

np.savez(save_filename,
         rho=rho_final_3d,
         m=m_final_3d,
         p_rho=pr_final_3d,
         p_m=pm_final_3d,
         L_array=L_max_array,
         s_array=s_array,
         Action=Action_upper_bound,
         Ncopy=Ncopy,
         Lx=Lx, Ly=Ly, Pe=Pe, Tmax=Tmax,
         dtau=dtau,
         h=h)

print(f"🎉 完整的 4-field 蒸發猜測路徑已成功儲存至: {save_filename}")

print(f"Time taken: {time.time() - start_time:.2f} seconds")