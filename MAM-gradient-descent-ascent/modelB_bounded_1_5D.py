import math
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy import fft as sp_fft
from scipy.linalg import solve_triangular, solve_banded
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

def calculate_free_energy(rho_2d, h, D):
    """
    計算單一時間點的總自由能 F
    rho_2d: (Ly, Lx) 陣列
    """
    # 1. 體積勢能密度: f_bulk = w (rho-rho_lo)^2 (rho-rho_hi)^2
    f_bulk = w_energy * (rho_2d - rho_lo)**2 * (rho_2d - rho_hi)**2

    # 2. 梯度能量密度: f_grad = (D/2) * |grad rho|^2
    rho_flat = rho_2d.reshape(-1)
    lap_rho_flat = Lap_Matrix.dot(rho_flat)
    lap_rho_2d = lap_rho_flat.reshape(rho_2d.shape)

    f_grad = -0.5 * D * rho_2d * lap_rho_2d

    # 3. 空間積分
    F_total = np.sum(f_bulk + f_grad) * (h)
    return F_total.real

def calculate_free_energy_path(rho_path, h, D):
    """
    計算整條路徑上每一個時間點的自由能
    rho_path: (Ncopy, Ly, Lx) 陣列
    """
    N_steps = rho_path.shape[0]
    F_history = np.zeros(N_steps)

    for t in range(N_steps):
        current_rho = rho_path[t].real
        F_history[t] = calculate_free_energy(current_rho, h, D)

    return F_history

############# 2D SPARSE SOLVER SETUP ##########
def build_rect_2d_laplacian(Nx, Ny, h):
    def make_1d_diff_matrix(N):
        vals = [np.ones(N), -2*np.ones(N), np.ones(N)]
        offsets = [-1, 0, 1]
        Dmat = sparse.diags(vals, offsets, shape=(N, N)).tolil()
        Dmat[0, N-1] = 1
        Dmat[N-1, 0] = 1
        return sparse.csr_matrix(Dmat)

    Dx = make_1d_diff_matrix(Nx)
    Dy = make_1d_diff_matrix(Ny)

    Ix = sparse.identity(Nx)
    Iy = sparse.identity(Ny)

    if Nx == 1:
        return Dy / (h**2)
    if Ny == 1:
        return Dx / (h**2)
    else:
        Lap2D = sparse.kron(Dx, Iy) + sparse.kron(Ix, Dy)
        return Lap2D / (h**2)

def apply_lap_2d(field):
    # 完全捨棄有限差分矩陣，改用絕對精準的傅立葉頻域計算 Laplacian
    # field 的形狀為 (N_current, Ly, Lx)
    field_k = sp_fft.fft2(field, axes=(1, 2))
    lap_k = -k2_2d * field_k
    return sp_fft.ifft2(lap_k, axes=(1, 2)).real

def Hamiltonian(h, rho, theta):
    # rho, theta: (Ncopy, Ly*Lx) 
    rho_3d = rho.reshape(Ncopy, Ly, Lx)
    theta_3d = theta.reshape(Ncopy, Ly, Lx)
    
    # 1. 計算拉普拉斯與化學勢
    lap_rho = apply_lap_2d(rho_3d)
    df_drho = (
        2.0 * w_energy
        * (rho_3d - rho_lo) * (rho_3d - rho_hi) * (2.0 * rho_3d - rho_lo - rho_hi)
    )
    mu = -D * lap_rho + df_drho
    
    # 計算退化遷移率 M
    M = D * rho_3d * (1.0 - rho_3d)
    
    # 2. 在頻域計算 mu 與 theta 的「空間梯度」
    mu_k = sp_fft.fft2(mu, axes=(1, 2))
    grad_mu_x = sp_fft.ifft2(1j * KX * mu_k, axes=(1, 2)).real
    grad_mu_y = sp_fft.ifft2(1j * KY * mu_k, axes=(1, 2)).real
    
    theta_k = sp_fft.fft2(theta_3d, axes=(1, 2))
    grad_theta_x = sp_fft.ifft2(1j * KX * theta_k, axes=(1, 2)).real
    grad_theta_y = sp_fft.ifft2(1j * KY * theta_k, axes=(1, 2)).real
    
    # 3. 核心：以「梯度內積」組裝 Hamiltonian 密度
    # (a) 確定性項: - M * (∇θ · ∇μ)  <-- 取代原本的 θ * div(M ∇μ)
    det_density = -M * (grad_mu_x * grad_theta_x + grad_mu_y * grad_theta_y)
    
    # (b) 雜訊擾動項: + 0.5 * aa * M * |∇θ|^2  <-- 取代原本錯誤的 -0.5*aa*M*θ*∇²θ
    noise_density = 0.5 * aa * M * (grad_theta_x**2 + grad_theta_y**2)
    
    # 4. 空間積分
    H = np.sum(det_density + noise_density, axis=(1, 2))
    
    return H

def Lagrangian(h, ds, rho, theta): #return an array of size Ncopy, axis=1 sums the colums
    rhoDot      = (np.roll(rho,-1,axis=0) - np.roll(rho,1,axis=0))/(2*ds)
    rhoDot[0,:] = (np.roll(rho,-1,axis=0) - rho)[0,:] /(ds)
    rhoDot[Ncopy-1,:] = (-np.roll(rho,1,axis=0) + rho)[Ncopy-1,:]/(ds)
    Ham = Hamiltonian(h, rho, theta)
    L =  np.sum( rhoDot * theta, axis=1 ) - Ham
    return L

def Lagrangian_Theo(h, rho, theta):
    # rho, theta: (Ncopy, Ly*Lx)
    rho_3d = rho.reshape(Ncopy, Ly, Lx)
    theta_3d = theta.reshape(Ncopy, Ly, Lx)
    lap_theta = apply_lap_2d(theta_3d)
    L_density = -0.5 * aa * rho_3d * (1.0 - rho_3d) * theta_3d * lap_theta
    return np.sum(L_density, axis=(1, 2))



################################
""" Start MAM """
##############################

Lx = 1
Ly = 240
h  = 0.5
Ncopy =100
Tmax = 8000.
w = 40 # width of the interface
d = 40 # distance from the center of the initial state to the center of the final state

s = np.linspace(0,Tmax,Ncopy)
ds  = s[1]-s[0]
dnu = s[1]-s[0]
aa = 2.   #noise amplitude
previous_data = False
reverse_path = False
early_time_pad = False
extract_ratio = 1.0
pad_ratio = 0.0


upward = True # hetero (stripe) -> homogeneous rho_0
D     = 1

# Double-well minima at rho_lo and rho_hi (M > 0 at equilibria, M->0 at 0 and 1)
rho_lo = 0.2
rho_hi = 0.8
w_energy = 1.0  # barrier height; w ~ 1.929 matches peak 1/64 of old 0-1 well

solRho = np.array([rho_lo, 0.5, rho_hi]) # sparse, spinodal, dense

dtau = 0.5

iterations = 40000
plotStep   = 10

r = dtau/dnu
initial_guess = "checkpoints/modelB_bounded/checkpoint4.npz"
resume_file = "checkpoints/modelB_bounded/checkpoint6.npz"
relaxed_file = 'checkpoints/modelB_bounded/relaxed3.npz'
print('conditions (bounded CH): Ly,Lx,Ncopy =', Ly,Lx,Ncopy, 'h =', h, 'D =', D,
      'rho_lo =', rho_lo, 'rho_hi =', rho_hi, 'w =', w_energy,
      'dtau =', dtau, 'iterations =', iterations, 'Tmax =', Tmax)
# === IMEX 穩定化（對應 modified 的 k4、gamma）===
gamma = 2.0
kx = 2 * PI * sp_fft.fftfreq(Lx, d=h)
ky = 2 * PI * sp_fft.fftfreq(Ly, d=h)
if np.isscalar(kx) or kx.size == 1:
    kx = np.atleast_1d(kx)
if np.isscalar(ky) or ky.size == 1:
    ky = np.atleast_1d(ky)
KY, KX = np.meshgrid(ky, kx, indexing='ij')
k2_2d = KX**2 + KY**2
k4_2d = k2_2d**2
k4_flat = k4_2d.ravel()
k2_flat = k2_2d.ravel()

############# PATH-TIME UPWIND MATRICES（per-mode + IMEX）##########
N_space = Ly * Lx
A_banded = np.zeros((N_space, 3, Ncopy))
B_banded = np.zeros((N_space, 3, Ncopy))

for col in range(N_space):
    stab = dtau * gamma * (D * k4_flat[col] + 2.0 * k2_flat[col])
    A_banded[col, 2, :] = 1. + 3*r/2. + stab
    A_banded[col, 2, Ncopy-2] = 1. + r + stab
    A_banded[col, 2, Ncopy-1] = 1.

    A_banded[col, 1, 1:] = -2*r
    A_banded[col, 1, Ncopy-1] = -r

    A_banded[col, 0, 2:] = r/2.

    B_banded[col, 0, :] = 1. + 3*r/2. + stab
    B_banded[col, 0, 1] = 1. + r + stab
    B_banded[col, 0, 0] = 1.0

    B_banded[col, 1, :-1] = -2*r
    B_banded[col, 1, 0] = -r

    B_banded[col, 2, :-2] = r/2.

Lap_Matrix = build_rect_2d_laplacian(Lx, Ly, h)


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

rho0 = 0.6  # homogeneous evaporation endpoint (between rho_lo and rho_hi)
if(upward==True):
    rho2 = rho0*np.ones((Ly,Lx), dtype=complex)
    rho2k = np.fft.fft2(rho2)
    W = int(((rho0) * Ly))
    print(W)

    rho1 = 0.0 * np.ones((Ly,Lx), dtype=complex)

    start_idx = (Ly - W) // 2
    end_idx = start_idx + W

    rho1[start_idx:end_idx, Lx//2] = 1.0
    rho1k = np.fft.fft2(rho1)
else:
    rho1 = solRho[0]*np.ones((Ly,Lx), dtype=complex)
    rho2 = solRho[0]*np.ones((Ly,Lx), dtype=complex)

    rho1[(Ly//2-d):(Ly//2-d+w),Lx//2] = solRho[2]
    rho1k = np.fft.fft2(rho1)

    rho2[(Ly//2):(Ly//2+w),Lx//2] = solRho[2]
    rho2[0,0] = solRho[0]
    rho2k = np.fft.fft2(rho2)
print("mass of rho1", np.sum(rho1))
print("mass of rho2", np.sum(rho2))
# ==========================================
# Pre-relaxation to bounded CH equilibria
# ==========================================
print("Relaxing Initial and Final states to bounded CH equilibria...")
dt_relax = 0.005
relax_steps = 20000

if os.path.exists(relaxed_file):
    data = np.load(relaxed_file)
    rho1 = data['rho1']
    rho2 = data['rho2']
else:
    def relax_bounded_ch(rho_state, tol=1e-7, max_steps=500000):
        rho_2d = rho_state.copy().real
        
        # 建立一個專屬資料夾來放演化過程的圖片
        output_dir = "profiles"
        os.makedirs(output_dir, exist_ok=True)

        print("開始尋找 bounded CH 物理穩態...")
        for step in range(1, max_steps + 1):
            rho_old = rho_2d.copy()

            # --- PDE 空間導數 ---
            rho_3d = rho_2d.reshape(1, Ly, Lx)
            lap_rho = apply_lap_2d(rho_3d)
            df_drho = (
                2.0 * w_energy
                * (rho_3d - rho_lo) * (rho_3d - rho_hi) * (2.0 * rho_3d - rho_lo - rho_hi)
            )
            mu = -D * lap_rho + df_drho
            
            mu_k = sp_fft.fft2(mu, axes=(1, 2))
            grad_mu_x = sp_fft.ifft2(1j * KX * mu_k, axes=(1, 2)).real
            grad_mu_y = sp_fft.ifft2(1j * KY * mu_k, axes=(1, 2)).real
            
            # 【關鍵防護】
            rho_safe = np.clip(rho_3d, 1e-6, 1.0 - 1e-6)
            M = D * rho_safe * (1.0 - rho_safe)
            
            Jx = M * grad_mu_x
            Jy = M * grad_mu_y
            Jx_k = sp_fft.fft2(Jx, axes=(1, 2))
            Jy_k = sp_fft.fft2(Jy, axes=(1, 2))
            dot_rho = sp_fft.ifft2(1j * KX * Jx_k + 1j * KY * Jy_k, axes=(1, 2)).real[0]

            # --- 時間演化 ---
            rho_2d = rho_2d + dt_relax * dot_rho
            rho_2d = np.clip(rho_2d, 1e-6, 1.0 - 1e-6)
            # --- 狀態監測與畫圖 ---
            if step % 1000 == 0:
                max_diff = np.max(np.abs(rho_2d - rho_old)) / dt_relax

                lap_rho_check = sp_fft.ifft2(-k2_2d * sp_fft.fft2(rho_2d)).real
                mu_full = (
                    -D * lap_rho_check
                    + 2.0 * w_energy
                    * (rho_2d - rho_lo) * (rho_2d - rho_hi) * (2.0 * rho_2d - rho_lo - rho_hi)
                )
                mu_variance = np.var(mu_full)

                print(f"   [Step {step:5d}] dRho/dt = {max_diff:.2e} | mu 變異數 = {mu_variance:.2e}")

                # ==========================================
                # 畫剖面圖並儲存 (Savefig)
                # ==========================================
                plt.figure(figsize=(8, 4))
                
                # 取系統中間的那一條線當作剖面 
                # (如果你的液滴是沿著 y 軸變化，請改成 rho_2d[:, Lx//2])
                profile_1d = rho_2d[:, Lx//2]
                
                plt.plot(profile_1d, color='blue', linewidth=2, label=f"Step {step}")
                
                # 畫上穩態的參考線 (0.2 與 0.8)
                plt.axhline(y=rho_hi, color='red', linestyle='--', alpha=0.5, label="rho_hi")
                plt.axhline(y=rho_lo, color='green', linestyle='--', alpha=0.5, label="rho_lo")
                
                plt.ylim(-0.1, 1.1)
                plt.xlabel("x position")
                plt.ylabel("Density (rho)")
                plt.title(f"Relaxation Profile - Step {step}")
                plt.legend(loc='upper right')
                plt.grid(True, alpha=0.3)
                
                # 存檔並關閉畫布 (極度重要：不 close() 會導致記憶體爆炸)
                filename = os.path.join(output_dir, f"profile_step_{step:06d}.png")
                plt.savefig(filename, dpi=150, bbox_inches='tight')
                plt.close()
                # ==========================================

                if max_diff < tol:
                    print(f"✅ 成功！系統在第 {step} 步抵達 bounded CH 穩態！")
                    break

        return rho_2d + 0j

    os.makedirs(os.path.dirname(relaxed_file), exist_ok=True)
    print("--- 放鬆起點 rho1 ---")
    rho1 = relax_bounded_ch(rho1, max_steps=10000000)
    print("--- 放鬆終點 rho2 ---")
    rho2 = relax_bounded_ch(rho2, max_steps=10000000)
    np.savez(relaxed_file, rho1=rho1, rho2=rho2)

    fig_relax, (ax_r1, ax_r2, ax_r3) = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')

    im_r1 = ax_r1.imshow(rho1.real, cmap='bwr', vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
    ax_r1.set_title("Relaxed Initial State (rho1)")
    ax_r1.set_xlabel("x index")
    ax_r1.set_ylabel("y index")
    fig_relax.colorbar(im_r1, ax=ax_r1, shrink=0.8, label=r"$\rho$")

    im_r2 = ax_r2.imshow(rho2.real, cmap='bwr', vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
    ax_r2.set_title("Relaxed Final State (rho2)")
    ax_r2.set_xlabel("x index")
    ax_r2.set_ylabel("y index")
    fig_relax.colorbar(im_r2, ax=ax_r2, shrink=0.8, label=r"$\rho$")

    mid_x = Lx // 2
    ax_r3.plot(rho1.real[:, mid_x], 'o-', label='rho1 (Start)', color='blue', markersize=4)
    ax_r3.plot(rho2.real[:, mid_x], 's-', label='rho2 (End)', color='red', markersize=4)
    ax_r3.axhline(rho0, color='black', linestyle='--', alpha=0.5, label=f'homo rho0={rho0}')
    ax_r3.axhline(rho_lo, color='gray', linestyle=':', alpha=0.5)
    ax_r3.axhline(rho_hi, color='gray', linestyle=':', alpha=0.5)
    ax_r3.set_title(f"1D Cross-section along Y (at x={mid_x})")
    ax_r3.set_xlabel("y index")
    ax_r3.set_ylabel(r"Density $\rho$")
    ax_r3.legend()

    relax_plot_name = f'relaxed_states_bounded_Ly{Ly}_Lx{Lx}.png'
    plt.savefig(relax_plot_name, dpi=150, facecolor='white')
    plt.close(fig_relax)
    print(f"[*] Saved relaxed states plot to: {relax_plot_name}")

rho1k = sp_fft.fft2(rho1)
rho2k = sp_fft.fft2(rho2)
reaction_U_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)
reaction_V_Fourier = np.zeros((Ncopy,Ly,Lx), dtype=complex)


if previous_data == True:
    if os.path.exists(initial_guess):
        data = np.load(initial_guess)
        rho_old = data['rho']
        theta_old = data['theta']
        T_old = data['Tmax']
        Ncopy_old = data['Ncopy']
        Lx_old = data['Lx']
        Ly_old = data['Ly']

        extract_frames = int(extract_ratio * Ncopy_old)
        rho_old = rho_old[:extract_frames,:,:]
        theta_old = theta_old[:extract_frames,:,:]
        # rho_old = rho_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        # theta_old = theta_old[int((1-extract_ratio)*Ncopy_old+1):,:,:]
        Ncopy_old = extract_frames
        T_old = T_old * extract_ratio

        N_pad = int(Ncopy * pad_ratio)
        N_zoom = Ncopy - N_pad

        import scipy.ndimage as ndimage

        zoom_factors = (N_zoom / Ncopy_old, Ly / Ly_old, Lx / Lx_old)
        rho_zoomed = ndimage.zoom(rho_old.real, zoom_factors, order=1).astype(complex)
        theta_zoomed = ndimage.zoom(theta_old.real, zoom_factors, order=1).astype(complex)

        rho = np.zeros((Ncopy, Ly, Lx), dtype=complex)
        theta = np.zeros((Ncopy, Ly, Lx), dtype=complex)

        if early_time_pad == True:
            rho[:N_pad, :, :] = rho1
            theta[:N_pad, :, :] = 0.0

            rho[N_pad:, :, :] = rho_zoomed
            theta[N_pad:, :, :] = theta_zoomed
        else:
            rho[(Ncopy-N_pad):, :, :] = rho2
            theta[(Ncopy-N_pad):, :, :] = 0.0
            rho[:(Ncopy-N_pad), :, :] = rho_zoomed
            theta[:(Ncopy-N_pad), :, :] = theta_zoomed
        if reverse_path == True:
            rho = rho[::-1,:,:]
            theta = theta[::-1,:,:]
        rho[0,:,:]       = rho1
        rho[Ncopy-1,:,:] = rho2
else:
    ######  INITIAL CONDITIONS
    rho[0,:,:]       = rho1
    rho[Ncopy-1,:,:] = rho2
    amp = 0.4
    y_coords = np.arange(Ly)
    x_coords = np.arange(Lx)
    Y, X = np.meshgrid(y_coords, x_coords, indexing='ij')

    noise_amp = 0.5
    np.random.seed(42 if Lx == 1 else None)

    for j in range(1,Ncopy-1):
        tt = float(j)/Ncopy
        linear = rho1*(1-tt) + tt*rho2
        bump = amp * np.square(np.sin(PI * Y / Ly)) * np.power(np.sin(PI * tt), 2)
        bump = bump - np.mean(bump)
        rho[j,:,:] = linear + bump

if os.path.exists(resume_file):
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
    plotStep = data['plotStep']
    start_iter = end_iterations + 1
else:
    start_iter = 0
U = rho + theta
V = rho - theta
###### Evolve Loop (GDA Algorithm 1: path-time upwind + full reaction) ######
start_time = time.time()
print("start_iter", start_iter)
print("iterations", iterations)
for i in range(start_iter, iterations+1):
    # # ================= UPDATE U =================
    # 【1. 安全防護與參數設定】
    # 預防極端值，並建立正規化遷移率 M 與其對 rho 的導數 M_prime
    rho_safe = np.clip(rho, 1e-6, 1.0 - 1e-6)
    M = D * rho_safe * (1.0 - rho_safe)
    M_prime = D * (1.0 - 2.0 * rho_safe)

    # 【2. 計算 rho 的 Laplacian 與勢能導數】
    lap_rho = apply_lap_2d(rho_safe)
    gp = 2.0 * rho_safe - rho_lo - rho_hi
    df_drho = 2.0 * w_energy * (rho_safe - rho_lo) * (rho_safe - rho_hi) * gp
    d2f_drho2 = 2.0 * w_energy * (gp**2 + 2.0 * (rho_safe - rho_lo) * (rho_safe - rho_hi))
    mu = -D * lap_rho + df_drho

    # 【3. 頻域計算空間梯度 (mu 與 theta)】
    mu_k = sp_fft.fft2(mu, axes=(1, 2))
    grad_mu_x = sp_fft.ifft2(1j * KX * mu_k, axes=(1, 2)).real
    grad_mu_y = sp_fft.ifft2(1j * KY * mu_k, axes=(1, 2)).real

    theta_k = sp_fft.fft2(theta, axes=(1, 2))
    grad_theta_x = sp_fft.ifft2(1j * KX * theta_k, axes=(1, 2)).real
    grad_theta_y = sp_fft.ifft2(1j * KY * theta_k, axes=(1, 2)).real

    # 【4. 核心：計算梯度內積 (Dot Products)】
    dot_mu_theta = grad_mu_x * grad_theta_x + grad_mu_y * grad_theta_y
    dot_theta_theta = grad_theta_x**2 + grad_theta_y**2

    # 【5. 核心：計算通量 J_mu, J_theta 及其散度 (Divergence)】
    # 計算 div(M ∇μ)
    J_mu_x_k = sp_fft.fft2(M * grad_mu_x, axes=(1, 2))
    J_mu_y_k = sp_fft.fft2(M * grad_mu_y, axes=(1, 2))
    div_J_mu = sp_fft.ifft2(1j * KX * J_mu_x_k + 1j * KY * J_mu_y_k, axes=(1, 2)).real
    
    # 計算 div(M ∇θ)
    J_theta_x_k = sp_fft.fft2(M * grad_theta_x, axes=(1, 2))
    J_theta_y_k = sp_fft.fft2(M * grad_theta_y, axes=(1, 2))
    div_J_theta = sp_fft.ifft2(1j * KX * J_theta_x_k + 1j * KY * J_theta_y_k, axes=(1, 2)).real

    # 【6. 計算散度通量的拉普拉斯】
    lap_div_J_theta = apply_lap_2d(div_J_theta)

    # 【7. 嚴格組裝變分導數 dH/drho 與 dH/dtheta】
    # dH/dρ = -M'(ρ)(∇θ·∇μ) + 0.5 a M'(ρ)|∇θ|² + f''(ρ)∇·(M ∇θ) - D ∇²(∇·(M ∇θ))
    dH_drho = (
        - M_prime * dot_mu_theta 
        + 0.5 * aa * M_prime * dot_theta_theta 
        + d2f_drho2 * div_J_theta 
        - D * lap_div_J_theta
    )

    # dH/dθ = ∇·(M ∇μ) - a ∇·(M ∇θ)
    dH_dtheta = div_J_mu - aa * div_J_theta
    
    # 最終 Reaction 項
    reaction_U = dH_drho - dH_dtheta


    # 2. 空間 FFT2
    U_Fourier[:] = sp_fft.fft2(U, axes=(1, 2))
    V_Fourier[:] = sp_fft.fft2(V, axes=(1, 2))
    reaction_U_Fourier[:] = sp_fft.fft2(reaction_U, axes=(1, 2))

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

    target_mass = np.mean(rho1)
    rho = rho - np.mean(rho, axis=(1,2), keepdims=True) + target_mass
    theta = theta - np.mean(theta, axis=(1,2), keepdims=True)
    rho[0] = rho1
    rho[Ncopy-1] = rho2
    theta[0] = 0.0 + 0j
    theta[Ncopy-1] = 0.0 + 0j
    U = rho + theta
    V = rho - theta

    # ================= UPDATE V =================

    # 【1. 安全防護與參數設定】
    rho_safe = np.clip(rho, 1e-6, 1.0 - 1e-6)
    
    # 確保所有地方的 Mobility (M) 都統一加上 0.0001 正規化！
    M = D * rho_safe * (1.0 - rho_safe)
    M_prime = D * (1.0 - 2.0 * rho_safe)

    # 【2. 計算 rho 的 Laplacian 與勢能導數】
    lap_rho = apply_lap_2d(rho_safe)
    gp = 2.0 * rho_safe - rho_lo - rho_hi
    df_drho = 2.0 * w_energy * (rho_safe - rho_lo) * (rho_safe - rho_hi) * gp
    d2f_drho2 = 2.0 * w_energy * (gp**2 + 2.0 * (rho_safe - rho_lo) * (rho_safe - rho_hi))
    mu = -D * lap_rho + df_drho

    # 【3. 頻域計算空間梯度 (mu 與 theta)】
    mu_k = sp_fft.fft2(mu, axes=(1, 2))
    grad_mu_x = sp_fft.ifft2(1j * KX * mu_k, axes=(1, 2)).real
    grad_mu_y = sp_fft.ifft2(1j * KY * mu_k, axes=(1, 2)).real

    theta_k = sp_fft.fft2(theta, axes=(1, 2))
    grad_theta_x = sp_fft.ifft2(1j * KX * theta_k, axes=(1, 2)).real
    grad_theta_y = sp_fft.ifft2(1j * KY * theta_k, axes=(1, 2)).real

    # 【4. 核心：計算梯度內積 (Dot Products)】
    dot_mu_theta = grad_mu_x * grad_theta_x + grad_mu_y * grad_theta_y
    dot_theta_theta = grad_theta_x**2 + grad_theta_y**2

    # 【5. 核心：計算通量 J_mu, J_theta 及其散度 (Divergence)】
    # 計算 div(M ∇μ)
    J_mu_x_k = sp_fft.fft2(M * grad_mu_x, axes=(1, 2))
    J_mu_y_k = sp_fft.fft2(M * grad_mu_y, axes=(1, 2))
    div_J_mu = sp_fft.ifft2(1j * KX * J_mu_x_k + 1j * KY * J_mu_y_k, axes=(1, 2)).real
    
    # 計算 div(M ∇θ)
    J_theta_x_k = sp_fft.fft2(M * grad_theta_x, axes=(1, 2))
    J_theta_y_k = sp_fft.fft2(M * grad_theta_y, axes=(1, 2))
    div_J_theta = sp_fft.ifft2(1j * KX * J_theta_x_k + 1j * KY * J_theta_y_k, axes=(1, 2)).real

    # 【6. 計算散度通量的拉普拉斯】
    lap_div_J_theta = apply_lap_2d(div_J_theta)

    # 【7. 嚴格組裝變分導數 dH/drho 與 dH/dtheta】
    dH_drho = (
        - M_prime * dot_mu_theta 
        + 0.5 * aa * M_prime * dot_theta_theta 
        + d2f_drho2 * div_J_theta 
        - D * lap_div_J_theta
    )

    dH_dtheta = div_J_mu - aa * div_J_theta
    
    # 【8. 最終 Reaction V 組合】 (注意這裡是相加)
    reaction_V = dH_drho + dH_dtheta


    reaction_V_Fourier[:] = sp_fft.fft2(reaction_V, axes=(1, 2))
    U_Fourier[:] = sp_fft.fft2(U, axes=(1, 2))
    V_Fourier[:] = sp_fft.fft2(V, axes=(1, 2))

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
    target_mass = np.mean(rho1)
    rho = rho - np.mean(rho, axis=(1,2), keepdims=True) + target_mass
    theta = theta - np.mean(theta, axis=(1,2), keepdims=True)
    rho[0] = rho1
    rho[Ncopy-1] = rho2
    theta[0] = 0.0 + 0j
    theta[Ncopy-1] = 0.0 + 0j
    U = rho + theta
    V = rho - theta
    if i > start_iter:
        max_diff_rho = np.max(np.abs(rho - old_rho_for_check))

        rho_1d_check = rho.reshape(Ncopy, -1)
        theta_1d_check = theta.reshape(Ncopy, -1)
        H_path = Hamiltonian(h, rho_1d_check, theta_1d_check).real*h*aa

        H_std = np.std(H_path[2:-10])

        if max_diff_rho < 5e-5 and H_std < Hamiltonian(h,rho_1d_check, theta_1d_check).real[2:-10].max()*h*aa*1e-2:
            print(f"\n✨ 恭喜！系統在第 {i} 步已完美收斂抵達 Instanton 鞍點！")
            print(f"最大數值誤差 dRho: {max_diff_rho:.2e} | 物理守恆 H 標準差: {H_std:.2e}")
            break

    old_rho_for_check = rho.copy()
    ##################################################
    '''------------ THIRD: PLOT DATA ---------'''
    ##################################################

    if( i%plotStep == 0):
        if i > start_iter:
            print('max_diff_rho, H_std, H_max:', max_diff_rho, H_std, Hamiltonian(h,rho_1d_check, theta_1d_check).real[2:-10].max()*h*aa*1e-2)
        rho_1d = rho.reshape(Ncopy, -1)
        theta_1d = theta.reshape(Ncopy, -1)
        plt.gcf()
        fig = plt.figure(figsize=(10,10),layout='constrained')
        ax0 = fig.add_subplot(222)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(223)
        ax3 = fig.add_subplot(224)
        Lag = Lagrangian(h, dnu, rho_1d, theta_1d).real
        actionS = dnu* np.sum(Lag)*h*aa

        fig.suptitle(r'$N_\mathrm{copy}=$'+str(int(Ncopy))+r', $L=$'+str(Ly)+r', $\Delta \tau=$'+str("%.1e"%dtau)+r', $D=$'+str("%.1e"%D) +r', $T_\mathrm{max}=$'+str("%.1f"%Tmax)+r', $S=$'+str("%.6f"%(actionS))+', Time '+ str(i*dtau), fontsize=20)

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
        ax0.set_ylim(-0.1, 1.1)
        ax0.legend(loc='best', fontsize=12)
        cbar = fig.colorbar(im, ax=ax0, shrink=0.8)
        cbar.set_label(r'Time', fontsize=20)

        mid_x = Lx // 2
        rho_slice = rho[:, :, mid_x].real.T
        t_edges = np.linspace(0, Tmax, Ncopy + 1)
        y_edges = np.arange(Ly + 1) - 0.5
        im = ax1.pcolormesh(t_edges, y_edges, rho_slice,
                           cmap='seismic',
                           shading='flat',
                           vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label(r'$\rho(x_{mid}, y, t)$', fontsize=20)
        ax1.tick_params(axis='both', which='major', labelsize=15)
        ax1.set_yticks([0, Ly-1])
        ax1.set_xlabel('Time', fontsize=20)
        ax1.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)
        Lag = Lagrangian(h, dnu, rho_1d, theta_1d).real
        Lag_theo = Lagrangian_Theo(h, rho_1d, theta_1d).real
        actionS = dnu* np.sum(Lag)*h*aa

        theta_slice = theta[:, :, mid_x].real.T
        im2 = ax2.pcolormesh(t_edges, y_edges, theta_slice,
                            cmap='bwr',
                            shading='flat',
                            vmin=min(theta_slice.min(), -0.01), vmax=max(theta_slice.max(), 0.01))
        cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.8)
        cbar2.set_label(r'$\theta(x_{mid}, y, t)$', fontsize=20)
        ax2.tick_params(axis='both', which='major', labelsize=15)
        ax2.set_yticks([0, Ly-1])
        ax2.set_xlabel('Time', fontsize=20)
        ax2.set_ylabel(f'Y Coordinate (at x={mid_x})', fontsize=15)

        ax3.set_aspect('auto')
        F_path = calculate_free_energy_path(rho, h, D)*aa
        dF_dt = np.diff(F_path) / dnu
        dF_dt = np.append(dF_dt, 0)
        ax3.plot(np.linspace(0, 1, Ncopy), Lag*h*aa, color='black', label='L')
        ax3.plot(np.linspace(0, 1, Ncopy), Hamiltonian(h, rho_1d, theta_1d).real*h*aa,
                    color='brown', linestyle='-.', label='H')
        ax3.plot(np.linspace(0,1,Ncopy), np.maximum(dF_dt, 0), label=r'$\max(\dot{F}, 0)$', color='red', linestyle=':', linewidth=5)
        plt.legend(loc='best', fontsize=14)
        ax3.tick_params(axis='both', which='major', labelsize=15)
        ax3.set_xlabel(r'$t/T_\mathrm{Max}$', fontsize=20)
        ax3.set_ylabel(r'$L$', fontsize=20)
        ax3.set_xlim(0,1)
        ax3.set_ylim(-0.00005, max(Lag[2:-10].max()*h*aa, Hamiltonian(h,rho_1d, theta_1d).real[2:-10].max()*h*aa)*1.2)

        os.makedirs('checkpoints/modelB_bounded', exist_ok=True)
        if(upward==True):
            plt.savefig('upward_bounded_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        else:
            plt.savefig('downward_bounded_Lx'+str(int(Lx))+'_Ly'+str(int(Ly))+'_N'+str(int(Ncopy))+'h'+str(float(h))+'_D'+str(D)+'_dtau'+str("%.1e"%dtau)+'_'+"%09d" % (i,)+'.png', format='png', bbox_inches='tight')
            print(f"Time taken: {time.time() - start_time} seconds", "iteration", i)
        plt.clf()
        plt.close()
        np.savez_compressed('checkpoints/modelB_bounded/checkpoint.npz', rho=rho, theta=theta, iteration=i, Lx=Lx, Ly=Ly, h=h, Ncopy=Ncopy, Tmax=Tmax, aa=aa, D=D, dtau=dtau, upward=upward, iterations=i, plotStep=plotStep)
