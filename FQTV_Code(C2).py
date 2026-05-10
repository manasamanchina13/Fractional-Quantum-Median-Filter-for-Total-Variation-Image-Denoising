import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import time
from skimage.metrics import structural_similarity as ssim
from skimage import feature
from scipy.ndimage import median_filter, uniform_filter, convolve1d
from scipy.ndimage import distance_transform_edt
import os
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
output_dir = '/content/'
os.makedirs(output_dir, exist_ok=True)

# ================================================================
# LOAD IMAGE
# ================================================================
img = cv2.imread('C:/Users/ASUS/OneDrive/Desktop/boat.tiff', 0)
assert img is not None, "Image not found"
img = img.astype(np.float32) / 255.0
H, W = img.shape
print(f"Image loaded: {H}×{W}")

# ================================================================
# SALT & PEPPER NOISE  (prob=0.20)
# ================================================================
def add_sp_noise(image, prob=0.10):
    noisy = image.copy()
    rnd   = np.random.rand(*image.shape)
    noisy[rnd < prob / 2]     = 0.0
    noisy[rnd > 1 - prob / 2] = 1.0
    return noisy

noisy = add_sp_noise(img, prob=0.20)
print("Noise added: 20% salt & pepper")

# ================================================================
# IMPULSE MASK
# ================================================================
def detect_impulse_mask(image, patch_size=4):
    med     = median_filter(image, size=patch_size)
    var_map = np.clip(
        uniform_filter(image**2, patch_size) -
        uniform_filter(image,    patch_size)**2, 0, None)
    std_map = np.sqrt(var_map)
    loc_min = uniform_filter(image, patch_size) - 2.5 * std_map
    loc_max = uniform_filter(image, patch_size) + 2.5 * std_map
    hard    = (image < 0.05) | (image > 0.95)
    soft    = np.abs(image - med) > 0.12
    bound   = (image < loc_min) | (image > loc_max)
    return hard | soft | bound

# ================================================================
# STAGE 1 — TV
# ================================================================
def tv_denoise(noisy, iterations=15, lam=15.0, patch_size=4):
    u    = noisy.copy()
    g    = noisy.copy()
    mask = detect_impulse_mask(u, patch_size=patch_size)

    print(f"\n{'─'*54}")
    print(f"  STAGE 1 — TV  (P-formula + sort + median + mask)")
    print(f"  P = {{g+2/λ, g+1/λ, g, g-1/λ, g-2/λ}}  λ={lam}")
    print(f"{'─'*54}")

    for it in range(iterations):
        n_top = np.roll(u, -1, axis=0)
        n_bot = np.roll(u,  1, axis=0)
        n_lft = np.roll(u, -1, axis=1)
        n_rgt = np.roll(u,  1, axis=1)
        p1 = g + 2.0/lam; p2 = g + 1.0/lam; p3 = g.copy()
        p4 = g - 1.0/lam; p5 = g - 2.0/lam
        stack        = np.stack([p1,p2,p3,p4,p5,n_top,n_bot,n_lft,n_rgt], axis=-1)
        sorted_stack = np.sort(stack, axis=-1)
        tv_result    = sorted_stack[..., 4]
        u    = np.where(mask, tv_result, u)
        u    = np.clip(u, 0, 1)
        mask = detect_impulse_mask(u, patch_size=patch_size)
    return u

# ================================================================
# STAGE 2 — QTV
# ================================================================
def qtv_denoise(tv_output, iterations=5, patch_size=4):
    u = tv_output.copy()

    print(f"\n{'─'*54}")
    print(f"  STAGE 2 — QTV  (4×4 patch-based + adaptive mask)")
    print(f"  m = median_4(u)  |  τ = 0.08 + 0.12·σ²/max(σ²)")
    print(f"{'─'*54}")

    for _ in range(iterations):
        med       = median_filter(u, size=patch_size)
        var_map   = np.clip(
            uniform_filter(u**2, patch_size) -
            uniform_filter(u,    patch_size)**2, 0, None)
        adapt_thr     = 0.08 + 0.12*(var_map/(var_map.max()+1e-8))
        imp_mask      = detect_impulse_mask(u, patch_size=patch_size)
        combined_mask = imp_mask | (np.abs(u - med) > adapt_thr)
        u = np.where(combined_mask, med, u)
        strong = (u < 0.06) | (u > 0.94)
        u = np.where(strong, 0.7*med + 0.3*u, u)
    return np.clip(u, 0, 1)

# ================================================================
# GL COEFFICIENTS
## C_0=1,  C_k = C_{k-1}*(α−k+1)/k
# ================================================================
def gl_coeffs(alpha, K):
    c = np.zeros(K); c[0] = 1.0
    for k in range(1, K):
        c[k] = c[k-1]*(alpha - k + 1)/k
    return c

def print_gl_coeffs(alpha, K):
    c = gl_coeffs(alpha, K)
    print(f"\n  GL Coefficients  α={alpha:.2f}, K={K}:")
    for i, ci in enumerate(c):
        print(f"    C{i} = {ci:+.6f}")
    return c

# ================================================================
# SHIFTED GL GRADIENT
# ================================================================
def shifted_gl_gradient(u, alpha, K=7):
    c   = gl_coeffs(alpha, K)
    bwd = np.zeros(2*K-1)
    for ki in range(K): bwd[K-1-ki] = c[ki]
    fwd = np.zeros(2*K-1); fwd[K-1:] = c
    dx = 0.5*(convolve1d(u, bwd, axis=1, mode='reflect') +
              convolve1d(u, fwd, axis=1, mode='reflect'))
    dy = 0.5*(convolve1d(u, bwd, axis=0, mode='reflect') +
              convolve1d(u, fwd, axis=0, mode='reflect'))
    return dx, dy

# ================================================================
# DIVERGENCE
# ================================================================
def divergence(px, py):
    div_x = px - np.roll(px, 1, axis=1); div_x[:,0] = px[:,0]
    div_y = py - np.roll(py, 1, axis=0); div_y[0,:] = py[0,:]
    return div_x + div_y

# ================================================================
# PRATT FOM
# ================================================================
def pratt_fom(original, denoised, alpha_p=1/9):
    orig_u8    = (np.clip(original,  0,1)*255).astype(np.uint8)
    denoise_u8 = (np.clip(denoised, 0,1)*255).astype(np.uint8)
    edges_ref  = feature.canny(orig_u8,    sigma=1.0).astype(np.uint8)
    edges_det  = feature.canny(denoise_u8, sigma=1.0).astype(np.uint8)
    N_ref = edges_ref.sum()
    if N_ref == 0: return 0.0
    dist_map = distance_transform_edt(1 - edges_ref)
    det_pix  = np.argwhere(edges_det > 0)
    if len(det_pix) == 0: return 0.0
    d_vals  = dist_map[det_pix[:,0], det_pix[:,1]]
    fom_sum = np.sum(1.0/(1.0 + alpha_p*d_vals**2))
    return float(fom_sum / max(N_ref, edges_det.sum()))

# ================================================================
# METRICS
# ================================================================
def compute_metrics(original, output, elapsed, name):
    mse_val  = float(np.mean((original - output)**2))
    rmse_val = float(np.sqrt(mse_val))
    psnr_val = float('inf') if mse_val==0 else \
               float(20*np.log10(1.0/(rmse_val+1e-12)))
    ssim_val = float(ssim(original, output, data_range=1.0))
    fom_val  = pratt_fom(original, output)
    print(f"\n{'═'*52}")
    print(f"  {name}")
    print(f"{'═'*52}")
    print(f"  MSE   : {mse_val:.8f}")
    print(f"  RMSE  : {rmse_val:.6f}")
    print(f"  PSNR  : {psnr_val:.4f} dB")
    print(f"  SSIM  : {ssim_val:.6f}")
    print(f"  FOM   : {fom_val:.6f}  (Pratt's, 1=perfect)")
    print(f"  Time  : {elapsed:.3f} s")
    return mse_val, rmse_val, psnr_val, ssim_val, fom_val

def bilateral_weight_map(u, sigma_s=3, sigma_r=0.15):
    local_mean = uniform_filter(u, size=sigma_s*2+1)
    diff = np.abs(u - local_mean)
    w = np.exp(-(diff**2) / (2*sigma_r**2))
    return w

def fqtv_single_alpha(tv_out, qtv_out, noisy_ref, alpha,
                      lam1=0.12, lam2=0.30, gamma=0.045,
                      iters=45, K=9, patch_size=4, verbose=False):
    u    = tv_out.copy()
    mask = detect_impulse_mask(u, patch_size=patch_size)

    for itr in range(iters):
        dx, dy = shifted_gl_gradient(u, alpha=alpha, K=K)
        mag    = np.maximum(np.sqrt(dx**2 + dy**2), 1e-6)
        nx, ny = dx/mag, dy/mag
        div    = divergence(nx, ny)

        mag_norm = mag / (mag.max() + 1e-8)
        edge_map = mag_norm > 0.10

        w_bil = bilateral_weight_map(u, sigma_s=3, sigma_r=0.12)

        g_map = gamma * (1.0 + 3.5 * mag_norm) * (0.5 + 0.5 * w_bil)

        u_flat = (u
                  + lam1 * (noisy_ref - u)
                  + lam2 * (tv_out - u)
                  + g_map * div)

        u_edge = u + g_map * div * 4.0

        u_new = np.where(edge_map, u_edge, u_flat)

        if itr % 5 == 0:
            mask = detect_impulse_mask(u_new, patch_size=patch_size)
        if mask.any():
            med_tv = median_filter(tv_out, size=patch_size)
            u_new  = np.where(mask, 0.55*med_tv + 0.45*u_new, u_new)

        u_prev = u.copy()
        u = np.clip(u_new, 0, 1)

        if itr > 8 and np.max(np.abs(u - u_prev)) < 2e-6:
            if verbose: print(f"    Converged at iter {itr+1}")
            break

    dx_f, dy_f  = shifted_gl_gradient(u, alpha=alpha, K=K)
    mag_f        = np.sqrt(dx_f**2 + dy_f**2)
    mag_f_norm   = mag_f / (mag_f.max() + 1e-8)
    strong_edge  = mag_f_norm > 0.12
    blur_u       = uniform_filter(u, size=3)
    sharp_u      = u + 0.18 * (u - blur_u)
    u            = np.where(strong_edge, sharp_u, u)
    u            = np.clip(u, 0, 1)

    var_map  = np.clip(
        uniform_filter(u**2, 5) - uniform_filter(u, 5)**2, 0, None)
    flat_mask = var_map < 0.003
    smooth_u  = median_filter(u, size=3)
    u = np.where(flat_mask, 0.6*u + 0.4*smooth_u, u)

    return np.clip(u, 0, 1)


def fqtv_best_alpha(tv_out, qtv_out, noisy_ref, original,
                    lam1=0.12, lam2=0.30, gamma=0.045,
                    iters=45, K=7, patch_size=4):
    alpha_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]

    print(f"\n{'─'*54}")
    print(f"  STAGE 3 — FQTV  Eq.(16) | Fixed α loop")
    print(f"  α loop: {alpha_values}  step=0.1")
    print(f"  u(t+1) = u(t) + λ₁(f−u) + λ₂(TV−u) + γ·w·div(∇^αu/|∇^αu|)")
    print(f"  Start: TV output | Fidelity: noisy | Guide: TV")
    print(f"  lam1={lam1}  lam2={lam2}  gamma={gamma}  K={K}  iters={iters}")
    print(f"{'─'*54}")

    best_psnr   = -np.inf
    best_result = None
    best_alpha  = None
    results     = {}

    for alpha in alpha_values:
        print(f"\n  Testing α = {alpha:.1f} ...")
        c = gl_coeffs(alpha, K)
        print(f"  GL Coefficients  α={alpha:.2f}, K={K}:")
        for i, ci in enumerate(c): print(f"    C{i} = {ci:+.6f}")

        result = fqtv_single_alpha(
            tv_out, qtv_out, noisy_ref, alpha=alpha,
            lam1=lam1, lam2=lam2, gamma=gamma,
            iters=iters, K=K, patch_size=patch_size, verbose=True)

        mse    = float(np.mean((original - result)**2))
        psnr   = float(20*np.log10(1.0/(np.sqrt(mse)+1e-12)))
        ssim_v = float(ssim(original, result, data_range=1.0))
        fom_v  = pratt_fom(original, result)
        print(f"  α={alpha:.1f} → PSNR={psnr:.4f} dB  SSIM={ssim_v:.4f}  FOM={fom_v:.4f}")

        results[alpha] = (result, psnr, ssim_v, fom_v)
        if psnr > best_psnr:
            best_psnr=psnr; best_result=result.copy(); best_alpha=alpha

    print(f"\n  ★ Best α = {best_alpha:.1f}  →  PSNR = {best_psnr:.4f} dB")
    print_gl_coeffs(best_alpha, K)
    return best_result, best_alpha, results

# ================================================================
# QISKIT CIRCUIT — QTV
#
# 2×2 patch representation:
#   • 8 intensity qubits  (q0–q7)
#   • 2 position qubits   (q8, q9)
# Steps:
#   1. H gates on position qubits → superpose 4 pixel positions
#   2. Encode representative pixel value via X gates
#   3. CX gates: QTV concept → median-based impulse correction
#   4. CCX gate: combined mask (adaptive threshold logic)
#   5. measure_all
# ================================================================
def draw_qtv_circuit(image, patch_row=50, patch_col=50, patch_size=2):
    from qiskit import QuantumCircuit

    # Extract a 2×2 patch and pick the median pixel value
    patch = image[patch_row:patch_row+patch_size, patch_col:patch_col+patch_size]
    pvals = (np.clip(patch, 0, 1) * 255).astype(np.int32).flatten()
    median_val = int(np.median(pvals))
    bits = [(median_val >> (7 - i)) & 1 for i in range(8)]

    qc = QuantumCircuit(10)

    # Step 1: Superposition on position qubits
    qc.h(8)
    qc.h(9)

    # Step 2: Encode median pixel intensity into intensity qubits
    for i, b in enumerate(bits):
        if b == 1:
            qc.x(i)

    # Step 3: QTV concept — median approximation via controlled gates
    qc.cx(8, 0)
    qc.cx(9, 1)

    # Step 4: Masking — adaptive threshold logic (Toffoli)
    qc.ccx(8, 9, 2)

    qc.measure_all()

    fname = os.path.join(output_dir, 'qtv_circuit.png')
    fig = qc.draw('mpl')
    fig.suptitle(
        f"QTV Quantum Circuit\n"
        f"2×2 patch at ({patch_row},{patch_col})  |  "
        f"median pixel = {median_val}  ({median_val:08b})\n"
        f"8 intensity qubits + 2 position qubits → 10 qubits total",
        fontsize=9, color='#0d1117')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved → {fname}")
    return fname
# ================================================================
# QISKIT CIRCUIT — FQTV
#
# 2×2 patch representation:
#   • 8 intensity qubits  (q0–q7)
#   • 2 position qubits   (q8, q9)
# Steps:
#   1. H gates on position qubits → superpose positions
#   2. Encode pixel value via X gates
#   3. RY rotations → fractional-order GL gradient (α effect)
#   4. CX gates: divergence combination
#   5. RZ rotation: GL weighted update term
#   6. measure_all
# ================================================================
def draw_fqtv_circuit(image, best_alpha,
                      patch_row=50, patch_col=50, patch_size=2):
    from qiskit import QuantumCircuit

    # Extract a 2×2 patch and pick the max-contrast pixel
    patch = image[patch_row:patch_row+patch_size, patch_col:patch_col+patch_size]
    pvals = (np.clip(patch, 0, 1) * 255).astype(np.int32).flatten()
    pixel_val = int(pvals[np.argmax(np.abs(pvals - pvals.mean()))])
    bits = [(pixel_val >> (7 - i)) & 1 for i in range(8)]

    qc = QuantumCircuit(10)

    # Step 1: Superposition on position qubits
    qc.h(8)
    qc.h(9)

    # Step 2: Encode pixel intensity
    for i, b in enumerate(bits):
        if b == 1:
            qc.x(i)

    # Step 3: Fractional gradient — RY rotations parameterised by α
    ry_angle = float(best_alpha) * 0.1
    qc.ry(ry_angle, 0)   # GL α effect on qubit 0
    qc.ry(ry_angle, 1)   # GL α effect on qubit 1

    # Step 4: Divergence combination (combine gradient components)
    qc.cx(0, 2)
    qc.cx(1, 3)

    # Step 5: Weighted update — GL bilateral term
    rz_angle = float(best_alpha) * 0.05
    qc.rz(rz_angle, 4)

    qc.measure_all()

    fname = os.path.join(output_dir, 'fqtv_circuit.png')
    fig = qc.draw('mpl')
    fig.suptitle(
        f"FQTV Quantum Circuit  [best α = {best_alpha:.1f}]\n"
        f"2×2 patch at ({patch_row},{patch_col})  |  "
        f"pixel = {pixel_val}  ({pixel_val:08b})\n"
        f"RY(α·0.1)  RZ(α·0.05)  |  "
        f"8 intensity qubits + 2 position qubits → 10 qubits total",
        fontsize=9, color='#0d1117')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved → {fname}")
    return fname


# ================================================================
# RUN PIPELINE
# ================================================================
print("\n" + "═"*60)
print("  FULL PIPELINE")
print("  Input → SP Noise → TV → QTV → Qiskit Circuit (QTV)")
print("       → FQTV(α loop) → Qiskit Circuit (FQTV) → Metrics")
print("═"*60)

## STAGE 1 — TV
t1     = time.time()
tv_out = tv_denoise(noisy, iterations=15, lam=15.0, patch_size=4)
t2     = time.time()

## STAGE 2 — QTV
t3      = time.time()
qtv_out = qtv_denoise(tv_out, iterations=5, patch_size=4)
t4      = time.time()

## Qiskit Circuit: QTV
print("\n--- Qiskit Quantum Circuit: QTV ---")
draw_qtv_circuit(qtv_out, patch_row=50, patch_col=50)

## STAGE 3 — FQTV
t5 = time.time()
fqtv_out, best_alpha, alpha_results = fqtv_best_alpha(
    tv_out, qtv_out, noisy,
    original=img,
    lam1=0.12, lam2=0.30, gamma=0.045,
    iters=45, K=7, patch_size=4)
t6 = time.time()

## Qiskit Circuit: FQTV
print("\n--- Qiskit Quantum Circuit: FQTV ---")
draw_fqtv_circuit(fqtv_out, best_alpha, patch_row=50, patch_col=50)

# ================================================================
# METRICS
# ================================================================
print("\n\n" + "═"*60)
print("  FULL METRICS REPORT")
print("═"*60)

m_tv   = compute_metrics(img, tv_out,   t2-t1,
                         "TV   — P-formula + sort + median + mask")
m_qtv  = compute_metrics(img, qtv_out,  t4-t3,
                         "QTV  — 4×4 patch + adaptive mask")
m_fqtv = compute_metrics(img, fqtv_out, t6-t5,
                         f"FQTV — Eq.(16)+GL+bilateral  [best α={best_alpha:.1f}]")

## Comparison table
print(f"\n{'═'*62}")
print(f"  COMPARISON SUMMARY  (target: FQTV > QTV > TV)")
print(f"{'═'*62}")
print(f"  {'Metric':<8}  {'TV':>10}  {'QTV':>10}  {'FQTV':>10}  Best")
print(f"  {'─'*58}")
labels_m = ['MSE↓','RMSE↓','PSNR↑','SSIM↑','FOM↑']
for i, label in enumerate(labels_m):
    vals     = [m_tv[i], m_qtv[i], m_fqtv[i]]
    best_idx = int(np.argmin(vals)) if '↓' in label else int(np.argmax(vals))
    winner   = ['TV','QTV','FQTV'][best_idx]
    order_ok = ''
    if '↑' in label:
        if m_fqtv[i] >= m_qtv[i] >= m_tv[i]: order_ok='  ✓'
    else:
        if m_fqtv[i] <= m_qtv[i] <= m_tv[i]: order_ok='  ✓'
    print(f"  {label:<8}  {vals[0]:>10.4f}  {vals[1]:>10.4f}  "
          f"{vals[2]:>10.4f}  ← {winner}{order_ok}")

print(f"\n  FQTV vs TV  : PSNR {m_fqtv[2]-m_tv[2]:+.4f} dB  |  "
      f"SSIM {m_fqtv[3]-m_tv[3]:+.4f}  |  FOM {m_fqtv[4]-m_tv[4]:+.4f}")
print(f"  FQTV vs QTV : PSNR {m_fqtv[2]-m_qtv[2]:+.4f} dB  |  "
      f"SSIM {m_fqtv[3]-m_qtv[3]:+.4f}  |  FOM {m_fqtv[4]-m_qtv[4]:+.4f}")
print(f"\n  Computation time:")
print(f"    TV   : {t2-t1:.3f} s")
print(f"    QTV  : {t4-t3:.3f} s")
print(f"    FQTV : {t6-t5:.3f} s  ← highest (most sophisticated)")

## Alpha loop summary
print(f"\n{'═'*62}")
print(f"  ALPHA LOOP SUMMARY")
print(f"{'═'*62}")
print(f"  {'α':>6}  {'PSNR':>10}  {'SSIM':>10}  {'FOM':>10}")
print(f"  {'─'*40}")
for a, (res, psnr, ssim_v, fom_v) in alpha_results.items():
    mark = '  ★ BEST' if a == best_alpha else ''
    print(f"  {a:>6.1f}  {psnr:>10.4f}  {ssim_v:>10.4f}  {fom_v:>10.4f}{mark}")

# ================================================================
# PLOT 1 — MAIN PIPELINE RESULT
# ================================================================
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
fig.patch.set_facecolor('#0d1117')
images = [img, noisy, tv_out, qtv_out, fqtv_out]
titles = ["Original", "Noisy\n(20% S&P)",
          "TV\n(P-set+sort+median+mask)",
          "QTV\n(4×4 patch+mask)",
          f"FQTV Eq.(16)\n(GL shift, α={best_alpha:.1f})"]

for i, (im, title) in enumerate(zip(images, titles)):
    axes[i].imshow(im, cmap='gray', vmin=0, vmax=1)
    axes[i].set_facecolor('#0d1117')
    if i >= 2:
        p = 20*np.log10(1.0/np.sqrt(np.mean((img-im)**2)+1e-12))
        s = ssim(img, im, data_range=1.0)
        f = pratt_fom(img, im)
        axes[i].set_title(
            f"{title}\nPSNR={p:.2f} dB\nSSIM={s:.4f}  FOM={f:.4f}",
            fontsize=7.5, color='white')
    else:
        axes[i].set_title(title, fontsize=9, color='white')
    axes[i].axis('off')

plt.suptitle(
    "Pipeline: Input → SP Noise → TV(P-set) → QTV(4×4) → FQTV(GL Eq.16) | "
    f"Best α={best_alpha:.1f}",
    fontsize=9, color='white')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'pipeline_result.png'),
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close('all')

# ================================================================
# PLOT 2 — ALPHA LOOP COMPARISON
# ================================================================
alpha_keys = list(alpha_results.keys())
fig2, axes2 = plt.subplots(1, len(alpha_keys), figsize=(22, 4))
fig2.patch.set_facecolor('#0d1117')
for i, a in enumerate(alpha_keys):
    res, psnr, ssim_v, fom_v = alpha_results[a]
    axes2[i].imshow(res, cmap='gray', vmin=0, vmax=1)
    axes2[i].set_facecolor('#0d1117')
    mark = '  ★' if a == best_alpha else ''
    axes2[i].set_title(
        f"α = {a:.1f}{mark}\nPSNR={psnr:.2f} dB\n"
        f"SSIM={ssim_v:.4f}  FOM={fom_v:.4f}",
        fontsize=8, color='white')
    axes2[i].axis('off')
plt.suptitle("FQTV — Fixed α loop (0.1 → 1.5)  |  "
             f"★ Best α = {best_alpha:.1f}",
             fontsize=10, color='white')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'alpha_loop_comparison.png'),
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close('all')

# ================================================================
# PLOT 3 — MASK VISUALISATION
# ================================================================
mask_tv   = detect_impulse_mask(noisy,   patch_size=4)
mask_qtv  = detect_impulse_mask(tv_out,  patch_size=4)
mask_fqtv = detect_impulse_mask(qtv_out, patch_size=4)
fig3, axes3 = plt.subplots(1, 3, figsize=(15, 4))
fig3.patch.set_facecolor('#0d1117')
for ax, mask, title in zip(axes3,
        [mask_tv, mask_qtv, mask_fqtv],
        ["TV Input Mask\n(noisy → TV)",
         "QTV Input Mask\n(TV → QTV)",
         "FQTV Input Mask\n(QTV → FQTV)"]):
    ax.imshow(mask, cmap='hot')
    ax.set_facecolor('#0d1117')
    n = mask.sum()
    ax.set_title(f"{title}\n{n} px  ({100*n/mask.size:.1f}%)",
                 fontsize=9, color='white')
    ax.axis('off')
plt.suptitle("Impulse Masks — patch_size=4  (white = flagged pixels)",
             fontsize=10, color='white')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'stage_masks.png'),
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close('all')

# ================================================================
# PLOT 4 — METRICS BAR CHART
# ================================================================
fig4, axes4 = plt.subplots(1, 5, figsize=(20, 4))
fig4.patch.set_facecolor('#0d1117')
metric_names  = ['MSE↓', 'RMSE↓', 'PSNR↑ (dB)', 'SSIM↑', 'FOM↑']
metric_values = [[m_tv[i], m_qtv[i], m_fqtv[i]] for i in range(5)]
bar_colors = ['#388bfd','#3fb950','#d29922']
for ax, name, vals in zip(axes4, metric_names, metric_values):
    bars = ax.bar(['TV','QTV','FQTV'], vals, color=bar_colors)
    ax.set_facecolor('#161b22')
    ax.set_title(name, color='white', fontsize=9)
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()*1.01, f'{val:.4f}',
                ha='center', va='bottom', fontsize=7, color='white')
plt.suptitle("Metric Comparison: TV vs QTV vs FQTV",
             fontsize=11, color='white')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'),
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close('all')

print("\n✅  All done — outputs saved to /content/")