# ===================== IMPORTS =====================
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_squared_error
from qiskit import QuantumCircuit
import math
import time   # ✅ ADDED

np.random.seed(0)

# ===================== LOAD IMAGE =====================
def load_image(path):
    img = Image.open(path).convert("L").resize((128,128))
    return np.array(img)

# ===================== ADD NOISE =====================
def add_spn_noise(image, error_rate=0.15):
    noisy = image.copy()
    total = noisy.size
    num = int(error_rate * total)

    coords = np.random.choice(total, num, replace=False)
    noisy.flat[coords[:num//2]] = 0
    noisy.flat[coords[num//2:]] = 255

    return noisy

# ===================== TV =====================
def tv_denoise(img):
    u = img.astype(np.float32)
    out = u.copy()
    h, w = u.shape

    for i in range(1, h-1):
        for j in range(1, w-1):
            if u[i,j] == 0 or u[i,j] == 255:
                neighbors = [
                    u[i-1,j], u[i+1,j], u[i,j-1], u[i,j+1],
                    u[i-1,j-1], u[i-1,j+1], u[i+1,j-1], u[i+1,j+1]
                ]
                neighbors = [x for x in neighbors if x not in [0,255]]
                if len(neighbors) > 0:
                    out[i,j] = np.median(neighbors)

    return out.astype(np.uint8)

# ===================== QTV =====================
def qtv_denoise(img):
    u = img.astype(np.float32)
    out = u.copy()
    h, w = u.shape

    for i in range(1, h-1):
        for j in range(1, w-1):
            if u[i,j] == 0 or u[i,j] == 255:

                neighbors = [
                    u[i-1,j], u[i+1,j], u[i,j-1], u[i,j+1],
                    u[i-1,j-1], u[i-1,j+1], u[i+1,j-1], u[i+1,j+1]
                ]

                neighbors = [x for x in neighbors if x not in [0,255]]

                if len(neighbors) > 0:
                    mean_val = np.mean(neighbors)
                    median_val = np.median(neighbors)

                    out[i,j] = 0.6 * median_val + 0.4 * mean_val

    return out.astype(np.uint8)

# ===================== GL DERIVATIVE =====================
def grunwald_letnikov(u, alpha, axis, N=2):
    u = u.astype(np.float32)
    result = np.zeros_like(u)

    for k in range(N):
        coeff = ((-1)**k) * (math.gamma(alpha + 1) /
                 (math.gamma(k + 1) * math.gamma(alpha - k + 1)))

        shifted = np.roll(u, k, axis=axis)
        result += coeff * shifted

    return result

# ===================== FULL FRACTIONAL QTV =====================
def fractional_qtv_denoise(qtv_img, alpha=0.8, lam=0.2, gamma=0.1, iterations=20):
    u = qtv_img.astype(np.float32)

    for t in range(iterations):

        dx = grunwald_letnikov(u, alpha, axis=1)
        dy = grunwald_letnikov(u, alpha, axis=0)

        mag = np.sqrt(dx**2 + dy**2 + 1e-8)

        nx = dx / mag
        ny = dy / mag

        div_x = np.roll(nx, -1, axis=1) - nx
        div_y = np.roll(ny, -1, axis=0) - ny
        div = div_x + div_y

        u = u + lam * (qtv_img - u) + gamma * div

    return np.clip(u, 0, 255).astype(np.uint8)

# ===================== FQTV (GL) =====================
def fqtv_gl(qtv_img, alpha=0.8):

    dx = grunwald_letnikov(qtv_img, alpha, axis=1)
    dy = grunwald_letnikov(qtv_img, alpha, axis=0)

    grad_mag = np.sqrt(dx**2 + dy**2)
    grad_norm = grad_mag / (np.max(grad_mag) + 1e-6)

    out = qtv_img - 0.02 * grad_norm * (qtv_img - np.mean(qtv_img))

    return np.clip(out, 0, 255).astype(np.uint8)

# ===================== METRICS =====================
def compute_metrics(original, denoised):
    mse = mean_squared_error(original.flatten(), denoised.flatten())
    rmse = math.sqrt(mse)
    psnr = peak_signal_noise_ratio(original, denoised, data_range=255)
    ssim = structural_similarity(original, denoised, data_range=255)
    return psnr, ssim, mse, rmse

# ===================== NEQR =====================
def neqr_encode_6qubits(image):
    patch = image[:2, :2]
    qc = QuantumCircuit(6)

    for i in range(2):
        for j in range(2):

            pixel = int(patch[i, j])
            pixel_2bit = pixel // 64
            bin_pixel = format(pixel_2bit, '02b')

            pos_bin = format(i, '01b') + format(j, '01b')

            for idx, bit in enumerate(pos_bin):
                if bit == '1':
                    qc.x(idx)

            for k, bit in enumerate(bin_pixel):
                if bit == '1':
                    qc.cx(0, 4 + k)

            for idx, bit in enumerate(pos_bin):
                if bit == '1':
                    qc.x(idx)

    return qc, patch

# ===================== ALPHA ANALYSIS =====================
def alpha_analysis(clean, noisy):

    # ---- TV TIME ----
    t1 = time.time()
    tv_img = tv_denoise(noisy)
    t2 = time.time()

    # ---- QTV TIME ----
    t3 = time.time()
    qtv_img = qtv_denoise(noisy)
    t4 = time.time()

    print("\n========== TV ==========")
    psnr, ssim, mse, rmse = compute_metrics(clean, tv_img)
    print(f"PSNR={psnr:.4f}, SSIM={ssim:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}")
    print(f"⏱ Time = {t2-t1:.4f} sec")

    print("\n========== QTV ==========")
    psnr, ssim, mse, rmse = compute_metrics(clean, qtv_img)
    print(f"PSNR={psnr:.4f}, SSIM={ssim:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}")
    print(f"⏱ Time = {t4-t3:.4f} sec")

    print("\n========== FQTV ==========")

    best_alpha = 0
    best_psnr = 0

    t5 = time.time()

    for alpha in np.arange(0.1, 1.6, 0.1):
        fqtv_img = fractional_qtv_denoise(qtv_img, alpha)

        psnr, ssim, mse, rmse = compute_metrics(clean, fqtv_img)
        print(f"α={alpha:.1f} | PSNR={psnr:.4f}")

        if psnr > best_psnr:
            best_psnr = psnr
            best_alpha = alpha

    t6 = time.time()

    print("\n🔥 BEST RESULT")
    print(f"Best α = {best_alpha}")
    print(f"Best PSNR = {best_psnr:.4f}")
    print(f"⏱ FQTV Time = {t6-t5:.4f} sec")

    return qtv_img

# ===================== MAIN =====================
def run_pipeline(path):

    total_start = time.time()

    clean = load_image(path)
    noisy = add_spn_noise(clean)

    qtv_img = alpha_analysis(clean, noisy)

    # ---- FINAL FQTV ----
    t1 = time.time()
    fqtv_img = fqtv_gl(qtv_img)
    t2 = time.time()

    print(f"\n⏱ Final FQTV-GL Time = {t2-t1:.4f} sec")

    tv_img = tv_denoise(noisy)

    # DISPLAY
    fig, axes = plt.subplots(1,4, figsize=(16,4))
    titles = ["Noisy", "TV", "QTV", "FQTV"]
    images = [noisy, tv_img, qtv_img, fqtv_img]

    for i in range(4):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(titles[i])
        axes[i].axis('off')

    plt.show()

    # ---- NEQR ----
    t3 = time.time()
    qc, patch = neqr_encode_6qubits(fqtv_img)
    t4 = time.time()

    print("\n2x2 Patch:\n", patch)
    print(qc.draw())

    print(f"⏱ NEQR Time = {t4-t3:.6f} sec")

    total_end = time.time()
    print(f"\n🚀 TOTAL TIME = {total_end-total_start:.4f} sec")

# ===================== RUN =====================
run_pipeline("C:/Users/ASUS/OneDrive/Desktop/project_title/man_file.jpeg")