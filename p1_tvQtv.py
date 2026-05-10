# ===================== IMPORTS =====================
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_squared_error
from qiskit import QuantumCircuit
import math

np.random.seed(0)

# ===================== LOAD IMAGE =====================
def load_image(path):
    img = Image.open(path).convert("L").resize((128,128))
    return np.array(img)

# ===================== ADD STRONG NOISE =====================
def add_spn_noise(image, error_rate=0.2):   # 🔥 increased noise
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

# ===================== GRUNWALD =====================
def grunwald_letnikov(u, alpha, axis, N=3):
    u = u.astype(np.float32)
    result = np.zeros_like(u)

    for k in range(N):
        coeff = ((-1)**k) * (math.gamma(alpha + 1) /
                 (math.gamma(k + 1) * math.gamma(alpha - k + 1)))

        shifted = np.roll(u, k, axis=axis)
        result += coeff * shifted

    return result

# ===================== FQTV (TUNED) =====================
def fractional_qtv_denoise(qtv_img, alpha=0.8, lam=0.2, gamma=0.03, iterations=15):

    u = qtv_img.astype(np.float32)

    for _ in range(iterations):

        dx = grunwald_letnikov(u, alpha, axis=1)
        dy = grunwald_letnikov(u, alpha, axis=0)

        mag = np.sqrt(dx**2 + dy**2 + 1e-8)

        nx = dx / mag
        ny = dy / mag

        div = (np.roll(nx, -1, axis=1) - nx) + (np.roll(ny, -1, axis=0) - ny)

        # 🔥 adaptive update
        weight = np.exp(-mag / 20)

        u = u + lam * (qtv_img - u) + gamma * weight * div

    return np.clip(u, 0, 255).astype(np.uint8)

# ===================== METRICS =====================
def compute_metrics(original, denoised):
    mse = mean_squared_error(original.flatten(), denoised.flatten())
    rmse = math.sqrt(mse)
    psnr = peak_signal_noise_ratio(original, denoised, data_range=255)
    ssim = structural_similarity(original, denoised, data_range=255)
    return psnr, ssim, mse, rmse

# ===================== PATCHES =====================
def extract_2x2(image):
    patches = []
    for i in range(0, image.shape[0], 2):
        for j in range(0, image.shape[1], 2):
            patch = image[i:i+2, j:j+2]
            if patch.shape == (2,2):
                patches.append(patch)
    return patches

# ===================== NEQR (6-QUBIT) =====================
def neqr_encode_6qubits(patch):

    qc = QuantumCircuit(6)

    qc.h(0)
    qc.h(1)

    for i in range(2):
        for j in range(2):

            pixel = int(patch[i, j])
            pixel_4bit = pixel // 16
            binary = format(pixel_4bit, '04b')

            if i == 1:
                qc.x(0)
            if j == 1:
                qc.x(1)

            for k, bit in enumerate(binary):
                if bit == '1':
                    qc.ccx(0, 1, 2+k)

            if i == 1:
                qc.x(0)
            if j == 1:
                qc.x(1)

    return qc

# ===================== MAIN =====================
def run_pipeline(path):

    clean = load_image(path)
    noisy = add_spn_noise(clean)

    tv_img = tv_denoise(noisy)
    qtv_img = qtv_denoise(noisy)
    fqtv_img = fractional_qtv_denoise(qtv_img)

    print("\n=== METRICS ===")
    print("TV:", compute_metrics(clean, tv_img))
    print("QTV:", compute_metrics(clean, qtv_img))
    print("FQTV:", compute_metrics(clean, fqtv_img))

    # DISPLAY
    fig, axes = plt.subplots(1,4, figsize=(16,4))
    titles = ["Noisy", "TV", "QTV", "FQTV"]
    images = [noisy, tv_img, qtv_img, fqtv_img]

    for i in range(4):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(titles[i])
        axes[i].axis('off')

    plt.show()

    # NEQR
    patches = extract_2x2(fqtv_img)

    for idx, patch in enumerate(patches[:2]):
        qc = neqr_encode_6qubits(patch)

        print(f"\n⚛️ NEQR Circuit (Patch {idx+1})")
        print(qc.draw('text'))

# ===================== RUN =====================
run_pipeline("C:/Users/ASUS/OneDrive/Desktop/project_title/man_file.jpeg")