import numpy as np
import matplotlib.pyplot as plt
import time

from skimage import io, color, img_as_float
from skimage.transform import resize
from skimage.restoration import denoise_tv_chambolle
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)
from skimage.filters import sobel

from qiskit import QuantumCircuit
from qiskit_aer import Aer
from qiskit.compiler import transpile


# ===================== IMAGE LOAD =====================
def load_image(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = color.rgb2gray(img)
    img = img_as_float(img)
    img = resize(img, (256, 256))
    return img


# ===================== GAUSSIAN NOISE =====================
def add_gaussian_noise(img, sigma):
    sigma_norm = sigma / 255.0
    noise = np.random.normal(0, sigma_norm, img.shape)
    return np.clip(img + noise, 0, 1)


# ===================== FOM =====================
def compute_fom(reference, test):
    ref_edges = sobel(reference) > 0.05
    test_edges = sobel(test) > 0.05

    ref_pts = np.argwhere(ref_edges)
    test_pts = np.argwhere(test_edges)

    if len(ref_pts) == 0 or len(test_pts) == 0:
        return 0

    fom = 0
    for p in test_pts:
        d = np.min(np.sum((ref_pts - p) ** 2, axis=1))
        fom += 1 / (1 + d)

    return fom / max(len(ref_pts), len(test_pts))


# ===================== QUANTUM COMPARATOR =====================
def quantum_compare(a, b):
    """
    Hybrid quantum comparator using Qiskit
    Returns True if a > b
    """
    qc = QuantumCircuit(1, 1)

    if a > b:
        qc.x(0)

    qc.measure(0, 0)

    backend = Aer.get_backend("aer_simulator")
    qc = transpile(qc, backend)
    result = backend.run(qc, shots=1).result()

    return list(result.get_counts().keys())[0] == '1'


# ===================== QUANTUM MEDIAN OF 3 =====================
def quantum_median_3(a, b, c):
    x, y, z = a, b, c

    if quantum_compare(x, y): x, y = y, x
    if quantum_compare(y, z): y, z = z, y
    if quantum_compare(x, y): x, y = y, x

    return y


# ===================== QUANTUM TV =====================
def neighborhood(u, i, j):
    return u[i,j], u[i,j-1], u[i,j+1], u[i-1,j], u[i+1,j]

def gradients(fl, fr, fu, fd):
    return fr - fl, fu - fd

def p_values(f, Dx, Dy):
    return [f + Dx + Dy, f + Dx - Dy, f - Dx + Dy, f - Dx - Dy, f]

def quantum_tv(noisy, iterations=5):
    u = noisy.copy()

    for _ in range(iterations):
        u_new = u.copy()
        for i in range(1, u.shape[0]-1):
            for j in range(1, u.shape[1]-1):

                f, fl, fr, fu, fd = neighborhood(u, i, j)
                Dx, Dy = gradients(fl, fr, fu, fd)
                values = [f, fl, fr, fu, fd] + p_values(f, Dx, Dy)

                # ---- HYBRID QUANTUM MEDIAN SELECTION ----
                m1 = quantum_median_3(values[0], values[1], values[2])
                m2 = quantum_median_3(values[3], values[4], values[5])
                m3 = quantum_median_3(values[6], values[7], values[8])

                u_new[i, j] = np.median([m1, m2, m3, values[9]])

        u = u_new

    return u


# ===================== MAIN =====================
if __name__ == "__main__":

    image_path = "girl_file.jpeg"  # <-- INPUT IMAGE
    original = load_image(image_path)

    sigma = 10  # Gaussian noise level (article-like)
    noisy = add_gaussian_noise(original, sigma)

    # Classical TV
    t0 = time.time()
    tv_out = denoise_tv_chambolle(noisy, weight=0.12)
    tv_time = time.time() - t0

    # Quantum TV
    t1 = time.time()
    qtv_out = quantum_tv(noisy, iterations=5)
    qtv_time = time.time() - t1

    # Metrics
    mse_tv = mean_squared_error(original, tv_out)
    mse_qtv = mean_squared_error(original, qtv_out)

    psnr_tv = peak_signal_noise_ratio(original, tv_out, data_range=1.0)
    psnr_qtv = peak_signal_noise_ratio(original, qtv_out, data_range=1.0)

    ssim_tv = structural_similarity(original, tv_out, data_range=1.0)
    ssim_qtv = structural_similarity(original, qtv_out, data_range=1.0)

    fom_tv = compute_fom(original, tv_out)
    fom_qtv = compute_fom(original, qtv_out)

    print("TV  -> MSE:", mse_tv, "PSNR:", psnr_tv, "SSIM:", ssim_tv, "FOM:", fom_tv, "Time:", tv_time)
    print("QTV -> MSE:", mse_qtv, "PSNR:", psnr_qtv, "SSIM:", ssim_qtv, "FOM:", fom_qtv, "Time:", qtv_time)

    # Display
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1); plt.imshow(noisy, cmap="gray"); plt.title("Noisy"); plt.axis("off")
    plt.subplot(1,3,2); plt.imshow(tv_out, cmap="gray"); plt.title("TV"); plt.axis("off")
    plt.subplot(1,3,3); plt.imshow(qtv_out, cmap="gray"); plt.title("Quantum TV"); plt.axis("off")
    plt.tight_layout()
    plt.show()