# ===================== IMPORTS =====================
import numpy as np
import matplotlib.pyplot as plt

from skimage import io, color, img_as_float
from skimage.util import random_noise
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

from qiskit import QuantumCircuit
from qiskit_aer import Aer
from qiskit.compiler import transpile


# ===================== CLASSICAL IMAGE PART =====================
def load_image(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = color.rgb2gray(img)
    return img_as_float(img)

def add_salt_pepper(img, amount=0.1):
    return random_noise(img, mode='s&p', amount=amount)

def neqr_encode(img, q=8):
    # NEQR-inspired (pixel → q-bit integer)
    return (img * (2**q - 1)).astype(int)


# ===================== NEIGHBORHOOD & TV LOGIC =====================
def neighborhood(u, i, j):
    return u[i,j], u[i,j-1], u[i,j+1], u[i-1,j], u[i+1,j]

def gradients(fl, fr, fu, fd):
    return fr - fl, fu - fd

def p_values(f, Dx, Dy):
    return [f + (Dx + Dy),
            f + (Dx - Dy),
            f - (Dx + Dy),
            f - (Dx - Dy),
            f]


# ===================== QUANTUM PART (QISKIT) =====================
def quantum_compare(a, b):
    """
    Quantum comparator (simulated)
    Encodes comparison result into qubit
    """
    qc = QuantumCircuit(1, 1)
    if a > b:
        qc.x(0)
    qc.measure(0, 0)

    backend = Aer.get_backend("aer_simulator")
    qc = transpile(qc, backend)
    result = backend.run(qc, shots=1).result()
    return list(result.get_counts().keys())[0] == '1'

def quantum_median_3(a, b, c):
    """
    Quantum-inspired median of 3 values
    (Comparator + swap = sorting network)
    """
    x, y, z = a, b, c
    if quantum_compare(x, y): x, y = y, x
    if quantum_compare(y, z): y, z = z, y
    if quantum_compare(x, y): x, y = y, x
    return y

def hybrid_quantum_median(vals):
    """
    Hybrid approach:
    Quantum median on small subsets,
    classical aggregation (NISQ-safe)
    """
    m1 = quantum_median_3(vals[0], vals[1], vals[2])
    m2 = quantum_median_3(vals[3], vals[4], vals[5])
    m3 = quantum_median_3(vals[6], vals[7], vals[8])
    return int(np.median([m1, m2, m3, vals[9]]))


# ===================== QUANTUM TV FILTER =====================
def quantum_tv_filter(noisy, iterations=3):
    u = neqr_encode(noisy)

    for _ in range(iterations):
        u_new = u.copy()
        for i in range(1, u.shape[0]-1):
            for j in range(1, u.shape[1]-1):

                f, fl, fr, fu, fd = neighborhood(u, i, j)
                Dx, Dy = gradients(fl, fr, fu, fd)
                pv = p_values(f, Dx, Dy)

                values = [f, fl, fr, fu, fd] + pv
                u_new[i, j] = hybrid_quantum_median(values)

        u = u_new

    return u / 255.0


# ===================== METRICS =====================
def evaluate(orig, out):
    mse = mean_squared_error(orig, out)
    psnr = peak_signal_noise_ratio(orig, out, data_range=1.0)
    ssim = structural_similarity(orig, out, data_range=1.0)
    return mse, psnr, ssim


# ===================== MAIN =====================
if __name__ == "__main__":


    # ---- INPUT IMAGE HERE ----
    image_path = r"C:\Users\ASUS\OneDrive\Desktop\project_title\girl_file.jpeg"   # upload image / same folder

    original = load_image(image_path)
    noisy = add_salt_pepper(original, amount=0.1)

    denoised = quantum_tv_filter(noisy, iterations=3)

    mse, psnr, ssim = evaluate(original, denoised)

    print("MSE :", mse)
    print("PSNR:", psnr)
    print("SSIM:", ssim)

    plt.figure(figsize=(12,4))
    for k,(img,t) in enumerate([
        (original,"Original"),
        (noisy,"Noisy"),
        (denoised,"Quantum TV Output")],1):
        plt.subplot(1,3,k)
        plt.imshow(img, cmap="gray")
        plt.title(t)
        plt.axis("off")
    plt.show()