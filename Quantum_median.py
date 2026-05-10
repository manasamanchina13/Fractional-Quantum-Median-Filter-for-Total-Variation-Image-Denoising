import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# --------------------------------------------------
# 1. Load Grayscale Image
# --------------------------------------------------
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Image not found at given path.")
    return img.astype(np.float64) / 255.0


# --------------------------------------------------
# 2. Add Salt & Pepper Noise
# --------------------------------------------------
def add_salt_pepper_noise(image, noise_density=0.1):
    noisy = image.copy()
    h, w = image.shape
    num_pixels = int(noise_density * h * w)

    # Salt
    coords = np.random.randint(0, h, num_pixels), np.random.randint(0, w, num_pixels)
    noisy[coords] = 1.0

    # Pepper
    coords = np.random.randint(0, h, num_pixels), np.random.randint(0, w, num_pixels)
    noisy[coords] = 0.0

    return noisy


# --------------------------------------------------
# 3. QTV Median + TV Refinement (KEY FUNCTION)
# --------------------------------------------------
def quantum_tv_median_denoising(noisy, iterations=7, tv_lambda=0.18):
    denoised = noisy.copy()
    h, w = noisy.shape

    for _ in range(iterations):
        temp = denoised.copy()

        for i in range(1, h - 1):
            for j in range(1, w - 1):

                # Neighborhood Preparation (NP)
                u  = temp[i, j]
                ul = temp[i, j - 1]
                ur = temp[i, j + 1]
                uu = temp[i - 1, j]
                ud = temp[i + 1, j]

                # Gradient Computation
                dx = ur - ul
                dy = uu - ud

                # P-value Computation (PC)
                p0 = u
                p1 = u + dx
                p2 = u - dx
                p3 = u + dy
                p4 = u - dy

                # Median Function (MF)
                candidates = [
                    uu, ud, ul, ur,
                    p0, p1, p2, p3, p4
                ]

                median_val = np.median(candidates)

                # TV refinement for clarity
                tv_term = (ul + ur + uu + ud) / 4.0

                denoised[i, j] = (
                    (1 - tv_lambda) * median_val +
                    tv_lambda * tv_term
                )

    return denoised


# --------------------------------------------------
# 4. Metrics
# --------------------------------------------------
def compute_rmse(original, processed):
    return np.sqrt(np.mean((original - processed) ** 2))


def compute_metrics(original, denoised):
    rmse = compute_rmse(original, denoised)
    psnr = peak_signal_noise_ratio(original, denoised, data_range=1.0)
    ssim = structural_similarity(original, denoised, data_range=1.0)
    return rmse, psnr, ssim


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------
if __name__ == "__main__":

    image_path = r"C:\Users\ASUS\OneDrive\Desktop\project_title\image.tiff"
    noise_density = 0.1
    iterations = 7
    tv_lambda = 0.18

    # Load image
    original = load_image(image_path)

    # Add noise
    noisy = add_salt_pepper_noise(original, noise_density)

    # Start time
    start_time = time.time()

    # QTV Denoising
    denoised = quantum_tv_median_denoising(
        noisy,
        iterations=iterations,
        tv_lambda=tv_lambda
    )

    exec_time = time.time() - start_time

    # Metrics
    rmse, psnr, ssim = compute_metrics(original, denoised)

    print("\n===== QTV DENOISING RESULTS =====")
    print(f"Noise Density : {noise_density}")
    print(f"Iterations    : {iterations}")
    print(f"TV Lambda     : {tv_lambda}")
    print(f"RMSE          : {rmse:.4f}")
    print(f"PSNR          : {psnr:.2f} dB")
    print(f"SSIM          : {ssim:.4f}")
    print(f"Time          : {exec_time:.4f} sec")

    # Save output images
    cv2.imwrite("original.png", (original * 255).astype(np.uint8))
    cv2.imwrite("noisy.png", (noisy * 255).astype(np.uint8))
    cv2.imwrite("qtv_denoised.png", (denoised * 255).astype(np.uint8))

    # --------------------------------------------------
    # Paper-Style Visualization
    # --------------------------------------------------
    plt.figure(figsize=(13, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(noisy, cmap="gray")
    plt.title("Noisy")
    plt.xlabel(r"$\sigma = 0.1$")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(denoised, cmap="gray")
    plt.title("QTV Denoised")
    plt.xlabel(f"RMSE = {rmse:.2f}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
