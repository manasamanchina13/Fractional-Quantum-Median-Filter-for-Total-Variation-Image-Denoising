# ==========================================================
# Total Variation Denoising on Cameraman Image (Final Version)
# ==========================================================
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from skimage.restoration import denoise_tv_chambolle   # TV denoising

# ---------------- STEP 1: Load Cameraman Image ----------------
# Put your cameraman image in this folder and update the name if needed
img_path = r"C:\Users\ASUS\OneDrive\Desktop\project_title\cameraman.tif"
# e.g.: cameraman.jpg / cameraman.png / cameraman.tif

if not os.path.exists(img_path):
    raise FileNotFoundError("❌ Cameraman image not found! Check the file path/name.")

# Load directly as grayscale
gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if gray_img is None:
    raise ValueError("❌ Failed to load image. Check format (try .png/.jpg/.tif).")

# Resize to 256x256 (optional – just for consistency)
gray_img = cv2.resize(gray_img, (256, 256))

# ---------------- STEP 2: Add Gaussian Noise ----------------
def add_gaussian_noise(image, mean=0, sigma=20):
    """Add Gaussian noise to simulate corrupted image."""
    noise = np.random.normal(mean, sigma, image.shape)
    noisy = np.clip(image + noise, 0, 255).astype(np.uint8)
    return noisy

noisy_img = add_gaussian_noise(gray_img)

# ---------------- STEP 3: Total Variation Denoising ----------------
def total_variation_denoise(image, weight=0.12):
    """
    Total Variation (TV) denoising using Chambolle's algorithm.
    Compatible with recent scikit-image versions.
    """
    # Convert to float [0,1]
    image_float = image.astype(np.float32) / 255.0

    # Apply TV denoising
    tv_denoised = denoise_tv_chambolle(
        image_float,
        weight=weight,
        eps=1e-4,
        channel_axis=None  # grayscale image
    )

    # Convert back to uint8
    tv_denoised_uint8 = (tv_denoised * 255).astype(np.uint8)
    return tv_denoised_uint8

denoised_img = total_variation_denoise(noisy_img)

# ---------------- STEP 4: Display Results ----------------
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.title("Original Cameraman")
plt.imshow(gray_img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Noisy Cameraman")
plt.imshow(noisy_img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("TV Denoised Cameraman")
plt.imshow(denoised_img, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()

# ---------------- STEP 5: Save Output ----------------
save_dir = r"C:\Users\ASUS\OneDrive\Desktop\project_title"
cv2.imwrite(os.path.join(save_dir, "cameraman_original_gray.png"), gray_img)
cv2.imwrite(os.path.join(save_dir, "cameraman_noisy.png"), noisy_img)
cv2.imwrite(os.path.join(save_dir, "cameraman_tv_denoised.png"), denoised_img)

print("✅ Total Variation Denoising on Cameraman complete!")
print(f"📁 Images saved in: {save_dir}")
