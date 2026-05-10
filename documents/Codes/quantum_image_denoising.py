import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import median_filter
from skimage.restoration import denoise_tv_chambolle



def mse(img1, img2):
    return np.mean((img1 - img2) ** 2)

def fom(mse_val):
    return 1 / (1 + mse_val)

def load_image(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = color.rgb2gray(img)
    return img_as_float(img)

def add_salt_pepper(image, amount=0.1):
    noisy = image.copy()
    num_pixels = int(amount * image.size)

    coords = (
        np.random.randint(0, image.shape[0], num_pixels),
        np.random.randint(0, image.shape[1], num_pixels)
    )

    noisy[coords] = np.random.choice([0, 1], num_pixels)
    return noisy



image_path = r"C:\Users\ASUS\OneDrive\Desktop\project_title\image.tiff"

original = load_image(image_path)
noisy = add_salt_pepper(original, amount=0.15)

# STEP 1: Median Filter (Impulse Noise Removal)
median_img = median_filter(noisy, size=3)

# STEP 2: Total Variation (Edge-preserving smoothing)
tv_img = denoise_tv_chambolle(
    median_img,
    weight=0.08,          # tuned for impulse noise
    max_num_iter=200,
    channel_axis=None
)

results = {
    "Noisy": noisy,
    "Median": median_img,
    "TV Denoised": tv_img
}

print("\n========= PERFORMANCE METRICS =========")
for name, img in results.items():
    mse_val = mse(original, img)
    print(f"\n{name} Image")
    print(f"MSE   : {mse_val:.6f}")
    print(f"PSNR  : {psnr(original, img, data_range=1):.2f} dB")
    print(f"SSIM  : {ssim(original, img, data_range=1):.4f}")
    print(f"FOM   : {fom(mse_val):.6f}")


plt.figure(figsize=(14, 4))
titles = ["Original", "Noisy", "Median", "Median + TV"]
images = [original, noisy, median_img, tv_img]

for i in range(4):
    plt.subplot(1, 4, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
