import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.restoration import denoise_tv_chambolle
from scipy.ndimage import median_filter
img_path = r"C:\Users\ASUS\OneDrive\Desktop\project_title\Codes\image_input.jpeg"
img = io.imread(img_path)
if img.ndim == 3:
    img = color.rgb2gray(img)

img = img.astype(np.float64)
img = img / img.max()   
noise_density = 0.05
noisy_img = img.copy()
total_pixels = img.shape[0] * img.shape[1]
num_noisy_pixels = int(noise_density * total_pixels)
rows = np.random.randint(0, img.shape[0], num_noisy_pixels)
cols = np.random.randint(0, img.shape[1], num_noisy_pixels)
noisy_img[rows, cols] = np.random.choice([0.0, 1.0], num_noisy_pixels)
median_img = median_filter(noisy_img, size=3)
tv_img = denoise_tv_chambolle(
    median_img,
    weight=0.12,
    max_num_iter=200
)
def calculate_mse(original, processed):
    return np.mean((original - processed) ** 2)
def calculate_fom(mse_value):
    return 1 / (1 + mse_value)
mse_noisy = calculate_mse(img, noisy_img)
mse_median = calculate_mse(img, median_img)
mse_tv = calculate_mse(img, tv_img)

print("\n----- PERFORMANCE ANALYSIS -----")
print("\nNoisy Image")
print("MSE :", mse_noisy)
print("PSNR:", psnr(img, noisy_img))
print("SSIM:", ssim(img, noisy_img, data_range=1))
print("FOM :", calculate_fom(mse_noisy))

print("\nMedian Filtered Image")
print("MSE :", mse_median)
print("PSNR:", psnr(img, median_img))
print("SSIM:", ssim(img, median_img, data_range=1))
print("FOM :", calculate_fom(mse_median))

print("\nMedian + TV Image")
print("MSE :", mse_tv)
print("PSNR:", psnr(img, tv_img))
print("SSIM:", ssim(img, tv_img, data_range=1))
print("FOM :", calculate_fom(mse_tv))
plt.figure(figsize=(12, 4))

plt.subplot(221)
plt.imshow(img, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(222)
plt.imshow(noisy_img, cmap='gray')
plt.title("Noisy")
plt.axis('off')

plt.subplot(223)
plt.imshow(median_img, cmap='gray')
plt.title("Median Filter")
plt.axis('off')

plt.subplot(224)
plt.imshow(tv_img, cmap='gray')
plt.title("Median + TV")
plt.axis('off')

plt.tight_layout()
plt.show()