# -----------------------------------------
# FULL PIPELINE (CORRECTED)
# -----------------------------------------
def run_pipeline(
    image_path,
    noise_amount=0.05,
    median_kernel_size=3,
    tv_weight=0.25,          # ⬅ Increased
    tv_iter=200,             # ⬅ More iterations
    show_plots=True,
    save_results=True,
):

    total_start = time.time()

    # ---- Load Image ----
    original = load_grayscale_image(image_path)

    # ---- Add Noise ----
    noisy = add_salt_pepper_noise(original, amount=noise_amount)

    # ---- Median Filter ----
    median_output = quantum_like_median_filter(noisy, kernel_size=median_kernel_size)

    # ---- TV on Noisy Image (IMPORTANT CHANGE) ----
    tv_output = tv_denoise_chambolle(
        noisy,               # ⬅ APPLY TV DIRECTLY
        weight=tv_weight,
        n_iter_max=tv_iter
    )

    total_time = time.time() - total_start

    # ---- METRICS ----
    psnr_noisy = psnr(original, noisy, data_range=1.0)
    psnr_median = psnr(original, median_output, data_range=1.0)
    psnr_tv = psnr(original, tv_output, data_range=1.0)

    ssim_noisy = ssim(original, noisy, data_range=1.0)
    ssim_median = ssim(original, median_output, data_range=1.0)
    ssim_tv = ssim(original, tv_output, data_range=1.0)

    mse_noisy = mse(original, noisy)
    mse_median = mse(original, median_output)
    mse_tv = mse(original, tv_output)

    fom_noisy = figure_of_merit(mse_noisy)
    fom_median = figure_of_merit(mse_median)
    fom_tv = figure_of_merit(mse_tv)

    # ---- PRINT RESULTS ----
    print("\n================ RESULTS ================")
    print(f"PSNR  : Noisy={psnr_noisy:.2f}, Median={psnr_median:.2f}, TV={psnr_tv:.2f}")
    print(f"SSIM  : Noisy={ssim_noisy:.4f}, Median={ssim_median:.4f}, TV={ssim_tv:.4f}")
    print(f"MSE   : Noisy={mse_noisy:.6f}, Median={mse_median:.6f}, TV={mse_tv:.6f}")
    print(f"FOM   : Noisy={fom_noisy:.6f}, Median={fom_median:.6f}, TV={fom_tv:.6f}")
    print(f"TIME  : {total_time:.4f} seconds")

    # ---- SHOW IMAGES ----
    if show_plots:
        fig, ax = plt.subplots(1, 4, figsize=(14, 4))
        ax[0].imshow(original, cmap="gray"); ax[0].set_title("Original")
        ax[1].imshow(noisy, cmap="gray"); ax[1].set_title("Noisy")
        ax[2].imshow(median_output, cmap="gray"); ax[2].set_title("Median")
        ax[3].imshow(tv_output, cmap="gray"); ax[3].set_title("TV Denoised")
        for a in ax: a.axis("off")
        plt.tight_layout()
        plt.show()

    return original, noisy, median_output, tv_output
