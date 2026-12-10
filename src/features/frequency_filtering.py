
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 6
# LOW-PASS AND HIGH-PASS FREQUENCY FILTERING
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: LOAD IMAGE
# ------------------------------------------------------------

image = cv2.imread("data/samples/first_test_image.png")

if image is None:
    raise FileNotFoundError("Image not found!")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Image loaded successfully!")
print("Image shape:", gray.shape)


# ------------------------------------------------------------
# STEP 2: APPLY FOURIER TRANSFORM
# ------------------------------------------------------------

fft = np.fft.fft2(gray)

# Shift zero frequency to the center
fft_shifted = np.fft.fftshift(fft)

print("Fourier Transform completed!")


# ------------------------------------------------------------
# STEP 3: CREATE LOW-PASS AND HIGH-PASS MASKS
# ------------------------------------------------------------

rows, cols = gray.shape

center_row = rows // 2
center_col = cols // 2

# Distance of each frequency coordinate from center
y, x = np.ogrid[:rows, :cols]

distance = np.sqrt(
    (y - center_row) ** 2 +
    (x - center_col) ** 2
)

# Choose a frequency radius
radius = 30

# Low-pass mask keeps frequencies near the center
low_pass_mask = (distance <= radius).astype(np.float32)

# High-pass mask keeps frequencies outside the center
high_pass_mask = 1.0 - low_pass_mask

print("Frequency masks created!")


# ------------------------------------------------------------
# STEP 4: APPLY MASKS TO FREQUENCY SPECTRUM
# ------------------------------------------------------------

low_pass_fft = fft_shifted * low_pass_mask

high_pass_fft = fft_shifted * high_pass_mask

print("Frequency filtering completed!")


# ------------------------------------------------------------
# STEP 5: APPLY INVERSE FOURIER TRANSFORM
# ------------------------------------------------------------

# Shift frequency components back
low_pass_unshifted = np.fft.ifftshift(low_pass_fft)

high_pass_unshifted = np.fft.ifftshift(high_pass_fft)

# Convert frequency representation back into image representation
low_pass_image = np.fft.ifft2(low_pass_unshifted)

high_pass_image = np.fft.ifft2(high_pass_unshifted)

# Take real-valued components
low_pass_image = np.real(low_pass_image)

high_pass_image = np.real(high_pass_image)

print("Inverse Fourier Transform completed!")


# ------------------------------------------------------------
# STEP 6: PREPARE IMAGES FOR DISPLAY
# ------------------------------------------------------------

low_pass_display = cv2.normalize(
    low_pass_image,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

# High-pass output contains positive and negative values.
# Display its absolute magnitude for visualization.
high_pass_magnitude = np.abs(high_pass_image)

high_pass_display = cv2.normalize(
    high_pass_magnitude,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)


# ------------------------------------------------------------
# STEP 7: CREATE FILTERED FREQUENCY SPECTRA
# ------------------------------------------------------------

low_pass_spectrum = np.log1p(np.abs(low_pass_fft))

high_pass_spectrum = np.log1p(np.abs(high_pass_fft))

low_pass_spectrum_display = cv2.normalize(
    low_pass_spectrum,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

high_pass_spectrum_display = cv2.normalize(
    high_pass_spectrum,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)


# ------------------------------------------------------------
# STEP 8: SAVE OUTPUT IMAGES
# ------------------------------------------------------------

cv2.imwrite(
    "data/samples/low_pass_image.png",
    low_pass_display
)

cv2.imwrite(
    "data/samples/high_pass_image.png",
    high_pass_display
)

cv2.imwrite(
    "data/samples/low_pass_spectrum.png",
    low_pass_spectrum_display
)

cv2.imwrite(
    "data/samples/high_pass_spectrum.png",
    high_pass_spectrum_display
)

print("Output images saved successfully!")


# ------------------------------------------------------------
# STEP 9: VISUALIZE ALL RESULTS
# ------------------------------------------------------------

plt.figure(figsize=(14, 9))

plt.subplot(2, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(low_pass_mask, cmap="gray")
plt.title("Low-Pass Mask")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(high_pass_mask, cmap="gray")
plt.title("High-Pass Mask")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(low_pass_display, cmap="gray")
plt.title("Low-Pass Filtered Image")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(high_pass_display, cmap="gray")
plt.title("High-Pass Filtered Image")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(high_pass_spectrum_display, cmap="gray")
plt.title("High-Pass Frequency Spectrum")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 6 completed successfully!")
