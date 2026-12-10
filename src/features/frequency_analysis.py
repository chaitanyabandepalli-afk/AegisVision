
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 5
# Frequency Domain Analysis using Fourier Transform
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: LOAD THE ORIGINAL AND NOISY IMAGES
# ------------------------------------------------------------

original_path = "data/samples/first_test_image.png"
noisy_path = "data/samples/noisy_image.png"

original = cv2.imread(original_path)

noisy = cv2.imread(noisy_path)

if original is None:
    raise FileNotFoundError("Original image not found!")

if noisy is None:
    raise FileNotFoundError("Noisy image not found!")

print("Images loaded successfully!")


# ------------------------------------------------------------
# STEP 2: CONVERT BOTH IMAGES TO GRAYSCALE
# ------------------------------------------------------------

original_gray = cv2.cvtColor(
    original,
    cv2.COLOR_BGR2GRAY
)

noisy_gray = cv2.cvtColor(
    noisy,
    cv2.COLOR_BGR2GRAY
)

print("Grayscale conversion completed!")


# ------------------------------------------------------------
# STEP 3: CALCULATE FOURIER TRANSFORM
# ------------------------------------------------------------

# Calculate 2D FFT for the original image
original_fft = np.fft.fft2(original_gray)

# Calculate 2D FFT for the noisy image
noisy_fft = np.fft.fft2(noisy_gray)

print("Fourier Transform calculated!")


# ------------------------------------------------------------
# STEP 4: SHIFT LOW FREQUENCIES TO THE CENTER
# ------------------------------------------------------------

# Move the zero-frequency component to the center
original_fft_shifted = np.fft.fftshift(
    original_fft
)

noisy_fft_shifted = np.fft.fftshift(
    noisy_fft
)

print("Frequency shifting completed!")


# ------------------------------------------------------------
# STEP 5: CALCULATE MAGNITUDE SPECTRUM
# ------------------------------------------------------------

# Calculate magnitude of the complex Fourier coefficients
original_magnitude = np.abs(
    original_fft_shifted
)

noisy_magnitude = np.abs(
    noisy_fft_shifted
)

# Apply logarithmic scaling
original_spectrum = np.log1p(
    original_magnitude
)

noisy_spectrum = np.log1p(
    noisy_magnitude
)

print("Magnitude spectra calculated!")


# ------------------------------------------------------------
# STEP 6: NORMALIZE SPECTRA FOR DISPLAY
# ------------------------------------------------------------

# Convert spectrum values into the 0-255 display range
original_spectrum_display = cv2.normalize(
    original_spectrum,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

noisy_spectrum_display = cv2.normalize(
    noisy_spectrum,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)


# ------------------------------------------------------------
# STEP 7: CALCULATE BASIC FREQUENCY STATISTICS
# ------------------------------------------------------------

print("\n===================================")
print("ORIGINAL FREQUENCY STATISTICS")
print("===================================")

print("Mean magnitude:", np.mean(original_magnitude))

print("Standard deviation:",
      np.std(original_magnitude))

print("Maximum magnitude:",
      np.max(original_magnitude))


print("\n===================================")
print("NOISY FREQUENCY STATISTICS")
print("===================================")

print("Mean magnitude:", np.mean(noisy_magnitude))

print("Standard deviation:",
      np.std(noisy_magnitude))

print("Maximum magnitude:",
      np.max(noisy_magnitude))


# ------------------------------------------------------------
# STEP 8: SAVE THE FREQUENCY SPECTRA
# ------------------------------------------------------------

cv2.imwrite(
    "data/samples/original_frequency_spectrum.png",
    original_spectrum_display
)

cv2.imwrite(
    "data/samples/noisy_frequency_spectrum.png",
    noisy_spectrum_display
)

print("\nFrequency spectra saved successfully!")


# ------------------------------------------------------------
# STEP 9: VISUALIZE ORIGINAL AND NOISY SPECTRA
# ------------------------------------------------------------

plt.figure(figsize=(12, 6))


# Original image
plt.subplot(2, 2, 1)

plt.imshow(
    original_gray,
    cmap="gray"
)

plt.title("Original Grayscale Image")

plt.axis("off")


# Original spectrum
plt.subplot(2, 2, 2)

plt.imshow(
    original_spectrum_display,
    cmap="gray"
)

plt.title("Original Image Frequency Spectrum")

plt.axis("off")


# Noisy image
plt.subplot(2, 2, 3)

plt.imshow(
    noisy_gray,
    cmap="gray"
)

plt.title("Noisy Grayscale Image")

plt.axis("off")


# Noisy spectrum
plt.subplot(2, 2, 4)

plt.imshow(
    noisy_spectrum_display,
    cmap="gray"
)

plt.title("Noisy Image Frequency Spectrum")

plt.axis("off")


plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 5 completed successfully!")
