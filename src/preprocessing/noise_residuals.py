
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 4
# Image Noise, Gaussian Smoothing and Residual Extraction
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: LOAD THE IMAGE
# ------------------------------------------------------------

image_path = "data/samples/first_test_image.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Test image not found!")

print("Image loaded successfully!")

# Convert BGR to RGB for visualization
original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert the image into grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ------------------------------------------------------------
# STEP 2: CREATE ARTIFICIAL GAUSSIAN NOISE
# ------------------------------------------------------------

# Convert the image to floating-point values
image_float = gray.astype(np.float32)

# Set the strength of the artificial noise
noise_strength = 15

# Create random Gaussian noise
# Mean = 0
# Standard deviation = noise_strength
noise = np.random.normal(
    0,
    noise_strength,
    gray.shape
).astype(np.float32)

# Add noise to the image
noisy_image = image_float + noise

# Keep pixel values inside the valid 0-255 range
noisy_image = np.clip(
    noisy_image,
    0,
    255
)

# Convert back to 8-bit image format
noisy_image = noisy_image.astype(np.uint8)

print("\nArtificial noise added successfully!")


# ------------------------------------------------------------
# STEP 3: APPLY GAUSSIAN BLUR
# ------------------------------------------------------------

# Apply Gaussian smoothing to the original grayscale image
blurred_original = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
)

# Apply Gaussian smoothing to the noisy image
blurred_noisy = cv2.GaussianBlur(
    noisy_image,
    (5, 5),
    0
)

print("Gaussian smoothing completed!")


# ------------------------------------------------------------
# STEP 4: EXTRACT RESIDUALS
# ------------------------------------------------------------

# Residual from the original image
original_residual = (
    gray.astype(np.float32)
    - blurred_original.astype(np.float32)
)

# Residual from the noisy image
noisy_residual = (
    noisy_image.astype(np.float32)
    - blurred_noisy.astype(np.float32)
)

print("Residual extraction completed!")


# ------------------------------------------------------------
# STEP 5: CALCULATE RESIDUAL STATISTICS
# ------------------------------------------------------------

print("\n===================================")
print("ORIGINAL IMAGE RESIDUAL STATISTICS")
print("===================================")

print("Mean:", np.mean(original_residual))

print("Standard Deviation:",
      np.std(original_residual))

print("Minimum:",
      np.min(original_residual))

print("Maximum:",
      np.max(original_residual))


print("\n===================================")
print("NOISY IMAGE RESIDUAL STATISTICS")
print("===================================")

print("Mean:", np.mean(noisy_residual))

print("Standard Deviation:",
      np.std(noisy_residual))

print("Minimum:",
      np.min(noisy_residual))

print("Maximum:",
      np.max(noisy_residual))


# ------------------------------------------------------------
# STEP 6: CREATE RESIDUAL VISUALIZATIONS
# ------------------------------------------------------------

# Absolute residual represents the magnitude of the difference
original_residual_abs = np.abs(original_residual)

noisy_residual_abs = np.abs(noisy_residual)

# Normalize residual magnitudes to 0-255 for display
original_residual_display = cv2.normalize(
    original_residual_abs,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

noisy_residual_display = cv2.normalize(
    noisy_residual_abs,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)


# ------------------------------------------------------------
# STEP 7: APPLY LAPLACIAN FILTER
# ------------------------------------------------------------

# Laplacian detects rapid intensity changes
laplacian = cv2.Laplacian(
    gray,
    cv2.CV_64F
)

# Calculate magnitude for visualization
laplacian_abs = np.abs(laplacian)

# Normalize for display
laplacian_display = cv2.normalize(
    laplacian_abs,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

print("\nLaplacian extraction completed!")


# ------------------------------------------------------------
# STEP 8: SAVE EXPERIMENTAL OUTPUTS
# ------------------------------------------------------------

cv2.imwrite(
    "data/samples/noisy_image.png",
    noisy_image
)

cv2.imwrite(
    "data/samples/blurred_image.png",
    blurred_original
)

cv2.imwrite(
    "data/samples/original_residual.png",
    original_residual_display
)

cv2.imwrite(
    "data/samples/noisy_residual.png",
    noisy_residual_display
)

cv2.imwrite(
    "data/samples/laplacian_image.png",
    laplacian_display
)

print("\nAll experimental images saved successfully!")


# ------------------------------------------------------------
# STEP 9: VISUALIZE RESULTS
# ------------------------------------------------------------

plt.figure(figsize=(15, 10))


# Original image
plt.subplot(2, 3, 1)

plt.imshow(gray, cmap="gray")

plt.title("Original Grayscale Image")

plt.axis("off")


# Noisy image
plt.subplot(2, 3, 2)

plt.imshow(noisy_image, cmap="gray")

plt.title("Image with Artificial Noise")

plt.axis("off")


# Blurred image
plt.subplot(2, 3, 3)

plt.imshow(blurred_original, cmap="gray")

plt.title("Gaussian Blurred Image")

plt.axis("off")


# Original residual
plt.subplot(2, 3, 4)

plt.imshow(original_residual_display, cmap="gray")

plt.title("Original Residual Magnitude")

plt.axis("off")


# Noisy residual
plt.subplot(2, 3, 5)

plt.imshow(noisy_residual_display, cmap="gray")

plt.title("Noisy Residual Magnitude")

plt.axis("off")


# Laplacian
plt.subplot(2, 3, 6)

plt.imshow(laplacian_display, cmap="gray")

plt.title("Laplacian Magnitude")

plt.axis("off")


plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 4 completed successfully!")
