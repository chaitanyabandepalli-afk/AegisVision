
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 3
# Image Statistics and Histograms
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: LOAD THE ORIGINAL AND MODIFIED IMAGES
# ------------------------------------------------------------

original_path = "data/samples/first_test_image.png"
modified_path = "data/samples/modified_image.png"

original = cv2.imread(original_path)
modified = cv2.imread(modified_path)

if original is None:
    raise FileNotFoundError("Original image not found!")

if modified is None:
    raise FileNotFoundError("Modified image not found!")

print("Images loaded successfully!")


# ------------------------------------------------------------
# STEP 2: CONVERT IMAGES TO GRAYSCALE
# ------------------------------------------------------------

original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

modified_gray = cv2.cvtColor(modified, cv2.COLOR_BGR2GRAY)


# ------------------------------------------------------------
# STEP 3: CALCULATE BASIC STATISTICS
# ------------------------------------------------------------

def calculate_statistics(image, image_name):

    print("\n===================================")
    print("Statistics for:", image_name)
    print("===================================")

    # Calculate mean pixel intensity
    mean_value = np.mean(image)

    # Calculate median pixel intensity
    median_value = np.median(image)

    # Calculate minimum pixel value
    minimum_value = np.min(image)

    # Calculate maximum pixel value
    maximum_value = np.max(image)

    # Calculate variance
    variance_value = np.var(image)

    # Calculate standard deviation
    std_value = np.std(image)

    # Print the results
    print("Mean:", mean_value)
    print("Median:", median_value)
    print("Minimum:", minimum_value)
    print("Maximum:", maximum_value)
    print("Variance:", variance_value)
    print("Standard Deviation:", std_value)


# Calculate statistics for original image
calculate_statistics(original_gray, "Original Grayscale Image")

# Calculate statistics for modified image
calculate_statistics(modified_gray, "Modified Grayscale Image")


# ------------------------------------------------------------
# STEP 4: CALCULATE STATISTICS FOR COLOR CHANNELS
# ------------------------------------------------------------

blue_channel, green_channel, red_channel = cv2.split(original)

print("\n===================================")
print("Original Image - Color Statistics")
print("===================================")

print("Blue Mean:", np.mean(blue_channel))
print("Green Mean:", np.mean(green_channel))
print("Red Mean:", np.mean(red_channel))

print("\nBlue Standard Deviation:", np.std(blue_channel))
print("Green Standard Deviation:", np.std(green_channel))
print("Red Standard Deviation:", np.std(red_channel))


# ------------------------------------------------------------
# STEP 5: CALCULATE GRAYSCALE HISTOGRAM
# ------------------------------------------------------------

# Calculate histogram for the original grayscale image
original_histogram = cv2.calcHist(
    [original_gray],
    [0],
    None,
    [256],
    [0, 256]
)

# Calculate histogram for the modified grayscale image
modified_histogram = cv2.calcHist(
    [modified_gray],
    [0],
    None,
    [256],
    [0, 256]
)

print("\nOriginal histogram shape:", original_histogram.shape)
print("Modified histogram shape:", modified_histogram.shape)


# ------------------------------------------------------------
# STEP 6: VISUALIZE GRAYSCALE HISTOGRAMS
# ------------------------------------------------------------

plt.figure(figsize=(12, 5))

# Original image histogram
plt.subplot(1, 2, 1)

plt.plot(original_histogram)

plt.title("Original Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])


# Modified image histogram
plt.subplot(1, 2, 2)

plt.plot(modified_histogram)

plt.title("Modified Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# STEP 7: VISUALIZE RGB COLOR HISTOGRAMS
# ------------------------------------------------------------

# Convert BGR image to RGB
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

# Calculate histograms for the RGB channels
red_histogram = cv2.calcHist(
    [original_rgb], [0], None, [256], [0, 256]
)

green_histogram = cv2.calcHist(
    [original_rgb], [1], None, [256], [0, 256]
)

blue_histogram = cv2.calcHist(
    [original_rgb], [2], None, [256], [0, 256]
)


# Display the three channel histograms
plt.figure(figsize=(10, 6))

plt.plot(red_histogram, label="Red Channel")
plt.plot(green_histogram, label="Green Channel")
plt.plot(blue_histogram, label="Blue Channel")

plt.title("RGB Color Channel Histograms")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# STEP 8: DISPLAY ORIGINAL AND MODIFIED GRAYSCALE IMAGES
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)

plt.imshow(original_gray, cmap="gray")

plt.title("Original Grayscale Image")

plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(modified_gray, cmap="gray")

plt.title("Modified Grayscale Image")

plt.axis("off")


plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 3 completed successfully!")
