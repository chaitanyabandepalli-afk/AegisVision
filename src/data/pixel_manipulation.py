
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 2
# Pixel Manipulation, NumPy Slicing and Color Channels
# ============================================================

import numpy as np
import cv2
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: LOAD OUR PREVIOUSLY CREATED IMAGE
# ------------------------------------------------------------

image_path = "data/samples/first_test_image.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        "Image not found. Run image_basics.py first."
    )

print("Image loaded successfully!")
print("Image shape:", image.shape)


# ------------------------------------------------------------
# STEP 2: ACCESS INDIVIDUAL PIXELS
# ------------------------------------------------------------

# Access pixel at row 100, column 100
pixel = image[100, 100]

print("\nPixel at row 100, column 100:")
print("BGR values:", pixel)

# Access the individual color values
blue_value = pixel[0]
green_value = pixel[1]
red_value = pixel[2]

print("Blue:", blue_value)
print("Green:", green_value)
print("Red:", red_value)


# ------------------------------------------------------------
# STEP 3: MODIFY A SINGLE PIXEL
# ------------------------------------------------------------

# Create a copy of the original image
modified_image = image.copy()

# Change one pixel to white
# White in BGR = (255, 255, 255)
modified_image[10, 10] = (255, 255, 255)

print("\nOne pixel changed to white.")
print("Modified pixel:", modified_image[10, 10])


# ------------------------------------------------------------
# STEP 4: MODIFY A REGION USING NUMPY SLICING
# ------------------------------------------------------------

# Modify a rectangular region of the image
# Rows: 160 to 219
# Columns: 180 to 239

modified_image[160:220, 180:240] = (255, 255, 0)

# BGR (255, 255, 0) represents cyan
# We changed a region, not just one pixel

print("\nRectangular region modified successfully!")


# ------------------------------------------------------------
# STEP 5: EXTRACT A REGION OF INTEREST (ROI)
# ------------------------------------------------------------

# Extract the red rectangle area from our original image
# Rows: 50 to 149
# Columns: 50 to 199

roi = image[50:150, 50:200]

print("\nRegion of Interest extracted!")
print("ROI shape:", roi.shape)


# ------------------------------------------------------------
# STEP 6: SPLIT COLOR CHANNELS
# ------------------------------------------------------------

# Split the image into Blue, Green and Red channels
blue_channel, green_channel, red_channel = cv2.split(image)

print("\nColor channels separated successfully!")

print("Blue channel shape:", blue_channel.shape)
print("Green channel shape:", green_channel.shape)
print("Red channel shape:", red_channel.shape)


# ------------------------------------------------------------
# STEP 7: RECONSTRUCT THE ORIGINAL IMAGE
# ------------------------------------------------------------

# Merge the three channels back into a color image
reconstructed_image = cv2.merge(
    (blue_channel, green_channel, red_channel)
)

print("\nImage reconstructed from channels!")

# Compare original and reconstructed image
difference = cv2.absdiff(image, reconstructed_image)

print("Maximum reconstruction difference:", difference.max())


# ------------------------------------------------------------
# STEP 8: SAVE OUR EXPERIMENTAL OUTPUTS
# ------------------------------------------------------------

cv2.imwrite(
    "data/samples/modified_image.png",
    modified_image
)

cv2.imwrite(
    "data/samples/roi_rectangle.png",
    roi
)

cv2.imwrite(
    "data/samples/reconstructed_image.png",
    reconstructed_image
)

print("\nImages saved successfully!")


# ------------------------------------------------------------
# STEP 9: VISUALIZE ALL RESULTS
# ------------------------------------------------------------

# Convert BGR images to RGB for Matplotlib
original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

modified_rgb = cv2.cvtColor(
    modified_image,
    cv2.COLOR_BGR2RGB
)

roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

reconstructed_rgb = cv2.cvtColor(
    reconstructed_image,
    cv2.COLOR_BGR2RGB
)

# Create a visualization containing six panels
plt.figure(figsize=(14, 10))


# Original image
plt.subplot(2, 3, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")


# Modified image
plt.subplot(2, 3, 2)
plt.imshow(modified_rgb)
plt.title("Modified Pixels and Region")
plt.axis("off")


# Extracted region
plt.subplot(2, 3, 3)
plt.imshow(roi_rgb)
plt.title("Region of Interest (ROI)")
plt.axis("off")


# Blue channel
plt.subplot(2, 3, 4)
plt.imshow(blue_channel, cmap="gray")
plt.title("Blue Channel")
plt.axis("off")


# Green channel
plt.subplot(2, 3, 5)
plt.imshow(green_channel, cmap="gray")
plt.title("Green Channel")
plt.axis("off")


# Red channel
plt.subplot(2, 3, 6)
plt.imshow(red_channel, cmap="gray")
plt.title("Red Channel")
plt.axis("off")


plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 2 completed successfully!")
