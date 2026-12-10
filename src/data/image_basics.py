
# ============================================================
# AEGISVISION
# DAY 3 - EXPERIMENT 1
# Digital Image Basics using NumPy and OpenCV
# ============================================================

# Import NumPy for numerical arrays
import numpy as np

# Import OpenCV for image processing
import cv2

# Import Matplotlib for displaying images
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: CREATE A BLANK IMAGE
# ------------------------------------------------------------

# Image dimensions
height = 300
width = 400

# Create a blank image filled with zeros
# Shape: (height, width, 3)
# 3 represents the three color channels
image = np.zeros((height, width, 3), dtype=np.uint8)

# Change the background color to dark gray
# OpenCV uses BGR color order
image[:] = (40, 40, 40)


# ------------------------------------------------------------
# STEP 2: DRAW SHAPES ON THE IMAGE
# ------------------------------------------------------------

# Draw a red rectangle
# BGR color for red = (0, 0, 255)
# Coordinates: top-left (50, 50), bottom-right (200, 150)
cv2.rectangle(image, (50, 50), (200, 150), (0, 0, 255), -1)

# Draw a green circle
# Center = (280, 100), radius = 50
# BGR color for green = (0, 255, 0)
cv2.circle(image, (280, 100), 50, (0, 255, 0), -1)

# Draw a blue line
# Starting point = (50, 220)
# Ending point = (350, 220)
# BGR color for blue = (255, 0, 0)
cv2.line(image, (50, 220), (350, 220), (255, 0, 0), 5)


# ------------------------------------------------------------
# STEP 3: SAVE THE CREATED IMAGE
# ------------------------------------------------------------

# Save the image inside our samples folder
image_path = "data/samples/first_test_image.png"

# Write the image to the disk
cv2.imwrite(image_path, image)

print("Image created and saved successfully!")
print("Saved location:", image_path)


# ------------------------------------------------------------
# STEP 4: LOAD THE IMAGE AGAIN
# ------------------------------------------------------------

# Load the saved image using OpenCV
loaded_image = cv2.imread(image_path)

# Check whether the image loaded successfully
if loaded_image is None:
    print("Error: Image could not be loaded!")

else:
    print("\nImage loaded successfully!")


# ------------------------------------------------------------
# STEP 5: INSPECT IMAGE INFORMATION
# ------------------------------------------------------------

# Get the dimensions of the image array
print("\nImage shape:", loaded_image.shape)

# Extract height, width and number of channels
image_height, image_width, channels = loaded_image.shape

print("Height:", image_height)
print("Width:", image_width)
print("Channels:", channels)

# Get the data type of the pixel values
print("Data type:", loaded_image.dtype)

# Print the minimum and maximum pixel values
print("Minimum pixel value:", loaded_image.min())
print("Maximum pixel value:", loaded_image.max())


# ------------------------------------------------------------
# STEP 6: INSPECT INDIVIDUAL PIXELS
# ------------------------------------------------------------

# Pixel at row 10, column 10
pixel_1 = loaded_image[10, 10]

# Pixel inside the red rectangle
pixel_2 = loaded_image[100, 100]

# Pixel inside the green circle
pixel_3 = loaded_image[100, 280]

# Pixel on the blue line
pixel_4 = loaded_image[220, 200]

print("\nPixel values in BGR order:")

print("Background pixel:", pixel_1)
print("Red rectangle pixel:", pixel_2)
print("Green circle pixel:", pixel_3)
print("Blue line pixel:", pixel_4)


# ------------------------------------------------------------
# STEP 7: CONVERT THE IMAGE TO GRAYSCALE
# ------------------------------------------------------------

# Convert the BGR color image into a grayscale image
gray_image = cv2.cvtColor(loaded_image, cv2.COLOR_BGR2GRAY)

# Print grayscale image dimensions
print("\nGrayscale image shape:", gray_image.shape)

# Save the grayscale image
gray_path = "data/samples/first_test_image_gray.png"

cv2.imwrite(gray_path, gray_image)

print("Grayscale image saved:", gray_path)


# ------------------------------------------------------------
# STEP 8: DISPLAY THE IMAGES
# ------------------------------------------------------------

# Convert BGR into RGB for correct Matplotlib display
rgb_image = cv2.cvtColor(loaded_image, cv2.COLOR_BGR2RGB)

# Create a figure with two display areas
plt.figure(figsize=(12, 5))

# Display original color image
plt.subplot(1, 2, 1)
plt.imshow(rgb_image)
plt.title("Original Color Image")
plt.axis("off")

# Display grayscale image
plt.subplot(1, 2, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

# Adjust spacing between images
plt.tight_layout()

# Display the figure
plt.show()


# ------------------------------------------------------------
# EXPERIMENT COMPLETED
# ------------------------------------------------------------

print("\nDay 3 - Experiment 1 completed successfully!")
