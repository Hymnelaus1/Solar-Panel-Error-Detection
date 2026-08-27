import cv2
import os

# Input and output folders
input_dir = "olaq"
output_dir = "olaq"

# Create the output folder if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Supported file extensions
valid_extensions = (".tif", ".jpg", ".jpeg", ".png")

# Process every file in the folder
for filename in os.listdir(input_dir):
    if filename.lower().endswith(valid_extensions):
        input_path = os.path.join(input_dir, filename)
        # Read the image in grayscale
        image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

        # Strip the extension from the filename and use .png
        name_without_ext = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{name_without_ext}_gray.png")

        # Save
        cv2.imwrite(output_path, image)
        print(f"Saved: {output_path}")
