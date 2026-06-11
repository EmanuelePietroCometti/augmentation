import albumentations as A
import cv2
import os

def apply_transformation(input_path, output_base_path, num_variants=5):
    """
    Loads an image, saves the original copy, applies an Albumentations 
    transformation pipeline multiple times, and saves the resulting variants.
    
    Args:
        input_path (str): Path to the source image.
        output_base_path (str): Directory where variants will be saved.
        num_variants (int): The number of augmented images to generate.
    """
    # Define the transformation pipeline
    transform = A.Compose([
        A.Equalize(mode='cv', by_channels=True, p=1.0),
        A.ColorJitter(brightness_range=[0.8, 1.2], contrast_range=[0.8, 1.2], saturation_range=[0.8, 1.2], hue_range=[-0.5, 0.5], p=0.5),
        A.RandomBrightnessContrast(brightness_range=[-0.2, 0.2], contrast_range=[-0.2, 0.2], brightness_by_max=False, ensure_safe_output=True, p=0.5),
        A.Illumination(mode="linear", intensity_range=[0.01, 0.2], effect_type="both", angle_range=[0, 360], center_range=[0.1, 0.9], sigma_range=[0.2, 1], p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5)
    ])

    # Load the image using OpenCV (loads in BGR format)
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"Error: Could not load image at '{input_path}'. Please check the path.")

    # Extract base filename and extension to construct unique names
    base_name = os.path.basename(input_path)
    name, ext = os.path.splitext(base_name)

    # Save the original image
    # Construct the path for the original image
    original_filename = f"{name}_original{ext}"
    original_output_path = os.path.join(output_base_path, original_filename)
    
    # Save it directly (it's already in BGR format, which cv2.imwrite expects)
    success_orig = cv2.imwrite(original_output_path, image)
    if success_orig:
        print(f"Success: Original image saved to '{original_output_path}'")
    else:
        print("Error: Failed to save the original image.")

    # Convert BGR to RGB for Albumentations processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Loop to generate the requested number of variants
    for i in range(num_variants):
        # Apply the transformations (results vary each loop due to internal pipeline probabilities)
        transformed = transform(image=image_rgb)
        transformed_image_rgb = transformed["image"]

        # Convert back to BGR for OpenCV saving requirements
        transformed_image_bgr = cv2.cvtColor(transformed_image_rgb, cv2.COLOR_RGB2BGR)

        # Construct a unique output path for variants (e.g., "image_variant_1.jpg")
        output_filename = f"{name}_variant_{i+1}{ext}"
        output_path = os.path.join(output_base_path, output_filename)
        
        # Save the output image variant
        success_var = cv2.imwrite(output_path, transformed_image_bgr)
        
        # Provide console feedback
        if success_var:
            print(f"Success: Variant {i+1}/{num_variants} saved to '{output_path}'")
        else:
            print(f"Error: Failed to save variant {i+1}.")