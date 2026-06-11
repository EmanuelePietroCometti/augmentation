import cv2
import os
from src.apply_transformation import apply_transformation

def main():
    INPUT_FOLDER = "input"
    OUTPUT_BASE_PATH = "output"
    NUM_VARIANTS = 3

    print(f"Starting apply transformation on '{INPUT_FOLDER}' contents...")

    for img in os.listdir(INPUT_FOLDER):
        img_path = os.path.join(INPUT_FOLDER, img)
        apply_transformation(img_path, OUTPUT_BASE_PATH, num_variants=NUM_VARIANTS)

    print("Transformation successfully applied!")


if __name__ == "__main__":
    main()