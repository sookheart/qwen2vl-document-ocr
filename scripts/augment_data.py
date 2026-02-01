#!/usr/bin/env python3
"""
Image augmentation script for Qwen2-VL training data
Generates 2-3 augmented variations per image with:
- Rotation (-5°, +5°)
- Brightness adjustment (0.8x, 1.2x)
- Slight noise addition
"""

import json
import os
import random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from PIL import Image, ImageEnhance


class ImageAugmenter:
    """Image augmentation utility class"""

    def __init__(self, data_dir: str = "data", num_augments: int = 2):
        """
        Initialize augmenter

        Args:
            data_dir: Directory containing images and train.json
            num_augments: Number of augmented versions per image (2-3)
        """
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.train_json_path = self.data_dir / "train.json"
        self.augmented_dir = self.data_dir / "augmented"
        self.num_augments = min(max(num_augments, 2), 3)  # Ensure 2-3 range

        # Create augmented directory if it doesn't exist
        self.augmented_dir.mkdir(exist_ok=True)

    def rotate_image(self, image: Image.Image, angle: float) -> Image.Image:
        """
        Rotate image by specified angle

        Args:
            image: PIL Image
            angle: Rotation angle in degrees (-5 to +5)

        Returns:
            Rotated PIL Image
        """
        return image.rotate(angle, expand=True, fillcolor=(255, 255, 255))

    def adjust_brightness(self, image: Image.Image, factor: float) -> Image.Image:
        """
        Adjust image brightness

        Args:
            image: PIL Image
            factor: Brightness factor (0.8 or 1.2)

        Returns:
            Brightness-adjusted PIL Image
        """
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)

    def add_noise(self, image: Image.Image, intensity: float = 10) -> Image.Image:
        """
        Add Gaussian noise to image

        Args:
            image: PIL Image
            intensity: Noise intensity (default: 10)

        Returns:
            Noisy PIL Image
        """
        # Convert to numpy array
        img_array = np.array(image).astype(np.float32)

        # Generate Gaussian noise
        noise = np.random.normal(0, intensity, img_array.shape)

        # Add noise and clip to valid range
        noisy_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        # Convert back to PIL Image
        return Image.fromarray(noisy_array)

    def augment_image(self, image: Image.Image, aug_type: int) -> Image.Image:
        """
        Apply augmentation based on type

        Args:
            image: PIL Image
            aug_type: Augmentation type (1, 2, or 3)

        Returns:
            Augmented PIL Image
        """
        if aug_type == 1:
            # Rotation + slight brightness increase
            image = self.rotate_image(image, random.uniform(-5, 5))
            image = self.adjust_brightness(image, 1.2)
        elif aug_type == 2:
            # Rotation opposite direction + brightness decrease
            image = self.rotate_image(image, random.uniform(-5, 5))
            image = self.adjust_brightness(image, 0.8)
        elif aug_type == 3:
            # Rotation + noise
            image = self.rotate_image(image, random.uniform(-5, 5))
            image = self.add_noise(image, intensity=8)

        return image

    def load_dataset(self) -> List[Dict[str, Any]]:
        """
        Load existing dataset from train.json

        Returns:
            List of dataset entries
        """
        if not self.train_json_path.exists():
            print(f"Warning: {self.train_json_path} not found. Starting with empty dataset.")
            return []

        with open(self.train_json_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        return dataset

    def save_dataset(self, dataset: List[Dict[str, Any]]) -> None:
        """
        Save dataset to train.json

        Args:
            dataset: List of dataset entries
        """
        with open(self.train_json_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        print(f"Saved dataset to {self.train_json_path}")

    def augment_dataset(self) -> None:
        """
        Augment entire dataset
        """
        # Load existing dataset
        dataset = self.load_dataset()
        original_count = len(dataset)

        # Get all image files
        image_files = list(self.images_dir.glob("*.png")) + \
                     list(self.images_dir.glob("*.jpg")) + \
                     list(self.images_dir.glob("*.jpeg"))

        if not image_files:
            print(f"No images found in {self.images_dir}")
            return

        print(f"Found {len(image_files)} images to augment")
        print(f"Generating {self.num_augments} augmented versions per image...")

        # Process each image
        for img_path in image_files:
            try:
                # Load original image
                image = Image.open(img_path).convert('RGB')

                # Find corresponding dataset entry
                relative_path = f"data/images/{img_path.name}"
                original_entry = None
                for entry in dataset:
                    if entry.get('image') == relative_path:
                        original_entry = entry
                        break

                # If no entry found, create a basic one
                if original_entry is None:
                    print(f"Warning: No dataset entry found for {img_path.name}, creating basic entry")
                    original_entry = {
                        "id": img_path.stem,
                        "image": relative_path,
                        "conversations": []
                    }
                    dataset.append(original_entry)

                # Generate augmented versions
                for i in range(1, self.num_augments + 1):
                    # Apply augmentation
                    aug_image = self.augment_image(image.copy(), i)

                    # Generate augmented filename
                    aug_filename = f"{img_path.stem}_aug{i}{img_path.suffix}"
                    aug_path = self.augmented_dir / aug_filename

                    # Save augmented image
                    aug_image.save(aug_path, quality=95)

                    # Create new dataset entry (same labels as original)
                    aug_entry = original_entry.copy()
                    aug_entry['id'] = f"{original_entry['id']}_aug{i}"
                    aug_entry['image'] = f"data/augmented/{aug_filename}"

                    # Deep copy conversations to avoid reference issues
                    if 'conversations' in original_entry:
                        aug_entry['conversations'] = [
                            conv.copy() for conv in original_entry['conversations']
                        ]

                    dataset.append(aug_entry)

                    print(f"  Generated: {aug_filename}")

            except Exception as e:
                print(f"Error processing {img_path.name}: {e}")
                continue

        # Save updated dataset
        self.save_dataset(dataset)

        print(f"\nAugmentation complete!")
        print(f"  Original images: {len(image_files)}")
        print(f"  Augmented images: {len(image_files) * self.num_augments}")
        print(f"  Total dataset entries: {len(dataset)} (was {original_count})")
        print(f"  Augmented images saved to: {self.augmented_dir}")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Augment training images for Qwen2-VL fine-tuning"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing images and train.json (default: data)"
    )
    parser.add_argument(
        "--num-augments",
        type=int,
        default=2,
        choices=[2, 3],
        help="Number of augmented versions per image (default: 2)"
    )

    args = parser.parse_args()

    # Create augmenter and run
    augmenter = ImageAugmenter(
        data_dir=args.data_dir,
        num_augments=args.num_augments
    )
    augmenter.augment_dataset()


if __name__ == "__main__":
    main()
