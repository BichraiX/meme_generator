#!/usr/bin/env python3
"""
Script to normalize all images to 1024x1024 resolution while maintaining aspect ratio
and adding padding where necessary.
"""

import os
import glob
from PIL import Image
import numpy as np
from tqdm import tqdm

def normalize_image(image_path, output_path, target_size=(1024, 1024)):
    """
    Normalize an image to 1024x1024 while maintaining aspect ratio and adding padding.
    """
    try:
        # Open image
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Get current dimensions
        width, height = img.size
        
        # Calculate scaling factor to fit within target size while maintaining aspect ratio
        scale = min(target_size[0] / width, target_size[1] / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create new image with padding
        new_img = Image.new('RGB', target_size, (0, 0, 0))
        
        # Calculate padding
        left = (target_size[0] - new_width) // 2
        top = (target_size[1] - new_height) // 2
        
        # Paste resized image onto padded background
        new_img.paste(img, (left, top))
        
        # Save normalized image
        new_img.save(output_path, quality=95)
        return True
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False

def process_directory(input_dir, output_dir=None):
    """
    Process all images in a directory and its subdirectories.
    """
    if output_dir is None:
        output_dir = input_dir
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))
    
    print(f"Found {len(image_files)} images in {input_dir}")
    
    # Process each image
    resolutions = {}
    success_count = 0
    
    for img_path in tqdm(image_files):
        try:
            # Get original resolution
            with Image.open(img_path) as img:
                resolution = f"{img.size[0]}x{img.size[1]}"
                resolutions[resolution] = resolutions.get(resolution, 0) + 1
            
            # Determine output path while maintaining directory structure
            rel_path = os.path.relpath(img_path, input_dir)
            output_path = os.path.join(output_dir, rel_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Normalize image
            if normalize_image(img_path, output_path):
                success_count += 1
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print("\nImage resolution statistics before normalization:")
    for res, count in sorted(resolutions.items(), key=lambda x: -x[1]):
        print(f"{res}: {count} images")
    
    print(f"\nSuccessfully normalized {success_count} out of {len(image_files)} images")

if __name__ == "__main__":
    # Process combined dataset
    # combined_dataset_path = "/users/eleves-a/2022/amine.chraibi/meme_generator/combined_dataset/images"
    # print("\nProcessing combined dataset images...")
    # process_directory(combined_dataset_path)
    
    # Process additional dataset
    additional_dataset_path = "/Data/amine.chraibi/image_dataset"
    print("\nProcessing additional dataset images...")
    process_directory(additional_dataset_path) 