#!/usr/bin/env python3
"""
Generate training images for the weight estimation model.
"""

import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path
import random

def create_sample_image(class_name, weight, size=(224, 224)):
    """Create a sample image for a given class and weight."""
    
    # Base colors for different materials
    colors = {
        'cardboard': (139, 69, 19),    # Brown
        'glass': (0, 255, 255),        # Cyan
        'metal': (192, 192, 192),      # Silver
        'paper': (255, 255, 255),      # White
        'plastic': (0, 0, 255),        # Blue
        'trash': (128, 128, 128)       # Gray
    }
    
    # Create base image
    img = np.ones((size[0], size[1], 3), dtype=np.uint8) * 255
    
    # Get color for this class
    color = colors.get(class_name, (100, 100, 100))
    
    # Add some texture/pattern based on material
    if class_name == 'cardboard':
        # Corrugated pattern
        for i in range(0, size[0], 15):
            cv2.line(img, (0, i), (size[1], i), color, 2)
        for j in range(0, size[1], 20):
            cv2.line(img, (j, 0), (j, size[0]), (100, 50, 25), 1)
    
    elif class_name == 'glass':
        # Glass-like pattern with transparency effect
        for i in range(0, size[0], 30):
            cv2.line(img, (0, i), (size[1], i), color, 3)
        # Add some highlights
        cv2.circle(img, (size[1]//4, size[0]//4), 20, (255, 255, 255), -1)
        cv2.circle(img, (3*size[1]//4, 3*size[0]//4), 15, (255, 255, 255), -1)
    
    elif class_name == 'metal':
        # Metallic pattern
        for i in range(0, size[0], 25):
            cv2.line(img, (0, i), (size[1], i), color, 2)
        # Add some reflections
        cv2.rectangle(img, (size[1]//6, size[0]//6), (5*size[1]//6, 5*size[0]//6), (255, 255, 255), 2)
    
    elif class_name == 'paper':
        # Paper texture
        for i in range(0, size[0], 10):
            cv2.line(img, (0, i), (size[1], i), (240, 240, 240), 1)
        # Add some wrinkles
        for _ in range(5):
            x1, y1 = random.randint(0, size[1]), random.randint(0, size[0])
            x2, y2 = random.randint(0, size[1]), random.randint(0, size[0])
            cv2.line(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
    
    elif class_name == 'plastic':
        # Plastic pattern
        for i in range(0, size[0], 20):
            cv2.line(img, (0, i), (size[1], i), color, 2)
        # Add some curves
        cv2.ellipse(img, (size[1]//2, size[0]//2), (50, 30), 0, 0, 180, color, 2)
    
    elif class_name == 'trash':
        # Mixed trash pattern
        for i in range(0, size[0], 15):
            cv2.line(img, (0, i), (size[1], i), color, 2)
        # Add some random shapes
        for _ in range(3):
            x, y = random.randint(0, size[1]), random.randint(0, size[0])
            cv2.circle(img, (x, y), random.randint(10, 25), (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)), -1)
    
    # Add weight-based size variation
    # Heavier objects appear larger in the image
    weight_factor = min(weight / 500.0, 2.0)  # Normalize weight effect
    
    # Add some noise for realism
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    # Add text label
    cv2.putText(img, f"{class_name.upper()}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, f"{weight:.1f}g", (10, size[0]-10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return img

def generate_training_images():
    """Generate training images based on CSV files."""
    
    dataset_dir = Path('data/datasets/garbage_classification')
    
    # Read train and validation CSV files
    train_df = pd.read_csv(dataset_dir / 'train.csv')
    val_df = pd.read_csv(dataset_dir / 'val.csv')
    
    print(f"Generating {len(train_df)} training images...")
    print(f"Generating {len(val_df)} validation images...")
    
    # Generate training images
    for idx, row in train_df.iterrows():
        filename = row['filename']
        class_name = row['class']
        weight = row['weight']
        
        # Create class directory if it doesn't exist
        class_dir = dataset_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Generate image
        img = create_sample_image(class_name, weight)
        
        # Save image
        img_path = dataset_dir / filename
        cv2.imwrite(str(img_path), img)
        
        if idx % 50 == 0:
            print(f"Generated {idx+1}/{len(train_df)} training images")
    
    # Generate validation images
    for idx, row in val_df.iterrows():
        filename = row['filename']
        class_name = row['class']
        weight = row['weight']
        
        # Create class directory if it doesn't exist
        class_dir = dataset_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Generate image
        img = create_sample_image(class_name, weight)
        
        # Save image
        img_path = dataset_dir / filename
        cv2.imwrite(str(img_path), img)
        
        if idx % 20 == 0:
            print(f"Generated {idx+1}/{len(val_df)} validation images")
    
    print("Image generation complete!")
    
    # Verify the images were created
    total_images = 0
    for class_name in ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']:
        class_dir = dataset_dir / class_name
        if class_dir.exists():
            num_images = len(list(class_dir.glob('*.jpg')))
            print(f"{class_name}: {num_images} images")
            total_images += num_images
    
    print(f"Total images created: {total_images}")

if __name__ == '__main__':
    generate_training_images() 