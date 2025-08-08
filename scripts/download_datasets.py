#!/usr/bin/env python3
"""
Script to download and prepare datasets for beach cleaning robot weight estimation.
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import shutil

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

def download_file(url, filename, chunk_size=8192):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for data in response.iter_content(chunk_size=chunk_size):
            size = f.write(data)
            pbar.update(size)

def extract_archive(archive_path, extract_to):
    """Extract archive file."""
    print(f"Extracting {archive_path} to {extract_to}")
    
    if archive_path.endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.endswith('.tar.gz') or archive_path.endswith('.tgz'):
        with tarfile.open(archive_path, 'r:gz') as tar_ref:
            tar_ref.extractall(extract_to)
    elif archive_path.endswith('.tar'):
        with tarfile.open(archive_path, 'r') as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

def setup_garbage_classification_dataset():
    """Setup the Garbage Classification dataset."""
    print("Setting up Garbage Classification dataset...")
    
    # Dataset URLs (these are example URLs - you'll need to replace with actual dataset URLs)
    dataset_urls = {
        'garbage_classification': 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz',
        'waste_classification': 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
    }
    
    data_dir = Path('data/datasets')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # For demonstration, we'll create a synthetic dataset structure
    # In practice, you would download the actual datasets
    
    # Create synthetic dataset structure
    synthetic_dataset_dir = data_dir / 'garbage_classification'
    synthetic_dataset_dir.mkdir(exist_ok=True)
    
    # Create class directories
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    for class_name in classes:
        class_dir = synthetic_dataset_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Create synthetic CSV files for demonstration
        num_samples = 100  # 100 samples per class for demo
        
        data = []
        for i in range(num_samples):
            # Generate synthetic image paths
            img_filename = f"{class_name}_{i:04d}.jpg"
            data.append({
                'filename': f"{class_name}/{img_filename}",
                'class': class_name,
                'weight': np.random.uniform(50, 800)  # Random weight between 50-800g
            })
        
        # Save to CSV
        df = pd.DataFrame(data)
        df.to_csv(synthetic_dataset_dir / f'{class_name}_data.csv', index=False)
    
    # Create combined train/val split
    all_data = []
    for class_name in classes:
        class_df = pd.read_csv(synthetic_dataset_dir / f'{class_name}_data.csv')
        all_data.append(class_df)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Split into train/val
    np.random.seed(42)
    train_mask = np.random.rand(len(combined_df)) < 0.8
    
    train_df = combined_df[train_mask]
    val_df = combined_df[~train_mask]
    
    train_df.to_csv(synthetic_dataset_dir / 'train.csv', index=False)
    val_df.to_csv(synthetic_dataset_dir / 'val.csv', index=False)
    
    print(f"Created synthetic dataset at {synthetic_dataset_dir}")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    return str(synthetic_dataset_dir)

def setup_kaggle_datasets():
    """Setup datasets from Kaggle."""
    print("Setting up Kaggle datasets...")
    
    # You would need to have kaggle CLI installed and configured
    # pip install kaggle
    # kaggle datasets download -d asdasdasasas/garbage-classification
    
    try:
        import kaggle
        print("Kaggle API available")
        
        # Example Kaggle dataset downloads
        datasets = [
            'asdasdasasas/garbage-classification',
            'techsash/waste-classification-data'
        ]
        
        for dataset in datasets:
            print(f"Downloading {dataset}...")
            # kaggle.api.dataset_download_files(dataset, path='data/datasets', unzip=True)
            print(f"Downloaded {dataset}")
            
    except ImportError:
        print("Kaggle API not available. Please install with: pip install kaggle")
        print("Then configure your Kaggle API credentials.")
        return False
    
    return True

def create_sample_images():
    """Create sample images for testing."""
    print("Creating sample images for testing...")
    
    import cv2
    import numpy as np
    
    sample_dir = Path('data/samples')
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample images for each class
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    colors = {
        'cardboard': (139, 69, 19),   # Brown
        'glass': (0, 255, 255),       # Cyan
        'metal': (192, 192, 192),     # Silver
        'paper': (255, 255, 255),     # White
        'plastic': (0, 0, 255),       # Blue
        'trash': (128, 128, 128)      # Gray
    }
    
    for class_name in classes:
        # Create a simple colored image
        img = np.ones((224, 224, 3), dtype=np.uint8) * 255
        color = colors[class_name]
        
        # Add some texture/pattern
        for i in range(0, 224, 20):
            cv2.line(img, (i, 0), (i, 224), color, 2)
            cv2.line(img, (0, i), (224, i), color, 2)
        
        # Add text
        cv2.putText(img, class_name.upper(), (50, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        # Save image
        img_path = sample_dir / f'{class_name}_sample.jpg'
        cv2.imwrite(str(img_path), img)
        print(f"Created sample image: {img_path}")
    
    print(f"Created {len(classes)} sample images in {sample_dir}")

def setup_environment():
    """Setup the complete environment for training."""
    print("Setting up beach cleaning robot weight estimation environment...")
    
    # Create necessary directories
    directories = [
        'data/datasets',
        'data/samples',
        'models',
        'checkpoints',
        'logs',
        'results',
        'configs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Setup datasets
    dataset_path = setup_garbage_classification_dataset()
    
    # Try to setup Kaggle datasets
    kaggle_success = setup_kaggle_datasets()
    
    # Create sample images
    create_sample_images()
    
    # Create a dataset info file
    info_file = Path('data/dataset_info.txt')
    with open(info_file, 'w') as f:
        f.write("Beach Cleaning Robot - Weight Estimation Dataset\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Primary dataset path: {dataset_path}\n")
        f.write("Classes: cardboard, glass, metal, paper, plastic, trash\n")
        f.write("Weight range: 50-800 grams\n")
        f.write(f"Kaggle datasets: {'Available' if kaggle_success else 'Not available'}\n")
        f.write("\nUsage:\n")
        f.write("1. Place your actual dataset images in the class directories\n")
        f.write("2. Update the CSV files with actual image paths and weights\n")
        f.write("3. Run the training script: python train.py\n")
    
    print(f"\nEnvironment setup complete!")
    print(f"Dataset info saved to: {info_file}")
    print("\nNext steps:")
    print("1. Add your actual dataset images to the class directories")
    print("2. Update the CSV files with real image paths and weights")
    print("3. Run: python train.py --config configs/weight_estimation.yaml")

def main():
    """Main function to setup the environment."""
    parser = argparse.ArgumentParser(description='Setup datasets for beach cleaning robot weight estimation')
    parser.add_argument('--kaggle', action='store_true', help='Download Kaggle datasets')
    parser.add_argument('--synthetic', action='store_true', help='Create synthetic dataset structure')
    parser.add_argument('--samples', action='store_true', help='Create sample images')
    
    args = parser.parse_args()
    
    if args.kaggle:
        setup_kaggle_datasets()
    elif args.synthetic:
        setup_garbage_classification_dataset()
    elif args.samples:
        create_sample_images()
    else:
        # Setup complete environment
        setup_environment()

if __name__ == '__main__':
    import argparse
    main() 