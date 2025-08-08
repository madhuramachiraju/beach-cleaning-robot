#!/usr/bin/env python3
"""
Quick start script for beach cleaning robot weight estimation.
This script automates the entire setup and training process.
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"COMMAND: {command}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✓ SUCCESS")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("✗ ERROR")
        print("Error:", e.stderr)
        return False

def check_dependencies():
    """Check if required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'opencv-python', 'numpy', 'pandas',
        'scikit-learn', 'matplotlib', 'seaborn', 'Pillow', 'albumentations',
        'tqdm', 'tensorboard', 'requests', 'PyYAML'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        
        install_command = f"pip install {' '.join(missing_packages)}"
        if not run_command(install_command, "Installing missing dependencies"):
            print("Failed to install dependencies. Please install manually:")
            print(f"pip install {' '.join(missing_packages)}")
            return False
    
    return True

def setup_environment():
    """Setup the project environment."""
    print("\nSetting up project environment...")
    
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
        print(f"✓ Created directory: {directory}")
    
    return True

def download_datasets():
    """Download and setup datasets."""
    print("\nSetting up datasets...")
    
    # Run the dataset setup script
    if not run_command("python scripts/download_datasets.py", "Setting up datasets"):
        print("Failed to setup datasets. Please run manually:")
        print("python scripts/download_datasets.py")
        return False
    
    return True

def train_model():
    """Train the weight estimation model."""
    print("\nTraining the weight estimation model...")
    
    # Check if we have a GPU
    try:
        import torch
        if torch.cuda.is_available():
            print("✓ GPU detected - will use CUDA for training")
            device = "cuda"
        else:
            print("⚠ No GPU detected - will use CPU for training (this will be slower)")
            device = "cpu"
    except ImportError:
        print("⚠ PyTorch not available")
        device = "cpu"
    
    # Training command
    train_command = "python train.py --config configs/weight_estimation.yaml --epochs 10"
    
    if not run_command(train_command, "Training weight estimation model"):
        print("Failed to train model. Please check the error above.")
        return False
    
    return True

def test_inference():
    """Test the trained model with sample images."""
    print("\nTesting model inference...")
    
    # Check if we have a trained model
    model_path = "checkpoints/best_model.pth"
    if not Path(model_path).exists():
        print("⚠ No trained model found. Skipping inference test.")
        return True
    
    # Check if we have sample images
    sample_dir = Path("data/samples")
    if not sample_dir.exists() or not list(sample_dir.glob("*.jpg")):
        print("⚠ No sample images found. Skipping inference test.")
        return True
    
    # Test inference on a sample image
    sample_image = list(sample_dir.glob("*.jpg"))[0]
    inference_command = f"python inference.py --model_path {model_path} --image_path {sample_image} --visualize"
    
    if not run_command(inference_command, "Testing model inference"):
        print("Failed to test inference. Please check the error above.")
        return False
    
    return True

def generate_report():
    """Generate a comprehensive project report."""
    print("\nGenerating project report...")
    
    report_content = """
# Beach Cleaning Robot - Weight Estimation System
## Quick Start Report

### Project Overview
This system provides weight estimation and segregation capabilities for a beach cleaning robot.
The model analyzes images of waste objects and estimates their weight to determine whether
to use a tray (light objects) or robotic arm (heavy objects) for collection.

### System Components
1. **Weight Estimation Model**: CNN-based regression model for weight prediction
2. **Object Classification**: Multi-class classification for waste types
3. **Segregation Logic**: Decision-making system for collection method
4. **Real-time Inference**: Optimized for robot deployment

### Performance Targets
- Weight Estimation Accuracy: MAE < 50g, RMSE < 100g
- Classification Accuracy: > 85%
- Segregation Accuracy: > 90%
- Inference Speed: < 100ms per image

### Model Architecture
- Backbone: ResNet50 (pre-trained)
- Regression Head: Custom layers for weight estimation
- Classification Head: Multi-class classification
- Confidence Head: Uncertainty estimation

### Training Data
- Classes: cardboard, glass, metal, paper, plastic, trash
- Weight Range: 50-800 grams
- Data Augmentation: Horizontal flip, rotation, brightness/contrast

### Usage Instructions

#### Training
```bash
python train.py --config configs/weight_estimation.yaml
```

#### Inference
```bash
python inference.py --model_path checkpoints/best_model.pth --image_path path/to/image.jpg
```

#### Evaluation
```bash
python evaluate.py --model_path checkpoints/best_model.pth --data_dir data/datasets/garbage_classification
```

### Integration with Robot
The model outputs:
- Estimated weight (grams)
- Confidence score
- Object type classification
- Recommended collection method (tray/robotic arm)

### Next Steps
1. Add real dataset images to the class directories
2. Update CSV files with actual image paths and weights
3. Retrain the model with real data
4. Deploy to robot hardware
5. Monitor performance in real-world conditions

### Support
For issues or questions, refer to the README.md file or check the logs in the logs/ directory.
"""
    
    with open("QUICK_START_REPORT.md", "w") as f:
        f.write(report_content)
    
    print("✓ Generated project report: QUICK_START_REPORT.md")
    return True

def main():
    """Main quick start function."""
    print("🚀 BEACH CLEANING ROBOT - WEIGHT ESTIMATION QUICK START")
    print("=" * 60)
    print("This script will set up and train the weight estimation model.")
    print("Estimated time: 10-30 minutes (depending on hardware)")
    print("=" * 60)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Dependency check failed. Please install missing packages manually.")
        return
    
    # Step 2: Setup environment
    if not setup_environment():
        print("\n❌ Environment setup failed.")
        return
    
    # Step 3: Download datasets
    if not download_datasets():
        print("\n❌ Dataset setup failed.")
        return
    
    # Step 4: Train model
    if not train_model():
        print("\n❌ Model training failed.")
        return
    
    # Step 5: Test inference
    if not test_inference():
        print("\n❌ Inference test failed.")
        return
    
    # Step 6: Generate report
    if not generate_report():
        print("\n❌ Report generation failed.")
        return
    
    print("\n" + "="*60)
    print("🎉 QUICK START COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nYour beach cleaning robot weight estimation system is ready!")
    print("\nWhat's next:")
    print("1. Check the training logs in logs/ directory")
    print("2. View the project report: QUICK_START_REPORT.md")
    print("3. Test with your own images:")
    print("   python inference.py --model_path checkpoints/best_model.pth --image_path your_image.jpg")
    print("4. Evaluate model performance:")
    print("   python evaluate.py --model_path checkpoints/best_model.pth --data_dir data/datasets/garbage_classification")
    print("\nFor real deployment:")
    print("1. Replace synthetic data with real waste images")
    print("2. Retrain with actual weight measurements")
    print("3. Optimize for your specific robot hardware")
    print("4. Deploy and monitor performance")
    
    print("\nHappy cleaning! 🌊🤖")

if __name__ == '__main__':
    main() 