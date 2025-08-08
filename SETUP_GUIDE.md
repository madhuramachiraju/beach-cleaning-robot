# Beach Cleaning Robot - Weight Estimation System Setup Guide

## 🚀 Quick Start (Recommended)

For the fastest setup, run the automated quick start script:

```bash
python quick_start.py
```

This will automatically:
1. Check and install dependencies
2. Setup the project environment
3. Download and prepare datasets
4. Train the weight estimation model
5. Test inference with sample images
6. Generate a comprehensive report

## 📋 Manual Setup

If you prefer to set up manually or need to customize the process:

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Environment

```bash
python scripts/download_datasets.py
```

This creates the necessary directory structure and sample data.

### 3. Train the Model

```bash
python train.py --config configs/weight_estimation.yaml
```

### 4. Test Inference

```bash
python inference.py --model_path checkpoints/best_model.pth --image_path data/samples/plastic_sample.jpg --visualize
```

### 5. Evaluate Performance

```bash
python evaluate.py --model_path checkpoints/best_model.pth --data_dir data/datasets/garbage_classification
```

## 🏗️ System Architecture

### Model Components

1. **Weight Estimator**: CNN-based regression model
   - Backbone: ResNet50 (pre-trained)
   - Regression head for weight prediction
   - Classification head for object type
   - Confidence head for uncertainty

2. **Segregation Logic**: Decision-making system
   - Tray threshold: 500g (configurable)
   - Confidence-based adjustments
   - Robot action recommendations

3. **Data Pipeline**: Multi-format dataset support
   - Kaggle dataset compatibility
   - Directory-based organization
   - Synthetic weight generation
   - Data augmentation

### Performance Targets

- **Weight Estimation**: MAE < 50g, RMSE < 100g
- **Classification**: Accuracy > 85%
- **Segregation**: Accuracy > 90%
- **Inference Speed**: < 100ms per image

## 📊 Dataset Information

### Supported Classes
- cardboard (50-200g)
- glass (100-500g)
- metal (200-1000g)
- paper (10-100g)
- plastic (20-300g)
- trash (100-800g)

### Dataset Structure
```
data/datasets/garbage_classification/
├── train.csv
├── val.csv
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

## 🔧 Configuration

The system is configured via `configs/weight_estimation.yaml`:

```yaml
# Model Configuration
model:
  backbone: 'resnet50'
  num_classes: 6
  dropout: 0.3

# Training Configuration
num_epochs: 50
learning_rate: 1e-4
batch_size: 32

# Robot Integration
robot:
  tray_threshold: 500  # grams
  confidence_threshold: 0.7
  max_inference_time: 0.1  # seconds
```

## 🤖 Robot Integration

### Model Outputs
```python
{
    'weight': 250.5,           # Estimated weight in grams
    'confidence': 0.85,        # Prediction confidence (0-1)
    'object_type': 'plastic',  # Object classification
    'segregation': {
        'method': 'tray',      # 'tray' or 'robotic_arm'
        'reasoning': 'Light object (250.5g) - use tray'
    }
}
```

### Robot Actions
- **Tray Collection**: Objects ≤ 500g
- **Robotic Arm**: Objects > 500g
- **Skip Object**: Low confidence predictions

## 📈 Training Process

### Loss Function
Combined loss with weights:
- Weight regression: 1.0
- Classification: 0.3
- Confidence: 0.1

### Data Augmentation
- Horizontal flip (50%)
- Random rotation (50%)
- Brightness/contrast adjustment (30%)
- Hue/saturation adjustment (30%)

### Monitoring
- TensorBoard logging
- WandB integration (optional)
- Checkpoint saving
- Performance metrics tracking

## 🧪 Testing and Evaluation

### Inference Testing
```bash
# Single image
python inference.py --model_path checkpoints/best_model.pth --image_path image.jpg --visualize

# Batch processing
python inference.py --model_path checkpoints/best_model.pth --image_dir images/ --save_results
```

### Performance Evaluation
```bash
python evaluate.py --model_path checkpoints/best_model.pth --data_dir data/datasets/garbage_classification
```

Generates:
- Weight estimation metrics (MAE, RMSE, R²)
- Classification accuracy and confusion matrix
- Segregation decision accuracy
- Performance by weight range
- Comprehensive evaluation report

## 🔄 Real-World Deployment

### 1. Data Collection
- Collect real waste images from beach environments
- Measure actual weights of objects
- Ensure diverse lighting and angle conditions

### 2. Model Retraining
```bash
# Update dataset with real images
# Modify weight ranges in data/dataset.py
python train.py --config configs/weight_estimation.yaml --epochs 100
```

### 3. Hardware Optimization
- Quantize model for edge deployment
- Optimize inference pipeline
- Test on robot hardware

### 4. Performance Monitoring
- Track real-world accuracy
- Monitor inference speed
- Adjust thresholds based on performance

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config
   - Use smaller backbone (ResNet34)
   - Enable gradient checkpointing

2. **Poor Weight Estimation**
   - Check weight ranges in dataset
   - Increase training epochs
   - Add more diverse data

3. **Slow Inference**
   - Use smaller model backbone
   - Enable model quantization
   - Optimize image preprocessing

4. **Dataset Issues**
   - Verify image paths in CSV files
   - Check image formats (JPG, PNG)
   - Ensure proper directory structure

### Debug Commands
```bash
# Check dataset structure
python -c "from data.dataset import GarbageClassificationDataset; print('Dataset OK')"

# Test model loading
python -c "from models.weight_estimator import WeightEstimator; print('Model OK')"

# Verify dependencies
python -c "import torch, cv2, numpy; print('Dependencies OK')"
```

## 📚 Additional Resources

- **README.md**: Project overview and usage
- **QUICK_START_REPORT.md**: Automated setup report
- **logs/**: Training logs and TensorBoard data
- **results/evaluation/**: Evaluation reports and plots
- **checkpoints/**: Saved model checkpoints

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section
2. Review training logs in `logs/` directory
3. Verify dataset structure and configuration
4. Test with sample images first

## 🎯 Next Steps

1. **Immediate**: Run `python quick_start.py` to get started
2. **Short-term**: Add real dataset images and retrain
3. **Medium-term**: Optimize for your specific robot hardware
4. **Long-term**: Deploy and monitor real-world performance

---

**Happy cleaning! 🌊🤖**

*This system is designed to make beach cleaning robots more intelligent and efficient by accurately estimating waste weights and making optimal collection decisions.* 