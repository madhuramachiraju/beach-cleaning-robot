#!/usr/bin/env python3
"""
Main training script for beach cleaning robot weight estimation model.
"""

import argparse
import yaml
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.weight_estimator import create_model
from data.dataset import create_data_loaders
from training.trainer import WeightEstimationTrainer

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Train weight estimation model for beach cleaning robot')
    parser.add_argument('--config', type=str, default='configs/weight_estimation.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, help='Override data directory from config')
    parser.add_argument('--epochs', type=int, help='Override number of epochs from config')
    parser.add_argument('--batch_size', type=int, help='Override batch size from config')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate from config')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.data_dir:
        config['data_dir'] = args.data_dir
    if args.epochs:
        config['num_epochs'] = int(args.epochs)
    if args.batch_size:
        config['batch_size'] = int(args.batch_size)
    if args.learning_rate:
        config['learning_rate'] = float(args.learning_rate)
    
    # Ensure numeric values are properly typed
    config['learning_rate'] = float(config['learning_rate'])
    config['weight_decay'] = float(config['weight_decay'])
    config['num_epochs'] = int(config['num_epochs'])
    config['batch_size'] = int(config['batch_size'])
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("-" * 50)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(config)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = create_model(config)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    print("Setting up trainer...")
    trainer = WeightEstimationTrainer(model, train_loader, val_loader, config)
    
    # Start training
    print("Starting training...")
    trainer.train(config['num_epochs'])
    
    print("Training completed!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")

if __name__ == '__main__':
    main() 