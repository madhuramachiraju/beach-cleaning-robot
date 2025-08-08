#!/usr/bin/env python3
"""
Real-time inference script for beach cleaning robot weight estimation.
"""

import argparse
import torch
import cv2
import numpy as np
import time
import yaml
import sys
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.weight_estimator import WeightEstimator, SegregationLogic
from utils.visualization import visualize_prediction

class WeightEstimationInference:
    """
    Real-time weight estimation inference for beach cleaning robot.
    """
    
    def __init__(self, model_path, config_path=None, device='auto'):
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else device)
        
        # Load configuration
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {
                'image_size': [224, 224],
                'robot': {'tray_threshold': 500, 'confidence_threshold': 0.7}
            }
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Setup segregation logic
        self.segregation_logic = SegregationLogic(
            tray_threshold=self.config['robot']['tray_threshold']
        )
        
        # Setup transforms
        self.transform = A.Compose([
            A.Resize(self.config['image_size'][0], self.config['image_size'][1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Class names
        self.class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        
    def _load_model(self, model_path):
        """Load trained model from checkpoint."""
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model
        if 'config' in checkpoint:
            config = checkpoint['config']
            model = WeightEstimator(
                backbone=config.get('backbone', 'resnet50'),
                num_classes=config.get('num_classes', 6),
                dropout=config.get('dropout', 0.3)
            )
        else:
            model = WeightEstimator()
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def preprocess_image(self, image):
        """Preprocess image for inference."""
        if isinstance(image, str):
            # Load image from path
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transformed = self.transform(image=image)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        return image_tensor, image
    
    def predict(self, image):
        """
        Perform weight estimation and classification.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            
        Returns:
            dict: Prediction results
        """
        start_time = time.time()
        
        # Preprocess image
        image_tensor, original_image = self.preprocess_image(image)
        
        # Perform inference
        with torch.no_grad():
            predictions = self.model(image_tensor)
        
        # Post-process results
        weight = predictions['weight'].cpu().numpy()
        if weight.ndim == 0:
            weight = weight.item()
        else:
            weight = weight[0]
            
        confidence = predictions['confidence'].cpu().numpy()
        if confidence.ndim == 0:
            confidence = confidence.item()
        else:
            confidence = confidence[0]
            
        object_type_logits = predictions['object_type'].cpu().numpy()
        if object_type_logits.ndim == 1:
            object_type_logits = object_type_logits
        else:
            object_type_logits = object_type_logits[0]
            
        object_type_idx = np.argmax(object_type_logits)
        object_type = self.class_names[object_type_idx]
        object_type_confidence = object_type_logits[object_type_idx]
        
        # Make segregation decision
        segregation_result = self.segregation_logic.decide_collection_method(weight, confidence)
        
        inference_time = time.time() - start_time
        
        return {
            'weight': weight,
            'weight_grams': weight,
            'confidence': confidence,
            'object_type': object_type,
            'object_type_confidence': object_type_confidence,
            'segregation': segregation_result,
            'inference_time': inference_time,
            'original_image': original_image
        }
    
    def predict_batch(self, images):
        """
        Perform batch prediction for multiple images.
        
        Args:
            images: List of input images
            
        Returns:
            list: List of prediction results
        """
        results = []
        for image in images:
            result = self.predict(image)
            results.append(result)
        return results
    
    def is_reliable_prediction(self, prediction):
        """
        Check if prediction is reliable enough for robot action.
        
        Args:
            prediction: Prediction result dictionary
            
        Returns:
            bool: True if prediction is reliable
        """
        confidence_threshold = self.config['robot']['confidence_threshold']
        return prediction['confidence'] >= confidence_threshold
    
    def get_robot_action(self, prediction):
        """
        Get robot action based on prediction.
        
        Args:
            prediction: Prediction result dictionary
            
        Returns:
            dict: Robot action instructions
        """
        if not self.is_reliable_prediction(prediction):
            return {
                'action': 'skip',
                'reason': 'Low confidence prediction',
                'confidence': prediction['confidence']
            }
        
        segregation = prediction['segregation']
        
        if segregation['method'] == 'tray':
            return {
                'action': 'use_tray',
                'weight_estimate': prediction['weight'],
                'confidence': prediction['confidence'],
                'reasoning': segregation['reasoning']
            }
        else:
            return {
                'action': 'use_robotic_arm',
                'weight_estimate': prediction['weight'],
                'confidence': prediction['confidence'],
                'reasoning': segregation['reasoning']
            }

def main():
    parser = argparse.ArgumentParser(description='Weight estimation inference for beach cleaning robot')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--config_path', type=str, default='configs/weight_estimation.yaml',
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization of results')
    parser.add_argument('--save_result', type=str, default=None,
                       help='Save result image to path')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    print("Loading model...")
    inference_engine = WeightEstimationInference(
        model_path=args.model_path,
        config_path=args.config_path,
        device=args.device
    )
    
    # Perform prediction
    print(f"Processing image: {args.image_path}")
    prediction = inference_engine.predict(args.image_path)
    
    # Display results
    print("\n" + "="*50)
    print("WEIGHT ESTIMATION RESULTS")
    print("="*50)
    print(f"Weight Estimate: {prediction['weight']:.1f} grams")
    print(f"Confidence: {prediction['confidence']:.3f}")
    print(f"Object Type: {prediction['object_type']} ({prediction['object_type_confidence']:.3f})")
    print(f"Inference Time: {prediction['inference_time']*1000:.1f} ms")
    print(f"Collection Method: {prediction['segregation']['method']}")
    print(f"Reasoning: {prediction['segregation']['reasoning']}")
    
    # Check reliability
    is_reliable = inference_engine.is_reliable_prediction(prediction)
    print(f"Reliable Prediction: {'Yes' if is_reliable else 'No'}")
    
    # Get robot action
    robot_action = inference_engine.get_robot_action(prediction)
    print(f"\nRobot Action: {robot_action['action']}")
    if 'reasoning' in robot_action:
        print(f"Action Reasoning: {robot_action['reasoning']}")
    
    # Visualize if requested
    if args.visualize or args.save_result:
        try:
            from utils.visualization import visualize_prediction
            result_image = visualize_prediction(prediction)
            
            if args.visualize:
                cv2.imshow('Weight Estimation Result', result_image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            
            if args.save_result:
                cv2.imwrite(args.save_result, result_image)
                print(f"Result saved to: {args.save_result}")
        except ImportError:
            print("Visualization not available - install opencv-python")

if __name__ == '__main__':
    main() 