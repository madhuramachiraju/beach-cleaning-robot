#!/usr/bin/env python3
"""
Evaluation script for beach cleaning robot weight estimation model.
"""

import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, confusion_matrix
import cv2

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.weight_estimator import WeightEstimator, SegregationLogic
from data.dataset import GarbageClassificationDataset, WeightEstimationDataset
from utils.visualization import create_weight_distribution_plot, plot_training_history

class WeightEstimationEvaluator:
    """
    Comprehensive evaluator for weight estimation model.
    """
    
    def __init__(self, model_path, config_path, device='auto'):
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else device)
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Setup segregation logic
        self.segregation_logic = SegregationLogic(
            tray_threshold=self.config['robot']['tray_threshold']
        )
        
        # Class names
        self.class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        
    def _load_model(self, model_path):
        """Load trained model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'config' in checkpoint:
            config = checkpoint['config']
            model = WeightEstimator(
                backbone=config.get('backbone', 'resnet50'),
                num_classes=config.get('num_classes', 6),
                dropout=config.get('dropout', 0.3)
            )
        else:
            model = WeightEstimator()
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def evaluate_dataset(self, data_loader):
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: DataLoader for evaluation
            
        Returns:
            dict: Evaluation results
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_weights = []
        all_weight_targets = []
        all_confidences = []
        all_class_predictions = []
        all_class_targets = []
        
        with torch.no_grad():
            for batch in data_loader:
                # Move data to device
                images = batch['image'].to(self.device)
                weights = batch['weight'].to(self.device)
                class_labels = batch['class_label'].to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Collect predictions
                weight_preds = predictions['weight'].cpu().numpy()
                weight_targets = weights.cpu().numpy()
                confidence_preds = predictions['confidence'].cpu().numpy()
                class_preds = predictions['object_type'].argmax(dim=1).cpu().numpy()
                class_targets = class_labels.cpu().numpy()
                
                all_weights.extend(weight_preds)
                all_weight_targets.extend(weight_targets)
                all_confidences.extend(confidence_preds)
                all_class_predictions.extend(class_preds)
                all_class_targets.extend(class_targets)
                
                # Collect segregation decisions
                for i in range(len(weight_preds)):
                    segregation = self.segregation_logic.decide_collection_method(
                        weight_preds[i], confidence_preds[i]
                    )
                    
                    all_predictions.append({
                        'weight_pred': weight_preds[i],
                        'weight_true': weight_targets[i],
                        'confidence': confidence_preds[i],
                        'class_pred': class_preds[i],
                        'class_true': class_targets[i],
                        'segregation_method': segregation['method'],
                        'segregation_reasoning': segregation['reasoning']
                    })
        
        return self._compute_metrics(all_predictions, all_weights, all_weight_targets, 
                                   all_confidences, all_class_predictions, all_class_targets)
    
    def _compute_metrics(self, predictions, weight_preds, weight_targets, 
                        confidences, class_preds, class_targets):
        """Compute comprehensive evaluation metrics."""
        
        # Weight estimation metrics
        weight_mae = mean_absolute_error(weight_targets, weight_preds)
        weight_rmse = np.sqrt(mean_squared_error(weight_targets, weight_preds))
        weight_r2 = r2_score(weight_targets, weight_preds)
        
        # Percentage errors
        weight_mape = np.mean(np.abs((np.array(weight_targets) - np.array(weight_preds)) / np.array(weight_targets))) * 100
        
        # Classification metrics
        class_accuracy = np.mean(np.array(class_preds) == np.array(class_targets))
        class_report = classification_report(class_targets, class_preds, 
                                           target_names=self.class_names, output_dict=True)
        
        # Segregation accuracy
        correct_segregations = 0
        total_segregations = 0
        
        for pred in predictions:
            weight_pred = pred['weight_pred']
            weight_true = pred['weight_true']
            
            # Determine correct segregation method
            correct_method = 'tray' if weight_true <= self.config['robot']['tray_threshold'] else 'robotic_arm'
            predicted_method = pred['segregation_method']
            
            if correct_method == predicted_method:
                correct_segregations += 1
            total_segregations += 1
        
        segregation_accuracy = correct_segregations / total_segregations if total_segregations > 0 else 0
        
        # Confidence analysis
        avg_confidence = np.mean(confidences)
        confidence_std = np.std(confidences)
        
        # Performance by weight range
        weight_ranges = {
            'light (0-200g)': (0, 200),
            'medium (200-500g)': (200, 500),
            'heavy (500g+)': (500, float('inf'))
        }
        
        range_metrics = {}
        for range_name, (min_weight, max_weight) in weight_ranges.items():
            mask = (np.array(weight_targets) >= min_weight) & (np.array(weight_targets) < max_weight)
            if np.sum(mask) > 0:
                range_mae = mean_absolute_error(np.array(weight_targets)[mask], np.array(weight_preds)[mask])
                range_accuracy = np.mean(np.array(class_preds)[mask] == np.array(class_targets)[mask])
                range_metrics[range_name] = {
                    'mae': range_mae,
                    'accuracy': range_accuracy,
                    'count': np.sum(mask)
                }
        
        return {
            'weight_metrics': {
                'mae': weight_mae,
                'rmse': weight_rmse,
                'r2': weight_r2,
                'mape': weight_mape
            },
            'classification_metrics': {
                'accuracy': class_accuracy,
                'report': class_report
            },
            'segregation_metrics': {
                'accuracy': segregation_accuracy,
                'correct': correct_segregations,
                'total': total_segregations
            },
            'confidence_metrics': {
                'mean': avg_confidence,
                'std': confidence_std
            },
            'range_metrics': range_metrics,
            'predictions': predictions
        }
    
    def generate_evaluation_report(self, results, save_path=None):
        """Generate comprehensive evaluation report."""
        
        report = []
        report.append("BEACH CLEANING ROBOT - WEIGHT ESTIMATION EVALUATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Weight estimation performance
        report.append("WEIGHT ESTIMATION PERFORMANCE")
        report.append("-" * 30)
        weight_metrics = results['weight_metrics']
        report.append(f"Mean Absolute Error: {weight_metrics['mae']:.2f} grams")
        report.append(f"Root Mean Square Error: {weight_metrics['rmse']:.2f} grams")
        report.append(f"R² Score: {weight_metrics['r2']:.4f}")
        report.append(f"Mean Absolute Percentage Error: {weight_metrics['mape']:.2f}%")
        report.append("")
        
        # Classification performance
        report.append("CLASSIFICATION PERFORMANCE")
        report.append("-" * 30)
        class_metrics = results['classification_metrics']
        report.append(f"Overall Accuracy: {class_metrics['accuracy']:.4f}")
        report.append("")
        
        # Per-class performance
        report.append("Per-Class Performance:")
        class_report = class_metrics['report']
        for class_name in self.class_names:
            if class_name in class_report:
                precision = class_report[class_name]['precision']
                recall = class_report[class_name]['recall']
                f1 = class_report[class_name]['f1-score']
                support = class_report[class_name]['support']
                report.append(f"  {class_name:10s}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}, Support={support}")
        report.append("")
        
        # Segregation performance
        report.append("SEGREGATION PERFORMANCE")
        report.append("-" * 30)
        seg_metrics = results['segregation_metrics']
        report.append(f"Segregation Accuracy: {seg_metrics['accuracy']:.4f}")
        report.append(f"Correct Decisions: {seg_metrics['correct']}/{seg_metrics['total']}")
        report.append("")
        
        # Confidence analysis
        report.append("CONFIDENCE ANALYSIS")
        report.append("-" * 30)
        conf_metrics = results['confidence_metrics']
        report.append(f"Average Confidence: {conf_metrics['mean']:.3f}")
        report.append(f"Confidence Std Dev: {conf_metrics['std']:.3f}")
        report.append("")
        
        # Performance by weight range
        report.append("PERFORMANCE BY WEIGHT RANGE")
        report.append("-" * 30)
        for range_name, metrics in results['range_metrics'].items():
            report.append(f"{range_name}:")
            report.append(f"  MAE: {metrics['mae']:.2f} grams")
            report.append(f"  Classification Accuracy: {metrics['accuracy']:.3f}")
            report.append(f"  Sample Count: {metrics['count']}")
        report.append("")
        
        # Model performance assessment
        report.append("MODEL PERFORMANCE ASSESSMENT")
        report.append("-" * 30)
        
        # Check against targets
        targets = self.config['targets']
        weight_mae = results['weight_metrics']['mae']
        weight_rmse = results['weight_metrics']['rmse']
        class_accuracy = results['classification_metrics']['accuracy']
        seg_accuracy = results['segregation_metrics']['accuracy']
        
        report.append("Target Performance vs Achieved:")
        report.append(f"  Weight MAE: Target={targets['weight_mae']}g, Achieved={weight_mae:.2f}g {'✓' if weight_mae <= targets['weight_mae'] else '✗'}")
        report.append(f"  Weight RMSE: Target={targets['weight_rmse']}g, Achieved={weight_rmse:.2f}g {'✓' if weight_rmse <= targets['weight_rmse'] else '✗'}")
        report.append(f"  Classification Accuracy: Target={targets['classification_accuracy']:.2f}, Achieved={class_accuracy:.3f} {'✓' if class_accuracy >= targets['classification_accuracy'] else '✗'}")
        report.append(f"  Segregation Accuracy: Target={targets['segregation_accuracy']:.2f}, Achieved={seg_accuracy:.3f} {'✓' if seg_accuracy >= targets['segregation_accuracy'] else '✗'}")
        
        # Overall assessment
        targets_met = sum([
            weight_mae <= targets['weight_mae'],
            weight_rmse <= targets['weight_rmse'],
            class_accuracy >= targets['classification_accuracy'],
            seg_accuracy >= targets['segregation_accuracy']
        ])
        
        report.append("")
        report.append(f"Overall Assessment: {targets_met}/4 targets met")
        
        if targets_met == 4:
            report.append("✓ MODEL READY FOR DEPLOYMENT")
        elif targets_met >= 3:
            report.append("⚠ MODEL NEEDS MINOR IMPROVEMENTS")
        else:
            report.append("✗ MODEL NEEDS SIGNIFICANT IMPROVEMENTS")
        
        # Save report
        if save_path:
            with open(save_path, 'w') as f:
                f.write('\n'.join(report))
            print(f"Evaluation report saved to: {save_path}")
        
        # Print report
        print('\n'.join(report))
        
        return report
    
    def create_evaluation_plots(self, results, save_dir=None):
        """Create comprehensive evaluation plots."""
        
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Weight prediction vs actual scatter plot
        predictions = results['predictions']
        weight_preds = [p['weight_pred'] for p in predictions]
        weight_targets = [p['weight_true'] for p in predictions]
        
        plt.figure(figsize=(10, 8))
        plt.scatter(weight_targets, weight_preds, alpha=0.6)
        plt.plot([0, max(weight_targets)], [0, max(weight_targets)], 'r--', label='Perfect Prediction')
        plt.xlabel('Actual Weight (grams)')
        plt.ylabel('Predicted Weight (grams)')
        plt.title('Weight Prediction vs Actual')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(save_dir / 'weight_prediction_scatter.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Error distribution
        errors = np.array(weight_preds) - np.array(weight_targets)
        
        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Prediction Error (grams)')
        plt.ylabel('Frequency')
        plt.title('Weight Prediction Error Distribution')
        plt.axvline(0, color='red', linestyle='--', label='Zero Error')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(save_dir / 'error_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Confusion matrix
        class_preds = [p['class_pred'] for p in predictions]
        class_targets = [p['class_true'] for p in predictions]
        
        cm = confusion_matrix(class_targets, class_preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Classification Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_dir:
            plt.savefig(save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Performance by weight range
        range_metrics = results['range_metrics']
        ranges = list(range_metrics.keys())
        maes = [range_metrics[r]['mae'] for r in ranges]
        accuracies = [range_metrics[r]['accuracy'] for r in ranges]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        ax1.bar(ranges, maes, color='skyblue', alpha=0.7)
        ax1.set_title('MAE by Weight Range')
        ax1.set_ylabel('MAE (grams)')
        ax1.tick_params(axis='x', rotation=45)
        
        ax2.bar(ranges, accuracies, color='lightgreen', alpha=0.7)
        ax2.set_title('Classification Accuracy by Weight Range')
        ax2.set_ylabel('Accuracy')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(save_dir / 'performance_by_range.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Evaluate weight estimation model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--config_path', type=str, default='configs/weight_estimation.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to evaluation dataset')
    parser.add_argument('--save_dir', type=str, default='results/evaluation',
                       help='Directory to save evaluation results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # Create evaluator
    print("Loading model and setting up evaluator...")
    evaluator = WeightEstimationEvaluator(
        model_path=args.model_path,
        config_path=args.config_path,
        device=args.device
    )
    
    # Create evaluation dataset
    print("Creating evaluation dataset...")
    eval_dataset = GarbageClassificationDataset(
        data_dir=args.data_dir,
        split='val',
        target_size=(224, 224)
    )
    eval_dataset = WeightEstimationDataset(eval_dataset)
    
    from torch.utils.data import DataLoader
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
    
    # Run evaluation
    print("Running evaluation...")
    results = evaluator.evaluate_dataset(eval_loader)
    
    # Generate report
    print("Generating evaluation report...")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = save_dir / 'evaluation_report.txt'
    evaluator.generate_evaluation_report(results, save_path=str(report_path))
    
    # Create plots
    print("Creating evaluation plots...")
    evaluator.create_evaluation_plots(results, save_dir=str(save_dir))
    
    print(f"Evaluation complete! Results saved to: {save_dir}")

if __name__ == '__main__':
    main() 