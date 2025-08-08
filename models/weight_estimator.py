import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math

class WeightEstimator(nn.Module):
    """
    CNN-based weight estimation model for beach waste objects.
    Uses ResNet backbone with custom regression head for weight prediction.
    """
    
    def __init__(self, backbone='resnet50', num_classes=6, dropout=0.3):
        super(WeightEstimator, self).__init__()
        
        # Load pre-trained backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=True)
            feature_dim = 2048
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(pretrained=True)
            feature_dim = 512
        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=True)
            feature_dim = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Custom regression head for weight estimation
        self.regression_head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),  # Weight prediction (grams)
            nn.Softplus()  # Ensure positive weights
        )
        
        # Classification head for object type
        self.classification_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # Confidence estimation head
        self.confidence_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        
        # Weight estimation
        weight = self.regression_head(features)
        
        # Object classification
        object_type = self.classification_head(features)
        
        # Confidence score
        confidence = self.confidence_head(features)
        
        return {
            'weight': weight.squeeze(),
            'object_type': object_type,
            'confidence': confidence.squeeze()
        }

class SegregationLogic:
    """
    Logic for deciding between tray and robotic arm based on weight estimation.
    """
    
    def __init__(self, tray_threshold=500):  # 500 grams threshold
        self.tray_threshold = tray_threshold
        
    def decide_collection_method(self, weight_estimate, confidence):
        """
        Decide whether to use tray or robotic arm based on weight.
        
        Args:
            weight_estimate: Estimated weight in grams
            confidence: Confidence score (0-1)
            
        Returns:
            dict: Collection method and reasoning
        """
        # Adjust threshold based on confidence
        adjusted_threshold = self.tray_threshold * (1 + (1 - confidence) * 0.3)
        
        if weight_estimate <= adjusted_threshold:
            method = 'tray'
            reasoning = f"Light object ({weight_estimate:.1f}g) - use tray"
        else:
            method = 'robotic_arm'
            reasoning = f"Heavy object ({weight_estimate:.1f}g) - use robotic arm"
            
        return {
            'method': method,
            'weight_estimate': weight_estimate,
            'confidence': confidence,
            'reasoning': reasoning
        }

class WeightEstimatorEnsemble(nn.Module):
    """
    Ensemble model combining multiple weight estimation approaches.
    """
    
    def __init__(self, models_list):
        super(WeightEstimatorEnsemble, self).__init__()
        self.models = nn.ModuleList(models_list)
        
    def forward(self, x):
        weights = []
        confidences = []
        object_types = []
        
        for model in self.models:
            output = model(x)
            weights.append(output['weight'])
            confidences.append(output['confidence'])
            object_types.append(output['object_type'])
        
        # Average predictions
        avg_weight = torch.stack(weights).mean(dim=0)
        avg_confidence = torch.stack(confidences).mean(dim=0)
        avg_object_type = torch.stack(object_types).mean(dim=0)
        
        return {
            'weight': avg_weight,
            'object_type': avg_object_type,
            'confidence': avg_confidence
        }

def create_model(config):
    """
    Factory function to create weight estimation model.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        WeightEstimator model
    """
    model = WeightEstimator(
        backbone=config.get('backbone', 'resnet50'),
        num_classes=config.get('num_classes', 6),
        dropout=config.get('dropout', 0.3)
    )
    
    return model 