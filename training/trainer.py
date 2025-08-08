import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import time
from tqdm import tqdm
import wandb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class WeightEstimationLoss(nn.Module):
    """
    Custom loss function for weight estimation combining regression and classification losses.
    """
    
    def __init__(self, weight_regression_weight=1.0, classification_weight=0.3, confidence_weight=0.1):
        super(WeightEstimationLoss, self).__init__()
        self.weight_regression_weight = weight_regression_weight
        self.classification_weight = classification_weight
        self.confidence_weight = confidence_weight
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCELoss()
        
    def forward(self, predictions, targets):
        """
        Compute combined loss for weight estimation.
        
        Args:
            predictions: Model output dictionary
            targets: Ground truth dictionary
            
        Returns:
            total_loss, loss_dict
        """
        # Weight regression loss
        weight_loss = self.mse_loss(predictions['weight'], targets['weight'])
        
        # Classification loss
        classification_loss = self.ce_loss(predictions['object_type'], targets['class_label'])
        
        # Confidence loss (encourage high confidence for correct predictions)
        confidence_target = torch.ones_like(predictions['confidence'])
        confidence_loss = self.bce_loss(predictions['confidence'], confidence_target)
        
        # Combined loss
        total_loss = (self.weight_regression_weight * weight_loss + 
                     self.classification_weight * classification_loss +
                     self.confidence_weight * confidence_loss)
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'weight_loss': weight_loss.item(),
            'classification_loss': classification_loss.item(),
            'confidence_loss': confidence_loss.item()
        }
        
        return total_loss, loss_dict

class WeightEstimationTrainer:
    """
    Trainer class for weight estimation model.
    """
    
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Setup loss function
        self.criterion = WeightEstimationLoss(
            weight_regression_weight=config.get('weight_regression_weight', 1.0),
            classification_weight=config.get('classification_weight', 0.3),
            confidence_weight=config.get('confidence_weight', 0.1)
        )
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        
        # Setup scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Setup logging
        self.writer = SummaryWriter(log_dir=config.get('log_dir', 'logs'))
        
        # Initialize wandb if configured
        if config.get('use_wandb', False):
            wandb.init(project=config.get('wandb_project', 'beach-cleaning-robot'))
        
        # Training state
        self.best_val_loss = float('inf')
        self.epoch = 0
        
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_weight_loss = 0
        total_classification_loss = 0
        total_confidence_loss = 0
        
        weight_predictions = []
        weight_targets = []
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            images = batch['image'].to(self.device)
            weights = batch['weight'].to(self.device)
            class_labels = batch['class_label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(images)
            
            # Prepare targets
            targets = {
                'weight': weights,
                'class_label': class_labels
            }
            
            # Compute loss
            loss, loss_dict = self.criterion(predictions, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss_dict['total_loss']
            total_weight_loss += loss_dict['weight_loss']
            total_classification_loss += loss_dict['classification_loss']
            total_confidence_loss += loss_dict['confidence_loss']
            
            # Collect predictions for metrics
            weight_predictions.extend(predictions['weight'].detach().cpu().numpy())
            weight_targets.extend(weights.detach().cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{loss_dict['total_loss']:.4f}",
                'Weight Loss': f"{loss_dict['weight_loss']:.4f}"
            })
        
        # Compute epoch metrics
        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        avg_weight_loss = total_weight_loss / num_batches
        avg_classification_loss = total_classification_loss / num_batches
        avg_confidence_loss = total_confidence_loss / num_batches
        
        # Weight estimation metrics
        weight_mae = mean_absolute_error(weight_targets, weight_predictions)
        weight_rmse = np.sqrt(mean_squared_error(weight_targets, weight_predictions))
        weight_r2 = r2_score(weight_targets, weight_predictions)
        
        return {
            'loss': avg_loss,
            'weight_loss': avg_weight_loss,
            'classification_loss': avg_classification_loss,
            'confidence_loss': avg_confidence_loss,
            'weight_mae': weight_mae,
            'weight_rmse': weight_rmse,
            'weight_r2': weight_r2
        }
    
    def validate_epoch(self):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        total_weight_loss = 0
        total_classification_loss = 0
        total_confidence_loss = 0
        
        weight_predictions = []
        weight_targets = []
        class_predictions = []
        class_targets = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                # Move data to device
                images = batch['image'].to(self.device)
                weights = batch['weight'].to(self.device)
                class_labels = batch['class_label'].to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Prepare targets
                targets = {
                    'weight': weights,
                    'class_label': class_labels
                }
                
                # Compute loss
                loss, loss_dict = self.criterion(predictions, targets)
                
                # Update metrics
                total_loss += loss_dict['total_loss']
                total_weight_loss += loss_dict['weight_loss']
                total_classification_loss += loss_dict['classification_loss']
                total_confidence_loss += loss_dict['confidence_loss']
                
                # Collect predictions for metrics
                weight_predictions.extend(predictions['weight'].cpu().numpy())
                weight_targets.extend(weights.cpu().numpy())
                class_predictions.extend(predictions['object_type'].argmax(dim=1).cpu().numpy())
                class_targets.extend(class_labels.cpu().numpy())
        
        # Compute epoch metrics
        num_batches = len(self.val_loader)
        avg_loss = total_loss / num_batches
        avg_weight_loss = total_weight_loss / num_batches
        avg_classification_loss = total_classification_loss / num_batches
        avg_confidence_loss = total_confidence_loss / num_batches
        
        # Weight estimation metrics
        weight_mae = mean_absolute_error(weight_targets, weight_predictions)
        weight_rmse = np.sqrt(mean_squared_error(weight_targets, weight_predictions))
        weight_r2 = r2_score(weight_targets, weight_predictions)
        
        # Classification accuracy
        class_accuracy = np.mean(np.array(class_predictions) == np.array(class_targets))
        
        return {
            'loss': avg_loss,
            'weight_loss': avg_weight_loss,
            'classification_loss': avg_classification_loss,
            'confidence_loss': avg_confidence_loss,
            'weight_mae': weight_mae,
            'weight_rmse': weight_rmse,
            'weight_r2': weight_r2,
            'class_accuracy': class_accuracy
        }
    
    def train(self, num_epochs):
        """Main training loop."""
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step(val_metrics['loss'])
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics)
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint('best_model.pth')
            
            # Save checkpoint periodically
            if (epoch + 1) % self.config.get('save_interval', 10) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
            
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}")
            print(f"Weight MAE: {val_metrics['weight_mae']:.2f}g, RMSE: {val_metrics['weight_rmse']:.2f}g")
            print(f"Classification Accuracy: {val_metrics['class_accuracy']:.4f}")
            print("-" * 50)
    
    def _log_metrics(self, train_metrics, val_metrics):
        """Log metrics to tensorboard and wandb."""
        # Tensorboard logging
        for key, value in train_metrics.items():
            self.writer.add_scalar(f'train/{key}', value, self.epoch)
        
        for key, value in val_metrics.items():
            self.writer.add_scalar(f'val/{key}', value, self.epoch)
        
        # Wandb logging
        if self.config.get('use_wandb', False):
            log_dict = {}
            for key, value in train_metrics.items():
                log_dict[f'train_{key}'] = value
            for key, value in val_metrics.items():
                log_dict[f'val_{key}'] = value
            wandb.log(log_dict, step=self.epoch)
    
    def save_checkpoint(self, filename):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        save_path = os.path.join(self.config.get('save_dir', 'checkpoints'), filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved: {save_path}")
    
    def load_checkpoint(self, filename):
        """Load model checkpoint."""
        checkpoint_path = os.path.join(self.config.get('save_dir', 'checkpoints'), filename)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Checkpoint loaded: {checkpoint_path}")
        return checkpoint 