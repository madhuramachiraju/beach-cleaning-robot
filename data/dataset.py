import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

class GarbageClassificationDataset(Dataset):
    """
    Dataset for garbage classification with weight estimation.
    Combines multiple datasets for comprehensive training.
    """
    
    def __init__(self, data_dir, split='train', transform=None, target_size=(224, 224)):
        self.data_dir = data_dir
        self.split = split
        self.target_size = target_size
        
        # Default transforms
        if transform is None:
            if split == 'train':
                self.transform = A.Compose([
                    A.Resize(target_size[0], target_size[1]),
                    A.HorizontalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(p=0.3),
                    A.HueSaturationValue(p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
            else:
                self.transform = A.Compose([
                    A.Resize(target_size[0], target_size[1]),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
        else:
            self.transform = transform
            
        # Class mapping for garbage types
        self.class_mapping = {
            'cardboard': 0,
            'glass': 1,
            'metal': 2,
            'paper': 3,
            'plastic': 4,
            'trash': 5
        }
        
        # Weight ranges for different materials (in grams)
        self.weight_ranges = {
            'cardboard': (50, 200),
            'glass': (100, 500),
            'metal': (200, 1000),
            'paper': (10, 100),
            'plastic': (20, 300),
            'trash': (100, 800)
        }
        
        self.data = self._load_data()
        
    def _load_data(self):
        """Load dataset information."""
        data = []
        
        # Load from different dataset formats
        if os.path.exists(os.path.join(self.data_dir, 'train.csv')):
            # Kaggle format
            df = pd.read_csv(os.path.join(self.data_dir, f'{self.split}.csv'))
            for _, row in df.iterrows():
                img_path = os.path.join(self.data_dir, row['filename'])
                if os.path.exists(img_path):
                    data.append({
                        'image_path': img_path,
                        'class': row['class'],
                        'weight': self._estimate_weight(row['class'])
                    })
        else:
            # Directory-based format
            for class_name in self.class_mapping.keys():
                class_dir = os.path.join(self.data_dir, class_name)
                if os.path.exists(class_dir):
                    for img_name in os.listdir(class_dir):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                            img_path = os.path.join(class_dir, img_name)
                            data.append({
                                'image_path': img_path,
                                'class': class_name,
                                'weight': self._estimate_weight(class_name)
                            })
        
        return data
    
    def _estimate_weight(self, class_name):
        """Estimate weight based on material type and size."""
        min_weight, max_weight = self.weight_ranges[class_name]
        # Add some randomness to make training more robust
        return np.random.uniform(min_weight, max_weight)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image = cv2.imread(item['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Prepare labels
        class_idx = self.class_mapping[item['class']]
        weight = torch.tensor(item['weight'], dtype=torch.float32)
        
        return {
            'image': image,
            'class_label': torch.tensor(class_idx, dtype=torch.long),
            'weight': weight,
            'class_name': item['class']
        }

class WeightEstimationDataset(Dataset):
    """
    Specialized dataset for weight estimation with synthetic weight data.
    """
    
    def __init__(self, base_dataset, weight_noise=0.2):
        self.base_dataset = base_dataset
        self.weight_noise = weight_noise
        
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        
        # Add noise to weight for robustness
        noisy_weight = item['weight'] * (1 + np.random.normal(0, self.weight_noise))
        noisy_weight = max(0, noisy_weight)  # Ensure non-negative
        
        return {
            'image': item['image'],
            'weight': torch.tensor(noisy_weight, dtype=torch.float32),
            'class_label': item['class_label'],
            'class_name': item['class_name']
        }

def create_data_loaders(config):
    """
    Create data loaders for training and validation.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        train_loader, val_loader
    """
    # Create datasets
    train_dataset = GarbageClassificationDataset(
        data_dir=config['data_dir'],
        split='train',
        target_size=config['image_size']
    )
    
    val_dataset = GarbageClassificationDataset(
        data_dir=config['data_dir'],
        split='val',
        target_size=config['image_size']
    )
    
    # Wrap with weight estimation dataset
    train_dataset = WeightEstimationDataset(train_dataset)
    val_dataset = WeightEstimationDataset(val_dataset)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    return train_loader, val_loader

class SyntheticWeightDataset(Dataset):
    """
    Dataset with synthetic weight data for objects without weight information.
    """
    
    def __init__(self, base_dataset, weight_model='size_based'):
        self.base_dataset = base_dataset
        self.weight_model = weight_model
        
    def _estimate_weight_from_size(self, image):
        """Estimate weight based on image size and content."""
        # Simple heuristic: larger objects tend to be heavier
        height, width = image.shape[:2]
        area = height * width
        
        # Base weight estimation (grams)
        base_weight = area * 0.01  # Rough estimation
        
        # Add material-specific adjustments
        return base_weight
    
    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        
        if self.weight_model == 'size_based':
            # Convert tensor back to numpy for size calculation
            if isinstance(item['image'], torch.Tensor):
                img_np = item['image'].permute(1, 2, 0).numpy()
            else:
                img_np = item['image']
            
            estimated_weight = self._estimate_weight_from_size(img_np)
            item['weight'] = torch.tensor(estimated_weight, dtype=torch.float32)
        
        return item
    
    def __len__(self):
        return len(self.base_dataset) 