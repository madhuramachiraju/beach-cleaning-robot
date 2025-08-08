import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle

def visualize_prediction(prediction, figsize=(12, 8)):
    """
    Visualize weight estimation prediction results.
    
    Args:
        prediction: Prediction result dictionary
        figsize: Figure size for matplotlib
        
    Returns:
        numpy.ndarray: Visualization image
    """
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Original image
    if 'original_image' in prediction:
        original_image = prediction['original_image']
        ax1.imshow(original_image)
        ax1.set_title('Input Image', fontsize=14, fontweight='bold')
        ax1.axis('off')
    
    # Results visualization
    ax2.axis('off')
    
    # Create text box with results
    weight = prediction['weight']
    confidence = prediction['confidence']
    object_type = prediction['object_type']
    segregation = prediction['segregation']
    
    # Color coding based on collection method
    if segregation['method'] == 'tray':
        bg_color = '#90EE90'  # Light green for tray
        method_color = '#228B22'  # Forest green
    else:
        bg_color = '#FFB6C1'  # Light red for robotic arm
        method_color = '#DC143C'  # Crimson
    
    # Create text box
    text_box = Rectangle((0.1, 0.1), 0.8, 0.8, 
                        facecolor=bg_color, alpha=0.8, 
                        edgecolor='black', linewidth=2)
    ax2.add_patch(text_box)
    
    # Add text
    y_pos = 0.85
    line_height = 0.12
    
    ax2.text(0.5, y_pos, 'WEIGHT ESTIMATION RESULTS', 
             ha='center', va='center', fontsize=16, fontweight='bold')
    
    y_pos -= line_height
    ax2.text(0.5, y_pos, f'Weight: {weight:.1f} grams', 
             ha='center', va='center', fontsize=14)
    
    y_pos -= line_height
    ax2.text(0.5, y_pos, f'Confidence: {confidence:.3f}', 
             ha='center', va='center', fontsize=14)
    
    y_pos -= line_height
    ax2.text(0.5, y_pos, f'Object Type: {object_type.title()}', 
             ha='center', va='center', fontsize=14)
    
    y_pos -= line_height
    ax2.text(0.5, y_pos, f'Collection: {segregation["method"].replace("_", " ").title()}', 
             ha='center', va='center', fontsize=14, color=method_color, fontweight='bold')
    
    y_pos -= line_height * 1.5
    ax2.text(0.5, y_pos, segregation['reasoning'], 
             ha='center', va='center', fontsize=12, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    # Convert matplotlib figure to numpy array
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    # Convert RGB to BGR for OpenCV
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    plt.close(fig)
    return img_array

def create_weight_distribution_plot(predictions, save_path=None):
    """
    Create a plot showing weight distribution by object type.
    
    Args:
        predictions: List of prediction dictionaries
        save_path: Path to save the plot
    """
    # Extract data
    weights = [p['weight'] for p in predictions]
    object_types = [p['object_type'] for p in predictions]
    collection_methods = [p['segregation']['method'] for p in predictions]
    
    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Weight distribution by object type
    unique_types = list(set(object_types))
    type_weights = {obj_type: [w for w, t in zip(weights, object_types) if t == obj_type] 
                   for obj_type in unique_types}
    
    ax1.boxplot([type_weights[t] for t in unique_types], labels=unique_types)
    ax1.set_title('Weight Distribution by Object Type', fontweight='bold')
    ax1.set_ylabel('Weight (grams)')
    ax1.tick_params(axis='x', rotation=45)
    
    # Weight histogram
    ax2.hist(weights, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_title('Overall Weight Distribution', fontweight='bold')
    ax2.set_xlabel('Weight (grams)')
    ax2.set_ylabel('Frequency')
    
    # Collection method distribution
    method_counts = {}
    for method in collection_methods:
        method_counts[method] = method_counts.get(method, 0) + 1
    
    methods = list(method_counts.keys())
    counts = list(method_counts.values())
    colors = ['#90EE90' if m == 'tray' else '#FFB6C1' for m in methods]
    
    ax3.bar(methods, counts, color=colors, alpha=0.8)
    ax3.set_title('Collection Method Distribution', fontweight='bold')
    ax3.set_ylabel('Count')
    
    # Confidence vs Weight scatter plot
    confidences = [p['confidence'] for p in predictions]
    colors_scatter = ['green' if m == 'tray' else 'red' for m in collection_methods]
    
    ax4.scatter(weights, confidences, c=colors_scatter, alpha=0.6)
    ax4.set_title('Confidence vs Weight', fontweight='bold')
    ax4.set_xlabel('Weight (grams)')
    ax4.set_ylabel('Confidence')
    ax4.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, label='Confidence Threshold')
    ax4.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def create_robot_decision_flowchart():
    """
    Create a flowchart showing the robot's decision-making process.
    
    Returns:
        numpy.ndarray: Flowchart image
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.axis('off')
    
    # Define positions for flowchart elements
    positions = {
        'start': (0.5, 0.9),
        'image_input': (0.5, 0.8),
        'weight_estimation': (0.5, 0.7),
        'confidence_check': (0.5, 0.6),
        'weight_threshold': (0.5, 0.5),
        'tray': (0.3, 0.4),
        'robotic_arm': (0.7, 0.4),
        'skip': (0.5, 0.3)
    }
    
    # Draw flowchart elements
    for name, pos in positions.items():
        if name in ['start', 'image_input', 'weight_estimation']:
            # Rectangle for processes
            rect = Rectangle((pos[0]-0.08, pos[1]-0.03), 0.16, 0.06, 
                           facecolor='lightblue', edgecolor='black', linewidth=2)
            ax.add_patch(rect)
        elif name == 'confidence_check':
            # Diamond for decision
            diamond = plt.Polygon([[pos[0], pos[1]+0.03], [pos[0]-0.08, pos[1]], 
                                  [pos[0], pos[1]-0.03], [pos[0]+0.08, pos[1]]], 
                                 facecolor='lightyellow', edgecolor='black', linewidth=2)
            ax.add_patch(diamond)
        elif name == 'weight_threshold':
            # Diamond for decision
            diamond = plt.Polygon([[pos[0], pos[1]+0.03], [pos[0]-0.08, pos[1]], 
                                  [pos[0], pos[1]-0.03], [pos[0]+0.08, pos[1]]], 
                                 facecolor='lightyellow', edgecolor='black', linewidth=2)
            ax.add_patch(diamond)
        else:
            # Rectangle for actions
            rect = Rectangle((pos[0]-0.08, pos[1]-0.03), 0.16, 0.06, 
                           facecolor='lightgreen' if name == 'tray' else 'lightcoral', 
                           edgecolor='black', linewidth=2)
            ax.add_patch(rect)
    
    # Add text labels
    labels = {
        'start': 'Start',
        'image_input': 'Image Input',
        'weight_estimation': 'Weight Estimation',
        'confidence_check': 'Confidence ≥ 0.7?',
        'weight_threshold': 'Weight ≤ 500g?',
        'tray': 'Use Tray',
        'robotic_arm': 'Use Robotic Arm',
        'skip': 'Skip Object'
    }
    
    for name, pos in positions.items():
        ax.text(pos[0], pos[1], labels[name], ha='center', va='center', 
               fontweight='bold', fontsize=10)
    
    # Draw arrows
    arrows = [
        ('start', 'image_input'),
        ('image_input', 'weight_estimation'),
        ('weight_estimation', 'confidence_check'),
        ('confidence_check', 'weight_threshold'),
        ('weight_threshold', 'tray'),
        ('weight_threshold', 'robotic_arm'),
        ('confidence_check', 'skip')
    ]
    
    for start, end in arrows:
        start_pos = positions[start]
        end_pos = positions[end]
        
        if start == 'confidence_check' and end == 'weight_threshold':
            # Yes arrow
            ax.annotate('Yes', xy=end_pos, xytext=start_pos,
                       arrowprops=dict(arrowstyle='->', color='green', lw=2),
                       ha='center', va='center', fontweight='bold')
        elif start == 'confidence_check' and end == 'skip':
            # No arrow
            ax.annotate('No', xy=end_pos, xytext=(start_pos[0]-0.1, start_pos[1]),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       ha='center', va='center', fontweight='bold')
        elif start == 'weight_threshold' and end == 'tray':
            # Yes arrow
            ax.annotate('Yes', xy=end_pos, xytext=start_pos,
                       arrowprops=dict(arrowstyle='->', color='green', lw=2),
                       ha='center', va='center', fontweight='bold')
        elif start == 'weight_threshold' and end == 'robotic_arm':
            # No arrow
            ax.annotate('No', xy=end_pos, xytext=(start_pos[0]+0.1, start_pos[1]),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       ha='center', va='center', fontweight='bold')
        else:
            # Regular arrow
            ax.annotate('', xy=end_pos, xytext=start_pos,
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('Robot Decision Flowchart', fontsize=16, fontweight='bold', pad=20)
    
    # Convert to numpy array
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    plt.close(fig)
    return img_array

def plot_training_history(history, save_path=None):
    """
    Plot training history metrics.
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plots
    ax1.plot(history['train_loss'], label='Train Loss', color='blue')
    ax1.plot(history['val_loss'], label='Validation Loss', color='red')
    ax1.set_title('Total Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Weight estimation metrics
    ax2.plot(history['val_weight_mae'], label='Weight MAE', color='green')
    ax2.plot(history['val_weight_rmse'], label='Weight RMSE', color='orange')
    ax2.set_title('Weight Estimation Metrics')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Error (grams)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Classification accuracy
    ax3.plot(history['val_class_accuracy'], label='Classification Accuracy', color='purple')
    ax3.set_title('Classification Accuracy')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Learning rate
    if 'learning_rate' in history:
        ax4.plot(history['learning_rate'], label='Learning Rate', color='brown')
        ax4.set_title('Learning Rate Schedule')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show() 