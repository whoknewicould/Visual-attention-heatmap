import cv2
import numpy as np
import torch
from torchvision import transforms

def preprocess_image(image, size=(224, 224)):
    """
    Preprocess image for PyTorch models.
    """
    # RGB Conversion (OpenCV uses BGR)
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Transformation pipeline
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    input_tensor = transform(rgb_img).unsqueeze(0)
    return input_tensor

def show_heatmap_on_image(img, mask, opacity=0.5):
    """
    Overlays a heatmap mask onto an image.
    """
    # Resize mask to image size
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
    
    # Convert mask to heatmap (JET colormap)
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    
    # Blend with original image
    result = cv2.addWeighted(img, 1 - opacity, heatmap, opacity, 0)
    return result

def get_target_layer(model, model_name="resnet50"):
    """
    Helper to get the target layer for Grad-CAM.
    For ResNet, it's usually the last conv layer (layer4).
    """
    if model_name == "resnet50":
        return model.layer4[-1]
    # Add more models as needed
    return None
