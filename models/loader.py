import torch
import torchvision.models as models

def get_model(model_name="resnet50"):
    """
    Loads a pretrained model.
    Supported: 'resnet50' (default), 'vit_b_16'
    """
    if model_name == "resnet50":
        # Load ResNet50 with pretrained weights
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif model_name == "vit_b_16":
        # Load ViT-B/16 with pretrained weights
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # Set to evaluation mode
    model.eval()
    return model

if __name__ == "__main__":
    # Quick test
    m = get_model("resnet50")
    print("ResNet50 loaded successfully.")
