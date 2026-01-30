import cv2
import torch
import argparse
from models.loader import get_model
from cam.grad_cam import GradCAM
from cam.attention_rollout import AttentionRollout
from utils.image_processing import preprocess_image, show_heatmap_on_image, get_target_layer

def main():
    parser = argparse.ArgumentParser(description="Visual Attention Heatmap Webcam Demo")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "vit_b_16"])
    parser.add_argument("--opacity", type=float, default=0.5, help="Heatmap opacity")
    args = parser.parse_args()

    # Load model
    print(f"Loading {args.model}...")
    model = get_model(args.model)
    
    # Initialize implementation
    if args.model == "resnet50":
        target_layer = get_target_layer(model, args.model)
        cam_method = GradCAM(model, target_layer)
    else:  # vit_b_16
        cam_method = AttentionRollout(model)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam demo. Press 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame
        input_tensor = preprocess_image(frame)
        mask = cam_method.generate_heatmap(input_tensor)
        result = show_heatmap_on_image(frame, mask, opacity=args.opacity)

        # Show result
        cv2.imshow("Visual Attention Heatmap", result)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
