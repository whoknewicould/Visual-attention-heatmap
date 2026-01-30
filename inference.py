import cv2
import torch
import argparse
import os
from models.loader import get_model
from cam.grad_cam import GradCAM
from cam.attention_rollout import AttentionRollout
from utils.image_processing import preprocess_image, show_heatmap_on_image, get_target_layer

def process_image(image_path, model, cam_method, output_path, opacity=0.5):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    input_tensor = preprocess_image(img)
    mask = cam_method.generate_heatmap(input_tensor)
    
    result = show_heatmap_on_image(img, mask, opacity=opacity)
    cv2.imwrite(output_path, result)
    print(f"Saved heatmap to {output_path}")

def process_video(video_path, model, cam_method, output_path, opacity=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Processing video... Press 'q' to stop early (if viewing).")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        input_tensor = preprocess_image(frame)
        mask = cam_method.generate_heatmap(input_tensor)
        result = show_heatmap_on_image(frame, mask, opacity=opacity)
        
        out.write(result)
        
    cap.release()
    out.release()
    print(f"Saved processed video to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Visual Attention Heatmap Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or video")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "vit_b_16"])
    parser.add_argument("--output", type=str, default="output.jpg", help="Path to save output")
    parser.add_argument("--opacity", type=float, default=0.5, help="Heatmap opacity")
    args = parser.parse_args()

    # Load model
    model = get_model(args.model)
    
    # Initialize implementation
    if args.model == "resnet50":
        target_layer = get_target_layer(model, args.model)
        cam_method = GradCAM(model, target_layer)
    else:  # vit_b_16
        cam_method = AttentionRollout(model)

    # Check input type
    ext = os.path.splitext(args.input)[1].lower()
    if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        process_image(args.input, model, cam_method, args.output, args.opacity)
    elif ext in [".mp4", ".avi", ".mov"]:
        process_image_path = args.output if args.output.endswith(".mp4") else "output.mp4"
        process_video(args.input, model, cam_method, process_image_path, args.opacity)
    else:
        print(f"Unsupported file format: {ext}")

if __name__ == "__main__":
    main()
