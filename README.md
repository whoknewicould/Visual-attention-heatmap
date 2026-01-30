# Visual Attention Heatmap

A CPU-friendly system to highlight regions of interest in images and videos using pretrained deep learning models (ResNet50 and Vision Transformer).

## Features
- **Explainable AI**: Visualize what the model is "looking at" using Grad-CAM (CNN) and Attention Rollout (ViT).
- **Modular Design**: Easy to extend with new models or CAM methods.
- **Cross-Format Support**: Works with images, video files, and real-time webcam streams.
- **Docker Support**: Containerized environment for easy deployment.

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd Visual-attention-heatmap
   ```

2. **Set up virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## Usage

### Image Inference
```bash
python inference.py --input path/to/image.jpg --model resnet50 --output output.jpg
```

### Video Inference
```bash
python inference.py --input path/to/video.mp4 --model vit_b_16 --output output.mp4
```

### Webcam Demo
```bash
python webcam_demo.py --model resnet50 --opacity 0.6
```

## How it Works

### Grad-CAM (for CNNs)
Grad-CAM uses the gradients of the target class flowing into the final convolutional layer to produce a localization map. This highlights the regions that had the most influence on the model's prediction.

### Attention Rollout (for ViTs)
Attention Rollout aggregates attention maps across all Transformer layers to show how information from input patches flows to the final representation.

## Docker

Build and run using Docker:
```bash
docker build -t visual-heatmap .
docker run --rm -v $(pwd):/app visual-heatmap --input /app/sample.jpg --output /app/output.jpg
```

## Structure
- `models/`: Model loading utilities.
- `cam/`: Implementation of Grad-CAM and Attention Rollout.
- `utils/`: Image preprocessing and visualization helpers.
- `inference.py`: CLI for images and videos.
- `webcam_demo.py`: Real-time webcam demo.