# inference_example.py — CIFAR-10 Inference with Metrics Logging
#
# Supports image, video, and webcam input.
# Logs: predicted class, confidence, inference time, FPS.
# Optional CSV export for analysis on Jetson.
#
# Usage:
#   python inference_example.py --model cifar_teacher_fp32.pt --input photo.jpg
#   python inference_example.py --model cifar_qat_int8.pt --input video.mp4 --device cpu
#   python inference_example.py --model cifar_student_kd.pt --input 0          # webcam
#   python inference_example.py --model cifar_teacher_fp32.pt --input video.mp4 --output results.csv

import argparse
import csv
import os
import time

import cv2
import numpy as np
import torch
from torchvision import transforms


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Same preprocessing as training — CIFAR-10 models expect 32x32 normalized input
PREPROCESS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}


def load_model(model_path, device):
    """Load a TorchScript model onto the specified device."""
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    model.to(device)
    return model


def preprocess(frame):
    """Convert a BGR (OpenCV) frame to a normalized [1, 3, 32, 32] tensor."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return PREPROCESS(rgb).unsqueeze(0)


def infer(model, tensor, device):
    """
    Run a single forward pass with timing.
    
    Returns:
        class_idx:   int — predicted class index
        confidence:  float — softmax probability of predicted class
        duration_ms: float — inference time in milliseconds (forward pass only)
    """
    tensor = tensor.to(device)

    # CUDA ops are async — sync before timing for accurate measurement
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        output = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    duration_ms = (time.perf_counter() - start) * 1000

    probs = torch.softmax(output, dim=1)
    confidence, predicted = probs.max(dim=1)

    return predicted.item(), confidence.item(), duration_ms


def warmup(model, device, runs=20):
    """
    Warmup the model before benchmarking.
    
    First few inferences are always slow (CUDA kernel compilation,
    memory allocation). Warmup ensures stable timing measurements.
    """
    dummy = torch.randn(1, 3, 32, 32, device=device)
    with torch.no_grad():
        for _ in range(runs):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()


def process_image(model, image_path, device, csv_writer=None):
    """Process a single image and log results."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image: {image_path}")
        return

    h, w = frame.shape[:2]
    tensor = preprocess(frame)
    class_idx, confidence, duration_ms = infer(model, tensor, device)
    class_name = CIFAR10_CLASSES[class_idx]
    fps = 1000.0 / duration_ms if duration_ms > 0 else float("inf")

    print(f"\n{'=' * 55}")
    print(f"  Input:        {image_path} ({w}x{h})")
    print(f"  Prediction:   {class_name}")
    print(f"  Confidence:   {confidence:.4f} ({confidence * 100:.1f}%)")
    print(f"  Inference:    {duration_ms:.2f} ms ({fps:.1f} FPS equivalent)")
    print(f"{'=' * 55}")

    if csv_writer:
        csv_writer.writerow([1, class_name, f"{confidence:.4f}", f"{duration_ms:.2f}", f"{fps:.1f}"])


def process_video(model, video_source, device, csv_writer=None):
    """Process video file or webcam stream frame-by-frame."""
    # Support webcam index (e.g. "0") or file path
    is_webcam = video_source.isdigit()
    cap = cv2.VideoCapture(int(video_source) if is_webcam else video_source)
    source_name = f"Webcam {video_source}" if is_webcam else video_source

    if not cap.isOpened():
        print(f"Error: Could not open video: {video_source}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else "live"
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n{'=' * 70}")
    print(f"  Source:       {source_name} ({width}x{height})")
    print(f"  Frames:       {total_frames}")
    print(f"  Source FPS:   {src_fps:.1f}" if src_fps else "  Source FPS:   N/A")
    print(f"{'=' * 70}")
    print(f"{'Frame':<8} {'Class':<14} {'Confidence':>10} {'Time (ms)':>10} {'FPS':>8}")
    print(f"{'-' * 8} {'-' * 14} {'-' * 10} {'-' * 10} {'-' * 8}")

    frame_count = 0
    total_inference_ms = 0.0
    class_counts = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tensor = preprocess(frame)
            class_idx, confidence, duration_ms = infer(model, tensor, device)
            class_name = CIFAR10_CLASSES[class_idx]

            frame_count += 1
            total_inference_ms += duration_ms
            fps = 1000.0 / duration_ms if duration_ms > 0 else float("inf")

            # Track class distribution
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

            print(f"{frame_count:<8} {class_name:<14} {confidence:>9.4f} {duration_ms:>9.2f} {fps:>8.1f}")

            if csv_writer:
                csv_writer.writerow([frame_count, class_name, f"{confidence:.4f}", f"{duration_ms:.2f}", f"{fps:.1f}"])

    except KeyboardInterrupt:
        print("\n[Interrupted by user]")
    finally:
        cap.release()

    # Summary
    if frame_count > 0:
        avg_ms = total_inference_ms / frame_count
        avg_fps = 1000.0 / avg_ms if avg_ms > 0 else float("inf")
        top_class = max(class_counts, key=class_counts.get)

        print(f"\n{'=' * 70}")
        print(f"  Summary")
        print(f"  {'─' * 40}")
        print(f"  Frames processed:   {frame_count}")
        print(f"  Total inference:    {total_inference_ms:.2f} ms")
        print(f"  Avg time/frame:     {avg_ms:.2f} ms")
        print(f"  Avg FPS:            {avg_fps:.1f}")
        print(f"  Min time/frame:     (see per-frame log)")
        print(f"  {'─' * 40}")
        print(f"  Most frequent class: {top_class} ({class_counts[top_class]}/{frame_count} frames)")
        print(f"  Class distribution:  {dict(sorted(class_counts.items(), key=lambda x: -x[1]))}")
        print(f"{'=' * 70}")


def detect_device(model_path, requested):
    """
    Determine the inference device.
    
    'auto' mode: Uses CUDA for FP32 models, CPU for INT8 quantized models
    (quantized backends don't support CUDA inference in PyTorch).
    """
    if requested != "auto":
        return torch.device(requested)

    # INT8 quantized models must run on CPU
    basename = os.path.basename(model_path).lower()
    if "int8" in basename:
        print(f"[Device] INT8 model detected — using CPU")
        return torch.device("cpu")

    if torch.cuda.is_available():
        print(f"[Device] Using CUDA")
        return torch.device("cuda")

    print(f"[Device] Using CPU")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Model Inference with Metrics Logging",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Single image
  python inference_example.py --model cifar_teacher_fp32.pt --input photo.jpg

  # Video file with CSV export
  python inference_example.py --model cifar_qat_int8.pt --input clip.mp4 --output results.csv

  # Webcam (press Ctrl+C to stop)
  python inference_example.py --model cifar_student_kd.pt --input 0

  # Force CPU for any model
  python inference_example.py --model cifar_teacher_fp32.pt --input photo.jpg --device cpu

Models:
  cifar_teacher_fp32.pt   Teacher network (FP32, ~1.7MB)
  cifar_student_kd.pt     Student network after KD (FP32, ~162KB)
  cifar_qat_int8.pt       Teacher + QAT (INT8, ~433KB, CPU only)
""",
    )
    parser.add_argument("--model", required=True, help="Path to TorchScript .pt model")
    parser.add_argument("--input", required=True, help="Image path, video path, or camera index (0)")
    parser.add_argument("--device", default="auto", help="'cuda', 'cpu', or 'auto' (default: auto)")
    parser.add_argument("--output", default=None, help="Save per-frame results to CSV file")
    args = parser.parse_args()

    # Validate model exists
    if not os.path.isfile(args.model):
        print(f"Error: Model not found: {args.model}")
        return

    # Device
    device = detect_device(args.model, args.device)

    # Load model
    print(f"[Model] Loading: {args.model}")
    model = load_model(args.model, device)

    # Warmup
    print(f"[Warmup] Running 20 warmup iterations...")
    warmup(model, device)
    print(f"[Ready] Inference starting\n")

    # Optional CSV output
    csv_file = None
    csv_writer = None
    if args.output:
        csv_file = open(args.output, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "class", "confidence", "inference_ms", "fps"])

    try:
        # Route to image or video handler
        input_path = args.input
        if input_path.isdigit():
            process_video(model, input_path, device, csv_writer)
        else:
            if not os.path.isfile(input_path):
                print(f"Error: Input not found: {input_path}")
                return
            ext = os.path.splitext(input_path)[1].lower()
            if ext in IMAGE_EXTS:
                process_image(model, input_path, device, csv_writer)
            elif ext in VIDEO_EXTS:
                process_video(model, input_path, device, csv_writer)
            else:
                print(f"Error: Unsupported format '{ext}'")
                print(f"  Images: {sorted(IMAGE_EXTS)}")
                print(f"  Videos: {sorted(VIDEO_EXTS)}")
    finally:
        if csv_file:
            csv_file.close()
            print(f"\n[CSV] Results saved to: {args.output}")


if __name__ == "__main__":
    main()
