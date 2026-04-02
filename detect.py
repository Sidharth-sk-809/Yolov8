#!/usr/bin/env python3
"""
YOLOv8 Object Detection Script

This script performs object detection using the YOLOv8 model from Ultralytics.
It can detect objects in:
1. Image files (local or URL)
2. Live webcam feed

Usage:
    Image detection: python detect.py --mode image --source [path_or_url]
    Webcam detection: python detect.py --mode webcam
"""

import argparse
import sys
from pathlib import Path
from ultralytics import YOLO
import urllib.request
from PIL import Image
import io


def download_image_from_url(url):
    """Download image from URL and return PIL Image object"""
    try:
        response = urllib.request.urlopen(url)
        image_data = response.read()
        image = Image.open(io.BytesIO(image_data))
        return image
    except Exception as e:
        print(f"Error downloading image from URL: {e}")
        return None


def detect_image(model, source, output_path="results.jpg"):
    """
    Run object detection on an image.
    
    Args:
        model: YOLO model object
        source: Path to image file or URL
        output_path: Path to save the result image
    """
    try:
        print(f"Loading model and running detection on: {source}")
        
        # Run inference
        results = model.predict(source=source, conf=0.25, save=False)
        
        # Get the first result
        if results and len(results) > 0:
            result = results[0]
            
            # Get the annotated image
            annotated_image = result.plot()
            
            # Save the result
            Image.fromarray(annotated_image).save(output_path)
            print(f"✓ Detection complete! Results saved to: {output_path}")
            
            # Print detection statistics
            if result.boxes:
                print(f"✓ Found {len(result.boxes)} object(s)")
                for i, box in enumerate(result.boxes):
                    cls_name = result.names[int(box.cls)]
                    conf = box.conf[0].item()
                    print(f"  {i+1}. {cls_name}: {conf:.2%} confidence")
            else:
                print("No objects detected in the image.")
        else:
            print("No results returned from model")
            
    except Exception as e:
        print(f"Error during detection: {e}")
        sys.exit(1)


def detect_webcam(model):
    """
    Run object detection on live webcam feed.
    
    Args:
        model: YOLO model object
    """
    try:
        print("Starting webcam detection... Press 'q' to quit")
        print("Press 's' to save a frame")
        
        # Run inference on webcam
        results = model.predict(
            source=0,  # 0 = default webcam
            conf=0.25,
            save=False,
            device=0
        )
        
    except Exception as e:
        print(f"Error during webcam detection: {e}")
        print("Make sure your webcam is connected and accessible.")
        sys.exit(1)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="YOLOv8 Object Detection Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Detect objects in an image from URL
  python detect.py --mode image --source https://ultralytics.com/images/bus.jpg
  
  # Detect objects in a local image file
  python detect.py --mode image --source /path/to/image.jpg
  
  # Detect objects using webcam
  python detect.py --mode webcam
        """
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["image", "webcam"],
        default="image",
        help="Detection mode: 'image' for static images, 'webcam' for live video"
    )
    
    parser.add_argument(
        "--source",
        type=str,
        default="https://ultralytics.com/images/bus.jpg",
        help="Image source: file path or URL (default: bus.jpg from ultralytics)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="results.jpg",
        help="Output file path for detection results (default: results.jpg)"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Model to use (default: yolov8n.pt - smallest/fastest)"
    )
    
    args = parser.parse_args()
    
    # Load the YOLOv8 model
    print(f"Loading YOLOv8 model: {args.model}")
    try:
        model = YOLO(args.model)
        print(f"✓ Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Run detection based on mode
    if args.mode == "image":
        detect_image(model, args.source, args.output)
    elif args.mode == "webcam":
        detect_webcam(model)


if __name__ == "__main__":
    main()
