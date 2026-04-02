# YOLOv8 Object Detection

A Python project for real-time object detection using YOLOv8 (ultralytics). This project includes both image-based detection and live webcam detection capabilities.

## Features

- ✅ Object detection on images (local files or URLs)
- ✅ Live webcam detection
- ✅ YOLOv8 nano model (lightweight and fast)
- ✅ Saves detection results with bounding boxes
- ✅ Confidence-based filtering
- ✅ Easy-to-use command-line interface

## Project Structure

```
.
├── detect.py           # Main detection script
├── requirements.txt    # Python dependencies
├── .gitignore         # Git ignore file
├── README.md          # This file
└── results.jpg        # Example output (detection on bus image)
```

## Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Yolov8.git
   cd Yolov8
   ```

2. **Create a virtual environment** (optional but recommended)
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate  # On Windows: myenv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Image Detection

Detect objects in an image from URL:
```bash
python detect.py --mode image --source https://ultralytics.com/images/bus.jpg
```

Detect objects in a local image file:
```bash
python detect.py --mode image --source /path/to/image.jpg --output results.jpg
```

### Webcam Detection

Detect objects using your webcam:
```bash
python detect.py --mode webcam
```

### Command-line Options

```bash
python detect.py --help
```

Available options:
- `--mode {image, webcam}` - Detection mode (default: image)
- `--source` - Image source: file path or URL (default: bus.jpg from ultralytics)
- `--output` - Output file path for detection results (default: results.jpg)
- `--model` - Model to use (default: yolov8n.pt - smallest/fastest)

## Supported Models

YOLOv8 offers several model sizes:
- `yolov8n.pt` - Nano (fastest, least accurate) ⚡
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (slowest, most accurate)

### Example with Different Model

```bash
python detect.py --mode image --source image.jpg --model yolov8m.pt
```

## Example Output

**Input Image:**
![Bus image with multiple people and a stop sign]

**Detection Results:**
![YOLOv8 detection with bounding boxes]

The script detects:
- 1 bus (87.34% confidence)
- 4 persons (ranging from 26-86% confidence)
- 1 stop sign (25.51% confidence)

## Requirements

See [requirements.txt](requirements.txt) for complete dependencies:

- **ultralytics** - YOLOv8 model framework
- **torch** & **torchvision** - Deep learning framework
- **opencv-python** - Image processing
- **pillow** - Image manipulation
- **numpy** - Numerical computing
- **matplotlib** - Visualization
- **requests** - HTTP library

## Performance

On a standard CPU using YOLOv8 Nano:
- Average inference time: ~30ms per image
- Model size: ~6.3 MB
- Memory usage: ~0.5 GB

## Troubleshooting

### SSL Certificate Error
If you encounter SSL certificate errors when downloading the model:
```bash
pip install certifi
/Applications/Python\ 3.X/Install\ Certificates.command  # macOS
```

### Webcam Not Working
- Ensure your webcam is connected and accessible
- Check camera permissions in System Preferences (macOS)
- Try using a different source (e.g., 1 instead of 0)

### CUDA/GPU Support
To enable GPU acceleration (NVIDIA GPU required):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [YOLO Official Site](https://www.ultralytics.com/)

## License

This project uses YOLOv8 from Ultralytics under the AGPL-3.0 license.

## Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## Author

Created as a YOLOv8 object detection demonstration project.

---

**Happy Detecting! 🎯**
