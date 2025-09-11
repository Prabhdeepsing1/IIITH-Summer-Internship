# Indian Currency Detection Streamlit App

A simple web application built with Streamlit that uses a YOLO model to detect Indian currency notes in images.

## Features

- **Image Upload**: Upload images containing Indian currency notes
- **Real-time Detection**: Detect currency notes with bounding boxes and confidence scores
- **Currency Recognition**: Identifies ₹10, ₹20, ₹50, ₹100, ₹200, and ₹500 notes
- **Value Calculation**: Automatically calculates the total value of detected notes
- **Confidence Threshold**: Adjustable confidence threshold for detections
- **Detailed Analysis**: Shows detection summary and breakdown by currency type

## Setup and Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Installation Steps

1. **Clone or download the project**
   ```bash
   cd IndianCurrencyDetection
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model file is present**
   Make sure `my_model.pt` is in the same directory as `streamlit_app.py`

## Running the Application

1. **Start the Streamlit app**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **Open your web browser**
   - The app will automatically open in your default browser
   - If not, navigate to `http://localhost:8501`

## How to Use

1. **Upload an Image**: Click on "Choose an image..." and select an image containing Indian currency notes
2. **Adjust Confidence**: Use the sidebar slider to set the minimum confidence threshold for detections
3. **View Results**: The app will display:
   - Original image alongside detection results
   - Bounding boxes around detected currency notes
   - Confidence scores for each detection
   - Total value calculation
   - Detailed breakdown by currency type

## Supported Currency Notes

The model can detect the following Indian currency denominations:
- ₹10 notes
- ₹20 notes
- ₹50 notes
- ₹100 notes
- ₹200 notes
- ₹500 notes

## Tips for Better Results

- Use clear, well-lit images
- Ensure currency notes are clearly visible and not overlapping
- Avoid blurry or low-resolution images
- Try adjusting the confidence threshold if detections are missed or too sensitive

## Project Structure

```
IndianCurrencyDetection/
├── streamlit_app.py          # Main Streamlit application
├── yolo_detect.py           # Original YOLO detection script
├── my_model.pt              # Trained YOLO model
├── requirements.txt         # Python dependencies
├── data.yaml               # Dataset configuration
├── weights/                # Model weights directory
│   ├── best.pt
│   └── last.pt
└── Results/                # Sample results directory
```

## Troubleshooting

- **Model not found error**: Ensure `my_model.pt` is in the same directory as `streamlit_app.py`
- **Import errors**: Make sure all requirements are installed with `pip install -r requirements.txt`
- **Performance issues**: Try reducing image size or adjusting confidence threshold
- **No detections**: Check image quality and try lowering the confidence threshold

## Original Command Line Tool

The original command-line detection tool is also available as `yolo_detect.py`. You can use it as follows:

```bash
python yolo_detect.py --model my_model.pt --source path/to/image.jpg
```

## Dependencies

- streamlit
- ultralytics
- torch
- opencv-python
- pillow
- numpy
- matplotlib
