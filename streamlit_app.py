import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# Set page config
st.set_page_config(
    page_title="Indian Currency Detection",
    page_icon="💰",
    layout="wide"
)

# Define currency labels and colors
CURRENCY_LABELS = {
    0: '10 Rupees',
    1: '100 Rupees', 
    2: '20 Rupees',
    3: '200 Rupees',
    4: '50 Rupees',
    5: '500 Rupees'
}

# Bounding box colors (using the same color scheme as original)
BBOX_COLORS = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

@st.cache_resource
def load_model():
    """Load the YOLO model"""
    try:
        model_path = "my_model.pt"
        if not os.path.exists(model_path):
            st.error(f"Model file '{model_path}' not found. Please ensure the model file is in the same directory as this app.")
            return None
        model = YOLO(model_path, task='detect')
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def detect_currency(image, model, confidence_threshold=0.5):
    """Perform currency detection on an image"""
    # Convert PIL image to OpenCV format
    opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Run inference
    results = model(opencv_image, verbose=False)
    detections = results[0].boxes
    
    # Process detections
    detected_currencies = []
    total_value = 0
    
    for i in range(len(detections)):
        # Get bounding box coordinates
        xyxy_tensor = detections[i].xyxy.cpu()
        xyxy = xyxy_tensor.numpy().squeeze()
        xmin, ymin, xmax, ymax = xyxy.astype(int)
        
        # Get class and confidence
        classidx = int(detections[i].cls.item())
        conf = detections[i].conf.item()
        
        if conf > confidence_threshold:
            classname = CURRENCY_LABELS.get(classidx, f'Class {classidx}')
            
            # Draw bounding box
            color = BBOX_COLORS[classidx % len(BBOX_COLORS)]
            cv2.rectangle(opencv_image, (xmin, ymin), (xmax, ymax), color, 2)
            
            # Draw label
            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(ymin, labelSize[1] + 10)
            cv2.rectangle(opencv_image, (xmin, label_ymin-labelSize[1]-10), 
                         (xmin+labelSize[0], label_ymin+baseLine-10), color, cv2.FILLED)
            cv2.putText(opencv_image, label, (xmin, label_ymin-7), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Store detection info
            currency_value = int(classname.split()[0]) if classname.split()[0].isdigit() else 0
            detected_currencies.append({
                'currency': classname,
                'confidence': conf,
                'value': currency_value,
                'bbox': (xmin, ymin, xmax, ymax)
            })
            total_value += currency_value
    
    # Convert back to RGB for display
    result_image = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2RGB)
    
    return result_image, detected_currencies, total_value

def main():
    st.title("💰 Indian Currency Detection App")
    st.markdown("Upload an image to detect Indian currency notes using YOLO object detection")
    
    # Load model
    model = load_model()
    if model is None:
        st.stop()
    
    # Sidebar for settings
    st.sidebar.header("Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        min_value=0.1, 
        max_value=1.0, 
        value=0.5, 
        step=0.05,
        help="Minimum confidence score for detection"
    )
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload an image containing Indian currency notes"
    )
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Process the image
        with st.spinner("Detecting currency..."):
            result_image, detections, total_value = detect_currency(
                image, model, confidence_threshold
            )
        
        with col2:
            st.subheader("Detection Results")
            st.image(result_image, caption="Detected Currency", use_container_width=True)
        
        # Display detection summary
        st.subheader("Detection Summary")
        
        if detections:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Notes Detected", len(detections))
            
            with col2:
                st.metric("Total Value", f"₹{total_value}")
            
            with col3:
                avg_confidence = sum(d['confidence'] for d in detections) / len(detections)
                st.metric("Average Confidence", f"{avg_confidence:.2%}")
            
            # Detailed detection table
            st.subheader("Detailed Detections")
            detection_data = []
            for i, detection in enumerate(detections, 1):
                detection_data.append({
                    "S.No": i,
                    "Currency": detection['currency'],
                    "Value (₹)": detection['value'],
                    "Confidence": f"{detection['confidence']:.2%}",
                    "Bounding Box": f"({detection['bbox'][0]}, {detection['bbox'][1]}) to ({detection['bbox'][2]}, {detection['bbox'][3]})"
                })
            
            st.dataframe(detection_data, use_container_width=True)
            
            # Currency breakdown
            st.subheader("Currency Breakdown")
            currency_counts = {}
            for detection in detections:
                currency = detection['currency']
                if currency in currency_counts:
                    currency_counts[currency] += 1
                else:
                    currency_counts[currency] = 1
            
            for currency, count in currency_counts.items():
                value = int(currency.split()[0]) if currency.split()[0].isdigit() else 0
                st.write(f"• {currency}: {count} note(s) - Total value: ₹{value * count}")
        
        else:
            st.warning("No currency notes detected in the image. Try adjusting the confidence threshold or upload a clearer image.")
    
    # Sample images section
    st.sidebar.markdown("---")
    st.sidebar.subheader("About the Model")
    st.sidebar.info(
        "This model can detect the following Indian currency notes:\n"
        "• ₹10 notes\n"
        "• ₹20 notes\n"
        "• ₹50 notes\n"
        "• ₹100 notes\n"
        "• ₹200 notes\n"
        "• ₹500 notes"
    )
    
    # Instructions
    with st.expander("📝 Instructions"):
        st.markdown("""
        1. **Upload an image**: Click on 'Choose an image...' and select an image containing Indian currency notes
        2. **Adjust confidence threshold**: Use the slider in the sidebar to set the minimum confidence for detection
        3. **View results**: The app will display the original image alongside the detection results
        4. **Analyze detections**: Check the summary table for detailed information about each detected note
        
        **Tips for better results:**
        - Use clear, well-lit images
        - Ensure currency notes are clearly visible
        - Avoid blurry or low-resolution images
        - Try different confidence thresholds if needed
        """)

if __name__ == "__main__":
    main()
