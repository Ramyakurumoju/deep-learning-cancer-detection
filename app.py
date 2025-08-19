import base64
import io
import cv2
import numpy as np
from flask import Flask, render_template, request, flash, redirect, url_for
from tensorflow.keras.models import load_model

# Define the input image size used during training
IMG_WIDTH = 64
IMG_HEIGHT = 64

# Mapping from predicted index to class name
CLASS_MAP = {
    0: "all_benign",
    1: "all_early",
    2: "all_pre",
    3: "others"
}

app = Flask(__name__)
app.secret_key = "dawdawawdawwddsslo"  # Replace with a secure key in production

# Load the model once when the app starts
model = load_model("classification_CNN.h5")


def cv2_to_base64(img):
    """
    Convert a CV2 image (NumPy array) to a base64-encoded PNG for embedding in HTML.
    """
    # Encode the image to PNG
    _, buffer = cv2.imencode('.png', img)
    # Convert to base64 bytes, then decode to UTF-8 for HTML
    return base64.b64encode(buffer).decode('utf-8')


def segment_purple(image):
    """
    Segment the purple regions from the input BGR image using HSV color thresholding.
    Returns (segmented_image, mask).
    """
    # Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define a range for purple in HSV space (tweak as needed)
    lower_purple = np.array([120, 50, 50], dtype=np.uint8)
    upper_purple = np.array([150, 255, 255], dtype=np.uint8)
    
    # Create a binary mask where purple pixels are white
    mask = cv2.inRange(hsv, lower_purple, upper_purple)
    
    # Morphological operations to reduce noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Apply mask to original image
    segmented = cv2.bitwise_and(image, image, mask=mask)
    
    return segmented, mask


def preprocess_image_file_for_classification(file):
    """
    Preprocess the uploaded image file for classification.
    Reads the image from the file stream, decodes it using OpenCV,
    resizes it to the target dimensions, and expands dimensions to
    match the model input shape.
    """
    # Convert file to NumPy array
    file_bytes = np.frombuffer(file.read(), np.uint8)
    # Decode as a CV2 image (BGR)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Error processing image file for classification.")
    # Resize to the target dimensions
    image_resized = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    # Expand dimensions to create batch shape (1, IMG_HEIGHT, IMG_WIDTH, 3)
    image_input = np.expand_dims(image_resized, axis=0)
    return image, image_input  # Return both original and preprocessed


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Ensure a file is part of the POST request
        if 'file' not in request.files:
            flash("No file part in the request.")
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash("No file selected.")
            return redirect(request.url)
        
        try:
            # Reset the file pointer to the beginning
            file.seek(0)
            # Preprocess the image for classification and also keep the original
            original_image, image_input = preprocess_image_file_for_classification(file)
            
            # 1. Predict the class probabilities using the CNN model
            predictions = model.predict(image_input)
            predicted_index = np.argmax(predictions, axis=1)[0]
            predicted_label = CLASS_MAP.get(predicted_index, "Unknown")
            
            # 2. Segment purple areas
            segmented_image, mask = segment_purple(original_image)
            
            # Convert images to base64 for display
            original_b64 = cv2_to_base64(original_image)
            segmented_b64 = cv2_to_base64(segmented_image)
            mask_b64 = cv2_to_base64(mask)
            
        except Exception as e:
            flash(f"Error processing image: {e}")
            return redirect(request.url)
        
        # Render the result template with classification & segmentation images
        return render_template(
            'result.html',
            prediction=predicted_label,
            original_img=original_b64,
            segmented_img=segmented_b64,
            mask_img=mask_b64
        )
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
