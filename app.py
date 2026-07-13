import os
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

# Page Configuration
st.set_page_config(
    page_title="Plant Disease Detection AI",
    page_icon="🌿",
    layout="centered"
)

# Custom CSS for a clean, modern, and professional UI
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2e7d32;
        text-align: center;
        font-family: 'Inter', sans-serif;
    }
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .st-emotion-cache-1v0mbdj > img {
        border-radius: 10px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Headers
st.markdown("<h1>🌿 Plant Disease Detection AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Upload a leaf image to detect plant disease using AI</p>", unsafe_allow_html=True)

# Configuration Constants
MODEL_PATH = "model.h5"
CLASS_NAMES = [
    'Pepper_Bacterial_spot', 'Potato_healthy', 'Tomato_Leaf_Mold',
    'Tomato_YellowLeaf_Curl', 'Tomato_Bacterial_spot',
    'Tomato_Septoria_leaf_spot', 'Tomato_healthy',
    'Tomato_Spider_mites', 'Tomato_Early_blight', 'Tomato_Target_Spot'
]

@st.cache_resource
def load_prediction_model(path):
    """Loads the Keras model. Returns the model or an error string/None."""
    if not os.path.exists(path):
        return None
    try:
        return load_model(path)
    except Exception as e:
        return str(e)

# Load the Model
model_or_err = load_prediction_model(MODEL_PATH)

if model_or_err is None:
    st.error("⚠️ **Model file not found.** Please ensure 'model.h5' is placed in the same directory as this application.")
    st.stop()
elif isinstance(model_or_err, str):
    st.error(f"⚠️ **Error loading model:** {model_or_err}")
    st.stop()
else:
    model = model_or_err

# File Uploader
uploaded_file = st.file_uploader(
    "Choose a plant leaf image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        # Read the uploaded image
        image_bytes = uploaded_file.read()
        image_array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if image is None:
            st.error("⚠️ **Invalid image file.** Please upload a valid JPG, JPEG, or PNG image.")
        else:
            # Convert BGR to RGB for accurate color representation in Streamlit
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Display image cleanly
            st.image(image_rgb, caption="Uploaded Leaf Image", use_column_width=True)
            
            # Prediction Process
            with st.spinner("Analyzing image... Please wait."):
                # Preprocess: resize to (100, 100) and normalize using original BGR image
                # (The notebook model was trained on cv2.imread which loads as BGR)
                img_resized = cv2.resize(image, (100, 100))
                img_normalized = img_resized.astype(np.float32) / 255.0
                img_expanded = np.expand_dims(img_normalized, axis=0)
                
                # Predict
                predictions = model.predict(img_expanded)
                predicted_class_index = np.argmax(predictions[0])
                
                # Handle out of bounds index if model was trained on more classes than provided
                if predicted_class_index < len(CLASS_NAMES):
                    predicted_class_name = CLASS_NAMES[predicted_class_index]
                else:
                    predicted_class_name = f"Unknown Class (Index {predicted_class_index})"
                    
                confidence = predictions[0][predicted_class_index] * 100
                
            # Display Results Professionally
            st.markdown("---")
            formatted_name = predicted_class_name.replace('_', ' ')
            
            if "healthy" in predicted_class_name.lower():
                st.success(f"### 🎯 Prediction: {formatted_name}\n**Confidence:** {confidence:.2f}%")
            else:
                st.warning(f"### ⚠️ Prediction: {formatted_name}\n**Confidence:** {confidence:.2f}%")
                
    except Exception as e:
        st.error(f"⚠️ **An error occurred during processing:** {str(e)}")
else:
    st.info("💡 **Awaiting image upload.** Please upload a leaf image to see the prediction.")
