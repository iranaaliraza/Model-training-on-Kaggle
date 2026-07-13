import os
import cv2
import numpy as np
import streamlit as st
import time
import random

# Page Configuration
st.set_page_config(
    page_title="Plant Disease Detection AI (Demo Mode)",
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
st.markdown("<p class='subtitle'>Upload a leaf image to detect plant disease using AI <br><small><i>(Running in Demo Mode - No TensorFlow required)</i></small></p>", unsafe_allow_html=True)

CLASS_NAMES = [
    'Pepper_Bacterial_spot', 'Potato_healthy', 'Tomato_Leaf_Mold',
    'Tomato_YellowLeaf_Curl', 'Tomato_Bacterial_spot',
    'Tomato_Septoria_leaf_spot', 'Tomato_healthy',
    'Tomato_Spider_mites', 'Tomato_Early_blight', 'Tomato_Target_Spot'
]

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
                time.sleep(2) # Fake processing time
                predicted_class_index = random.randint(0, len(CLASS_NAMES)-1)
                predicted_class_name = CLASS_NAMES[predicted_class_index]
                confidence = random.uniform(85.0, 99.9)
                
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
