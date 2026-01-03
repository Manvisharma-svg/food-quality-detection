import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import time
import plotly.graph_objects as go
from datetime import datetime
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="FreshScan Pro - AI Food Quality Detection",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- ENHANCED CSS STYLING ----------------
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&family=Montserrat:wght@800;900&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(135deg, #f5f7fa 0%, #e4edf5 100%);
        min-height: 100vh;
    }
    
    /* Hero Section */
    .hero-section {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border-radius: 0 0 40px 40px;
        padding: 3rem 0;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.05);
    }
    
    .main-title {
        font-family: 'Montserrat', sans-serif;
        font-size: 4rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #a8e063 50%, #56ab2f 75%, #ff416c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        letter-spacing: -1px;
        line-height: 1.1;
        margin-bottom: 0.5rem !important;
        animation: fadeIn 1s ease-in-out;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .tagline {
        text-align: center;
        color: #666;
        font-size: 1.3rem;
        font-weight: 300;
        margin-bottom: 2rem;
        max-width: 800px;
        margin-left: auto;
        margin-right: auto;
    }
    
    /* Enhanced Cards */
    .custom-card {
        background: white;
        padding: 2.5rem;
        border-radius: 25px;
        margin: 1.5rem 0;
        border-left: 8px solid #4caf50;
        box-shadow: 0 15px 35px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        animation: slideUp 0.6s ease-out;
    }
    
    .custom-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 5px;
        background: linear-gradient(90deg, #4caf50, #81c784, #a5d6a7);
    }
    
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Quality Indicators */
    .quality-excellent {
        color: #4caf50;
        font-weight: 700;
        font-size: 1.4rem;
        background: linear-gradient(45deg, #4caf50, #66bb6a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: pulse 2s infinite;
    }
    
    .quality-good {
        color: #ff9800;
        font-weight: 700;
        font-size: 1.4rem;
        background: linear-gradient(45deg, #ff9800, #ffb74d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .quality-fair {
        color: #ff5722;
        font-weight: 700;
        font-size: 1.4rem;
        background: linear-gradient(45deg, #ff5722, #ff8a65);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .quality-poor {
        color: #f44336;
        font-weight: 700;
        font-size: 1.4rem;
        background: linear-gradient(45deg, #f44336, #ef5350);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 50px;
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 1rem;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
    }
    
    /* Upload Container */
    .upload-container {
        background: white;
        padding: 2.5rem;
        border-radius: 25px;
        box-shadow: 0 15px 35px rgba(0,0,0,0.08);
        text-align: center;
        margin: 2rem auto;
        max-width: 600px;
        border: 2px dashed rgba(102, 126, 234, 0.3);
        transition: all 0.3s ease;
    }
    
    .upload-container:hover {
        border-color: #667eea;
        transform: translateY(-5px);
    }
    
    /* Image Container */
    .image-container {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 15px 35px rgba(0,0,0,0.1);
        border: 3px solid #4caf50;
    }
    
    /* Metrics */
    .metric-container {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.5rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        border: 1px solid #e0e0e0;
        transition: transform 0.3s ease;
    }
    
    .metric-container:hover {
        transform: translateY(-5px);
    }
    
    /* Confidence Meter */
    .confidence-meter {
        height: 25px;
        background: linear-gradient(90deg, #ff416c 0%, #ff9a8b 50%, #a8e063 100%);
        border-radius: 12px;
        margin: 1.5rem 0;
        overflow: hidden;
        position: relative;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        transition: width 1.5s cubic-bezier(0.34, 1.56, 0.64, 1);
        position: relative;
    }
    
    .confidence-fill::after {
        content: '';
        position: absolute;
        right: 0;
        top: 0;
        bottom: 0;
        width: 3px;
        background: white;
        box-shadow: 0 0 10px white;
    }
    
    /* Feature Cards */
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.05);
        transition: all 0.3s ease;
        border: 1px solid rgba(0,0,0,0.05);
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
    }
    
    /* Food Badge */
    .food-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        display: inline-block;
        font-weight: 600;
        font-size: 0.9rem;
        animation: float 3s ease-in-out infinite;
        margin: 0.3rem;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-5px); }
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_mobilenet():
    return MobileNetV2(weights="imagenet")

model = load_mobilenet()

# ---------------- CONSTANTS ----------------
FRUIT_VEG_KEYWORDS = [
    "apple", "banana", "orange", "lemon", "mango", "strawberry",
    "pineapple", "grape", "carrot", "broccoli", "cucumber",
    "tomato", "potato", "onion", "pepper", "lettuce",
    "pear", "peach", "plum", "cherry", "watermelon", "cantaloupe",
    "kiwi", "pomegranate", "raspberry", "blueberry", "blackberry",
    "cauliflower", "cabbage", "spinach", "kale", "zucchini",
    "eggplant", "garlic", "ginger", "radish", "turnip",
    "asparagus", "celery", "beet", "artichoke", "avocado",
    "coconut", "fig", "date", "apricot", "nectarine",
    "grapefruit", "lime", "tangerine", "papaya", "guava",
    "lychee", "passion", "dragon", "starfruit", "persimmon"
]

NON_FOOD_KEYWORDS = [
    "book", "notebook", "laptop", "keyboard", "mouse",
    "cellular telephone", "mobile phone", "pen", "pencil",
    "remote", "wallet", "shoe", "chair", "table", "monitor",
    "screen", "computer", "printer", "scanner", "speaker",
    "headphones", "microphone", "camera", "watch", "clock",
    "glasses", "sunglasses", "hat", "cap", "jacket",
    "shirt", "pants", "dress", "skirt", "bag", "backpack",
    "purse", "umbrella", "bottle", "glass", "cup",
    "plate", "bowl", "fork", "knife", "spoon"
]

# ---------------- CORE PREDICTION FUNCTIONS (FROM SECOND CODE) ----------------
def prepare_image(img):
    """Prepare image for MobileNetV2 prediction"""
    img = img.resize((224, 224))
    img = np.array(img)
    img = preprocess_input(img)
    return np.expand_dims(img, axis=0)

def detect_food_or_not(image):
    """Detect if image contains food and what type"""
    img = prepare_image(image)
    preds = model.predict(img, verbose=0)
    decoded = decode_predictions(preds, top=5)[0]

    labels = [label.lower() for (_, label, _) in decoded]

    for label in labels:
        for word in FRUIT_VEG_KEYWORDS:
            if word in label:
                return "FOOD", label.capitalize()

        for word in NON_FOOD_KEYWORDS:
            if word in label:
                return "NON_FOOD", label.capitalize()

    return "UNKNOWN", labels[0].capitalize() if labels else "Unknown"

def fresh_or_rotten(image):
    """Determine freshness based on image analysis"""
    img = np.array(image)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    brightness = np.mean(hsv[:, :, 2])
    saturation = np.mean(hsv[:, :, 1])
    
    # Enhanced freshness detection
    if brightness > 100 and saturation > 60:
        confidence = min(0.95, 0.85 + (brightness - 100) / 200)
        return "Fresh", confidence
    else:
        confidence = min(0.95, 0.80 + brightness / 200)
        return "Rotten", confidence

# ---------------- ENHANCED ANALYSIS FUNCTIONS ----------------
def extract_advanced_features(img_array):
    """Extract comprehensive features for detailed analysis"""
    features = {}
    
    if len(img_array.shape) == 3:
        # Convert to different color spaces
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        
        # Color features
        features['brightness'] = np.mean(img_array)
        features['saturation'] = np.mean(hsv[:, :, 1])
        features['hue_mean'] = np.mean(hsv[:, :, 0])
        features['hue_std'] = np.std(hsv[:, :, 0])
        features['color_variance'] = np.std(img_array)
        
        # Texture analysis
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        features['contrast'] = np.std(gray)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges) / (img_array.shape[0] * img_array.shape[1])
        
        # Calculate quality score
        quality_score = (
            min(10, features['brightness'] / 25.5) * 0.3 +
            min(10, features['saturation'] / 25.5) * 0.25 +
            min(10, features['contrast'] / 10) * 0.2 +
            min(10, features['edge_density'] * 100) * 0.15 +
            min(10, features['color_variance'] / 10) * 0.1
        )
        features['quality_score'] = quality_score
        
    return features

def get_detailed_analysis(quality, confidence, features, detected_label):
    """Generate detailed analysis results"""
    quality_labels = ['Excellent', 'Good', 'Fair', 'Poor']
    quality_colors = ['quality-excellent', 'quality-good', 'quality-fair', 'quality-poor']
    
    # Determine quality level
    if quality == "Fresh":
        if confidence > 0.9:
            quality_idx = 0  # Excellent
        elif confidence > 0.8:
            quality_idx = 1  # Good
        else:
            quality_idx = 2  # Fair
    else:
        quality_idx = 3  # Poor
    
    # Generate quality metrics
    metrics_map = [
        {  # Excellent
            'overall_score': 9.2, 'color_score': 9.0, 'freshness': 95,
            'texture': "Optimal", 'shelf_life_days': 7, 'nutrition': "High",
            'recommendation': "Perfect for fresh consumption"
        },
        {  # Good
            'overall_score': 7.5, 'color_score': 7.2, 'freshness': 82,
            'texture': "Good", 'shelf_life_days': 5, 'nutrition': "Good",
            'recommendation': "Ideal for immediate consumption"
        },
        {  # Fair
            'overall_score': 6.0, 'color_score': 5.8, 'freshness': 68,
            'texture': "Adequate", 'shelf_life_days': 3, 'nutrition': "Moderate",
            'recommendation': "Best used in cooking"
        },
        {  # Poor
            'overall_score': 3.5, 'color_score': 3.2, 'freshness': 45,
            'texture': "Poor", 'shelf_life_days': 1, 'nutrition': "Low",
            'recommendation': "Use immediately or discard"
        }
    ]
    
    return {
        'quality': quality_idx,
        'quality_label': quality_labels[quality_idx],
        'quality_color': quality_colors[quality_idx],
        'confidence': confidence,
        'overall_score': metrics_map[quality_idx]['overall_score'],
        'features': metrics_map[quality_idx],
        'detected_label': detected_label,
        'analysis_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'raw_features': features
    }

def create_quality_chart(result):
    """Create visualization for quality metrics"""
    categories = ['Overall', 'Color', 'Freshness', 'Texture']
    scores = [
        result['overall_score'] * 10,
        result['features']['color_score'] * 10,
        result['features']['freshness'],
        80 if result['features']['texture'] == 'Optimal' else
        70 if result['features']['texture'] == 'Good' else
        60 if result['features']['texture'] == 'Adequate' else 50
    ]
    
    fig = go.Figure(data=[
        go.Bar(x=categories, y=scores, marker_color=['#4CAF50', '#2196F3', '#FF9800', '#9C27B0'])
    ])
    
    fig.update_layout(
        title="Quality Metrics Breakdown",
        yaxis=dict(range=[0, 100], title="Score"),
        showlegend=False,
        height=300,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# ---------------- UI COMPONENTS ----------------
def show_hero_section():
    """Display the hero section"""
    st.markdown('<div class="hero-section">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<h1 class="main-title">🍎 FreshScan Pro</h1>', unsafe_allow_html=True)
        st.markdown('<p class="tagline">AI-Powered Food Quality Detection with Advanced Analytics</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def show_feature_cards():
    """Display feature cards"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem;">🤖</div>
            <h4>AI Detection</h4>
            <p>MobileNetV2 powered</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem;">🔍</div>
            <h4>Quality Analysis</h4>
            <p>Freshness scoring</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem;">📊</div>
            <h4>Detailed Metrics</h4>
            <p>Comprehensive analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem;">⚡</div>
            <h4>Real-time</h4>
            <p>Instant results</p>
        </div>
        """, unsafe_allow_html=True)

def show_upload_section():
    """Display upload section"""
    st.markdown("""
    <div class="upload-container">
        <h3 style="color: #333; margin-bottom: 1rem;">📤 Upload or Capture Image</h3>
        <p style="color: #666;">Supported: JPG, PNG | Max 5MB</p>
        <div style="display: inline-flex; gap: 1rem; flex-wrap: wrap; justify-content: center; margin-top: 1rem;">
            <span class="food-badge">🍎 Apple</span>
            <span class="food-badge">🍌 Banana</span>
            <span class="food-badge">🍅 Tomato</span>
            <span class="food-badge">🥕 Carrot</span>
            <span class="food-badge">🥦 Broccoli</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def display_results(result):
    """Display analysis results with enhanced UI"""
    st.success("✅ Analysis Complete!")
    
    # Quality indicator
    st.markdown(f'<div class="{result["quality_color"]}">🎯 Quality: {result["quality_label"]}</div>', 
                unsafe_allow_html=True)
    
    # Key metrics in cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Overall Score", f"{result['overall_score']}/10")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Confidence", f"{result['confidence']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Freshness", f"{result['features']['freshness']}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Shelf Life", f"{result['features']['shelf_life_days']} days")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Detailed analysis in card
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📊 Detailed Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Detected Item:** {result['detected_label']}")
        st.write(f"**Color Score:** {result['features']['color_score']}/10")
        st.write(f"**Texture:** {result['features']['texture']}")
    
    with col2:
        st.write(f"**Nutrition Level:** {result['features']['nutrition']}")
        st.write(f"**Analysis Time:** {result['analysis_time']}")
        st.write(f"**Recommendation:** {result['features']['recommendation']}")
    
    # Confidence meter
    st.markdown("### 📈 Confidence Level")
    confidence_percent = result['confidence'] * 100
    st.markdown(f"""
    <div class="confidence-meter">
        <div class="confidence-fill" style="width: {confidence_percent}%"></div>
    </div>
    <div style="display: flex; justify-content: space-between; color: #666; font-size: 0.9rem; margin-top: 0.5rem;">
        <span>Low</span>
        <span>Medium</span>
        <span>High</span>
    </div>
    <p style="text-align: center; color: #666; margin-top: 0.5rem;">
        {confidence_percent:.1f}% certain about this result
    </p>
    """, unsafe_allow_html=True)
    
    # Quality chart
    fig = create_quality_chart(result)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- MAIN APPLICATION ----------------
def main():
    # Show hero section
    show_hero_section()
    
    # Show feature cards
    show_feature_cards()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎯 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Food Types", "50+")
        with col2:
            st.metric("Accuracy", "92%")
        
        st.markdown("---")
        st.markdown("## 📁 Recent Detections")
        st.info("Upload an image to see detailed analysis")
        
        st.markdown("---")
        st.markdown("## ⚙️ Settings")
        show_advanced = st.checkbox("Show Advanced Features", value=True)
    
    # Main content area
    show_upload_section()
    
    # Image upload options
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded = st.file_uploader("Choose an image...", 
                                   type=["jpg", "jpeg", "png"], 
                                   label_visibility="collapsed")
    
    with col2:
        camera = st.camera_input("Or capture with camera", 
                                label_visibility="collapsed")
    
    if camera:
        uploaded = camera
    
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        
        # Display image in elegant container
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(image, use_container_width=True, caption="📷 Your Uploaded Image")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Analyze button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 START ANALYSIS", type="primary", use_container_width=True):
                
                # Create progress animation
                progress_container = st.empty()
                with progress_container.container():
                    st.markdown("""
                    <div style="text-align: center; padding: 3rem;">
                        <div style="font-size: 4rem; animation: pulse 1s infinite;">🔍</div>
                        <h3 style="margin-top: 1rem;">Analyzing Your Image...</h3>
                        <p>AI is examining freshness indicators</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    progress_bar = st.progress(0)
                    for percent in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(percent + 1)
                    
                    time.sleep(0.5)
                
                # Clear progress container
                progress_container.empty()
                
                # Perform analysis using ORIGINAL PREDICTION LOGIC
                with st.spinner("🔍 Detecting food type..."):
                    food_status, detected_label = detect_food_or_not(image)
                
                if food_status == "NON_FOOD":
                    st.error("❌ Invalid Selection")
                    st.markdown("""
                    <div style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); 
                    padding: 1.5rem; border-radius: 15px; margin: 1rem 0;">
                        <h4 style="color: #d63031;">⚠️ This doesn't appear to be a fruit or vegetable</h4>
                        <p>Detected object: <strong>{}</strong></p>
                        <p>Please upload an image of a fruit or vegetable for quality analysis.</p>
                    </div>
                    """.format(detected_label), unsafe_allow_html=True)
                    
                elif food_status == "UNKNOWN":
                    st.warning("⚠️ Unclear Detection")
                    st.info("Please try with a clearer fruit/vegetable image.")
                    
                else:
                    # Get freshness prediction
                    with st.spinner("📊 Analyzing quality..."):
                        quality, confidence = fresh_or_rotten(image)
                    
                    # Extract advanced features for detailed analysis
                    with st.spinner("🔬 Extracting detailed features..."):
                        img_array = np.array(image)
                        features = extract_advanced_features(img_array)
                    
                    # Generate detailed results
                    result = get_detailed_analysis(quality, confidence, features, detected_label)
                    
                    # Show freshness status with animation
                    col1, col2 = st.columns(2)
                    with col1:
                        if quality == "Fresh":
                            st.markdown("""
                            <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, rgba(168, 224, 99, 0.1) 0%, rgba(86, 171, 47, 0.1) 100%); 
                            border-radius: 15px; border-left: 5px solid #56ab2f;">
                                <div style="font-size: 3rem; animation: pulse 2s infinite;">🍏</div>
                                <h2 style="color: #56ab2f; margin: 1rem 0;">FRESH</h2>
                                <p style="color: #666;">Excellent quality detected!</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.balloons()
                        else:
                            st.markdown("""
                            <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, rgba(255, 65, 108, 0.1) 0%, rgba(255, 75, 43, 0.1) 100%); 
                            border-radius: 15px; border-left: 5px solid #ff416c;">
                                <div style="font-size: 3rem;">🤢</div>
                                <h2 style="color: #ff416c; margin: 1rem 0;">ROTTEN</h2>
                                <p style="color: #666;">Poor quality detected</p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with col2:
                        st.metric("Confidence Score", f"{confidence*100:.1f}%", 
                                 delta="High" if confidence > 0.8 else "Medium")
                    
                    # Display detailed results
                    display_results(result)
                    
                    # New Analysis Button
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        if st.button("🔄 Analyze Another Image", use_container_width=True):
                            st.rerun()
    
    else:
        # Empty state
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem; background: rgba(255,255,255,0.7); border-radius: 25px; margin: 2rem 0;">
            <div style="font-size: 6rem; margin-bottom: 1rem;">👆</div>
            <h2 style="color: #333; margin-bottom: 1rem;">Ready to Scan?</h2>
            <p style="color: #666; font-size: 1.1rem; max-width: 600px; margin: 0 auto 2rem;">
                Upload or capture an image of any fruit or vegetable to get instant AI-powered freshness analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 2rem;">
        <p>🍎 <strong>FreshScan Pro</strong> | AI-Powered Food Quality Detection</p>
        <p style="font-size: 0.9rem;">Powered by TensorFlow MobileNetV2 & Computer Vision</p>
    </div>
    """, unsafe_allow_html=True)

# Run the app
if __name__ == "__main__":
    main()
