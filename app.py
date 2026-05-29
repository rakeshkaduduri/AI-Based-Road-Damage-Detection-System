import streamlit as st
import numpy as np
import json
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from PIL import Image


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🛣️",
    layout="wide"
)


# =========================================================
# LOAD MODEL
# =========================================================

model = load_model(
    "road_damage_model.keras"
)


# =========================================================
# LOAD LABELS
# =========================================================

with open(
    "label_mapping.json",
    "r"
) as f:

    label_mapping = json.load(f)


class_names = {
    value:key
    for key, value in label_mapping.items()
}


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #050816;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.hero-box {
    background: linear-gradient(
        135deg,
        #081F5C,
        #0B1120
    );

    padding: 40px;

    border-radius: 25px;

    border: 1px solid #1E3A8A;

    text-align: center;

    margin-bottom: 30px;
}

.hero-title {
    font-size: 52px;
    font-weight: bold;
    color: white;
}

.hero-subtitle {
    font-size: 22px;
    color: #CBD5E1;
    margin-top: 20px;
    line-height: 1.7;
}

.section-title {
    text-align: center;
    font-size: 34px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
    margin-bottom: 25px;
}

.info-card {
    background-color: #0F172A;

    border-radius: 20px;

    padding: 30px;

    border: 1px solid #1E293B;

    height: 100%;
}

.card-title {
    text-align: center;

    font-size: 28px;

    font-weight: bold;

    margin-top: 15px;

    margin-bottom: 20px;
}

.card-text {
    color: #CBD5E1;

    font-size: 18px;

    line-height: 1.8;

    text-align: justify;
}

.prediction-box {

    background: linear-gradient(
        135deg,
        #052e16,
        #064e3b
    );

    padding: 30px;

    border-radius: 20px;

    border: 1px solid #10B981;

    text-align: center;
}

.metric-box {

    background-color: #111827;

    padding: 20px;

    border-radius: 18px;

    border: 1px solid #374151;

    text-align: center;
}

.metric-title {

    font-size: 18px;

    color: #9CA3AF;
}

.metric-value {

    font-size: 28px;

    font-weight: bold;

    color: white;
}

.upload-box {

    background-color: #0F172A;

    border-radius: 20px;

    padding: 25px;

    border: 2px dashed #2563EB;
}

.footer-box {

    text-align: center;

    color: #94A3B8;

    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero-box">

<div style="font-size:70px;">
🛣️
</div>

<div class="hero-title">
AI-Based Road Damage Detection System
</div>

<div class="hero-subtitle">

Smart City Infrastructure Monitoring using
Deep Learning and Computer Vision.

Detect potholes, cracks, and damaged
road surfaces automatically using CNN.

</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# ABOUT SECTION
# =========================================================

st.markdown(
    '<div class="section-title">📌 About the Project</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="info-card">

    <div style="text-align:center;font-size:60px;">
    🚧
    </div>

    <div class="card-title"
    style="color:#22C55E;">
    Why Road Monitoring is Important
    </div>

    <div class="card-text">

    Road damage can cause accidents,
    traffic congestion, vehicle damage,
    and delayed emergency response.

    Early road inspection helps
    governments reduce repair costs,
    improve transportation safety,
    and maintain infrastructure quality.

    Smart monitoring enables faster
    maintenance prioritization and
    improves public safety.

    </div>

    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown("""
    <div class="info-card">

    <div style="text-align:center;font-size:60px;">
    🧠
    </div>

    <div class="card-title"
    style="color:#3B82F6;">
    Role of CNN in Computer Vision
    </div>

    <div class="card-text">

    Convolutional Neural Networks (CNNs)
    automatically learn image features
    such as edges, textures, cracks,
    and pothole patterns.

    CNN models are highly effective
    for image classification and
    visual inspection tasks.

    They help automate detection
    processes with high accuracy
    and real-time analysis capability.

    </div>

    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown("""
    <div class="info-card">

    <div style="text-align:center;font-size:60px;">
    🏙️
    </div>

    <div class="card-title"
    style="color:#A855F7;">
    Practical Industry Applications
    </div>

    <div class="card-text">

    This system can support:

    • Smart city monitoring

    • Municipal road inspection

    • Highway maintenance automation

    • Infrastructure risk analysis

    • Autonomous vehicle safety

    • Maintenance planning systems

    </div>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.markdown(
    '<div class="section-title">📤 Predict Road Damage</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([1,1])


# =========================================================
# LEFT SIDE
# =========================================================

with col1:

    st.markdown("""
    <div class="upload-box">
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Road Image",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown("""
    Supported Formats:
    JPG, JPEG, PNG
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PREDICTION
# =========================================================

if uploaded_file is not None:

    img = Image.open(uploaded_file)

    resized_img = img.resize((128,128))

    img_array = image.img_to_array(
        resized_img
    )

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[
        predicted_index
    ]

    confidence = float(
        np.max(prediction) * 100
    )


    # =====================================================
    # SEVERITY
    # =====================================================

    if confidence > 85:

        severity = "HIGH"

        risk = "HIGH RISK"

        priority = "IMMEDIATE"

    elif confidence > 60:

        severity = "MEDIUM"

        risk = "MODERATE"

        priority = "SCHEDULED"

    else:

        severity = "LOW"

        risk = "LOW RISK"

        priority = "ROUTINE"


    # =====================================================
    # RIGHT SIDE
    # =====================================================

    with col2:

        st.image(
            img,
            use_container_width=True
        )


    # =====================================================
    # PREDICTION RESULTS
    # =====================================================

    st.markdown(
        '<div class="section-title">🧠 Prediction Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="prediction-box">

    <h3 style="color:#A7F3D0;">
    Prediction
    </h3>

    <h1 style="font-size:55px;color:white;">
    {predicted_class.upper()}
    </h1>

    <h3 style="margin-top:20px;color:#D1FAE5;">
    {confidence:.2f}% Confidence
    </h3>

    </div>
    """, unsafe_allow_html=True)


    # =====================================================
    # METRICS
    # =====================================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-box">

        <div class="metric-title">
        Severity Level
        </div>

        <div class="metric-value">
        ⚠️ {severity}
        </div>

        </div>
        """, unsafe_allow_html=True)


    with col2:

        st.markdown(f"""
        <div class="metric-box">

        <div class="metric-title">
        Risk Level
        </div>

        <div class="metric-value">
        🚨 {risk}
        </div>

        </div>
        """, unsafe_allow_html=True)


    with col3:

        st.markdown(f"""
        <div class="metric-box">

        <div class="metric-title">
        Maintenance Priority
        </div>

        <div class="metric-value">
        🛠️ {priority}
        </div>

        </div>
        """, unsafe_allow_html=True)


    # =====================================================
    # CHART
    # =====================================================

    st.markdown(
        '<div class="section-title">📊 Prediction Analytics</div>',
        unsafe_allow_html=True
    )

    probabilities = prediction[0]

    labels = list(class_names.values())

    fig, ax = plt.subplots(figsize=(8,5))

    ax.bar(
        labels,
        probabilities
    )

    ax.set_title(
        "Class Confidence Distribution"
    )

    ax.set_xlabel(
        "Classes"
    )

    ax.set_ylabel(
        "Confidence"
    )

    st.pyplot(fig)


    # =====================================================
    # RECOMMENDATION
    # =====================================================

    st.markdown(
        '<div class="section-title">🚨 Maintenance Recommendation</div>',
        unsafe_allow_html=True
    )

    if severity == "HIGH":

        st.error("""

Immediate maintenance recommended.

High-risk road condition detected.

Possible danger for:
- vehicles
- pedestrians
- public transport systems

Emergency repair actions are strongly advised.

""")

    elif severity == "MEDIUM":

        st.warning("""

Moderate road damage detected.

Scheduled maintenance and monitoring
are recommended to avoid future
infrastructure deterioration.

""")

    else:

        st.success("""

Low-risk road condition detected.

Routine inspection and preventive
maintenance are recommended.

""")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer-box">

<hr>

AI-Based Road Damage Detection System

Built using TensorFlow + CNN + Streamlit

</div>
""", unsafe_allow_html=True)