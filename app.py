import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Shape & Contour Analyzer",
    page_icon="🔷",
    layout="wide"
)

# ---------------- DARK THEME ----------------
st.markdown("""
<style>
.main {
    background-color: #000000;
}
section[data-testid="stSidebar"] {
    background-color: #111111;
}
h1, h2, h3 {
    color: #00ffff;
}
p, label, div, span {
    color: #e6e6e6;
}
.metric-box {
    background-color: #121212;
    padding: 20px;
    border-radius: 14px;
    border-left: 6px solid #00ffcc;
    box-shadow: 0 0 12px rgba(0,255,204,0.3);
    text-align: center;
}
.metric-title {
    font-size: 14px;
    color: #00ccff;
}
.metric-value {
    font-size: 32px;
    font-weight: bold;
    color: #00ffcc;
}
thead tr th {
    background-color: #111111 !important;
    color: #00ffff !important;
}
button {
    background-color: #00ffcc !important;
    color: black !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("## 🔷 Shape & Contour Analyzer")
st.markdown(
    "<p>Detect geometric shapes using contour-based feature extraction</p>",
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## ⚙️ Control Panel")
min_area = st.sidebar.slider("Minimum Area Threshold", 100, 5000, 500)
st.sidebar.info("📌 Use high-contrast images for best results")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📤 Upload an Image (PNG / JPG)",
    type=["png", "jpg", "jpeg"]
)

# ---------------- MAIN LOGIC ----------------
if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Preprocessing
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blur, 127, 255, cv2.THRESH_BINARY_INV
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output = img_bgr.copy()
    data = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
        sides = len(approx)

        # -------- SHAPE CLASSIFICATION --------
        if sides == 3:
            shape = "Triangle"

        elif sides == 4:
            x, y, w, h = cv2.boundingRect(approx)
            ar = w / float(h)
            shape = "Square" if 0.95 <= ar <= 1.05 else "Rectangle"

        elif sides == 5:
            shape = "Pentagon"

        elif sides == 6:
            shape = "Hexagon"

        else:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            shape = "Circle" if circularity > 0.75 else "Irregular Shape"

        # Draw contour & label
        cv2.drawContours(output, [cnt], -1, (0, 255, 204), 3)
        cv2.putText(
            output,
            shape,
            tuple(approx[0][0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2
        )

        data.append({
            "Shape": shape,
            "Area": int(area),
            "Perimeter": int(perimeter)
        })

    # ---------------- METRICS ----------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">Total Objects</div>
            <div class="metric-value">{len(data)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">Unique Shapes</div>
            <div class="metric-value">{len(set(d['Shape'] for d in data))}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-title">Detection Status</div>
            <div class="metric-value">✔</div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- IMAGES ----------------
    st.markdown("### 🖼️ Detection Results")
    colA, colB = st.columns(2)

    with colA:
        st.image(image, caption="Original Image", use_container_width=True)

    with colB:
        st.image(
            cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
            caption="Detected Shapes",
            use_container_width=True
        )

    # ---------------- TABLE & CHART ----------------
    if data:
        df = pd.DataFrame(data)

        st.markdown("### 📋 Shape Details")
        st.dataframe(df, use_container_width=True)

        st.markdown("### 📊 Shape Distribution")
        st.bar_chart(df["Shape"].value_counts())

else:
    st.info("👆 Upload an image to begin analysis")
