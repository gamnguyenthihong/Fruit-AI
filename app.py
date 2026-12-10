
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# 1. CAU HINH
# ==========================================

st.set_page_config(
    page_title="Fruit AI - Smart Recognition",
    page_icon="🍓",
    layout="wide"
)

loai_qua = [
    "Apple", "Banana", "Grape",
    "Mango", "Orange", "Strawberry"
]

ten_tieng_viet = {
    "Apple": "Táo",
    "Banana": "Chuối",
    "Grape": "Nho",
    "Mango": "Xoài",
    "Orange": "Cam",
    "Strawberry": "Dâu tây"
}

bieu_tuong = {
    "Apple": "🍎",
    "Banana": "🍌",
    "Grape": "🍇",
    "Mango": "🥭",
    "Orange": "🍊",
    "Strawberry": "🍓"
}

nguong = 0.8

# ==========================================
# 2. CSS GIAO DIEN
# ==========================================

st.markdown("""
<style>

/* Tong the */
.stApp {
    background: #F6F9F6;
    color: #24372D;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* An menu mac dinh */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent;
}

/* Header */
.top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 15px 25px;
    background: white;
    border: 1px solid #E6EEE7;
    border-radius: 16px;
    margin-bottom: 28px;
}

.logo {
    font-size: 25px;
    font-weight: 800;
    color: #247A50;
}

.logo span {
    color: #E99B45;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #DFF3E5, #F2F8E9);
    padding: 40px;
    border-radius: 25px;
    margin-bottom: 30px;
    border: 1px solid #DCEBDD;
}

.hero-tag {
    display: inline-block;
    background: white;
    color: #247A50;
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: bold;
}

.hero h1 {
    font-size: 42px;
    color: #174C35;
    margin-top: 18px;
    margin-bottom: 10px;
}

.hero p {
    color: #64766B;
    font-size: 17px;
    line-height: 1.7;
}

/* Section title */
.section-title {
    font-size: 24px;
    font-weight: 750;
    color: #244B36;
    margin-top: 20px;
    margin-bottom: 8px;
}

.section-desc {
    color: #849187;
    font-size: 14px;
    margin-bottom: 20px;
}

/* Card */
.card {
    background: white;
    border: 1px solid #E5ECE6;
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 5px 20px rgba(35, 80, 50, 0.04);
}

.card-title {
    font-size: 18px;
    font-weight: bold;
    color: #315C43;
    margin-bottom: 15px;
}

/* Result */
.result-card {
    background: linear-gradient(135deg, #E8F7EC, #F7FCF7);
    border: 1px solid #CFE9D5;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}

.result-icon {
    font-size: 45px;
}

.result-name {
    color: #247A50;
    font-size: 35px;
    font-weight: 800;
    margin-top: 10px;
}

.result-label {
    color: #718477;
    font-size: 13px;
}

/* Confidence */
.confidence {
    background: white;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #E7EEE8;
    margin-top: 15px;
}

.confidence-value {
    color: #247A50;
    font-size: 27px;
    font-weight: bold;
}

/* Metric */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5ECE6;
    padding: 15px;
    border-radius: 15px;
}

/* Progress */
div[data-testid="stProgressBar"] > div {
    background-color: #E9F0EA;
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #43A66C, #83C98C);
    border-radius: 20px;
}

/* Upload */
div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #B8D8BF;
    border-radius: 18px;
    padding: 20px;
}

/* Footer */
.footer {
    text-align: center;
    padding: 30px;
    color: #8B998F;
    font-size: 13px;
    border-top: 1px solid #E6ECE7;
    margin-top: 50px;
}

.footer strong {
    color: #368458;
}

/* Responsive */
@media(max-width: 768px) {
    .hero {
        padding: 25px;
    }

    .hero h1 {
        font-size: 30px;
    }

    .result-name {
        font-size: 28px;
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. TAI MO HINH
# ==========================================

@st.cache_resource
def tai_mo_hinh():
    return tf.keras.models.load_model(
        "CNN_Fruit_Classifier.keras"
    )

model = tai_mo_hinh()

# ==========================================
# 4. HEADER
# ==========================================

st.markdown("""
<div class="top-header">
    <div class="logo">🍓 Fruit<span>AI</span></div>
    <div style="color:#718477;font-size:14px;">
        SMART FRUIT RECOGNITION
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 5. HERO
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ ARTIFICIAL INTELLIGENCE</div>
    <h1>Nhận diện trái cây thông minh</h1>
    <p>
        Khám phá công nghệ trí tuệ nhân tạo trong nhận diện
        trái cây. Chỉ cần tải lên một hình ảnh, Fruit AI sẽ
        phân tích và xác định loại quả bằng mô hình CNN.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. UPLOAD ANH
# ==========================================

st.markdown("""
<div class="section-title">🔍 Nhận diện trái cây</div>
<div class="section-desc">
    Tải lên hình ảnh để bắt đầu quá trình phân tích.
</div>
""", unsafe_allow_html=True)

anh_tai_len = st.file_uploader(
    "📤 Chọn hình ảnh trái cây",
    type=["jpg", "jpeg", "png"],
    help="Hỗ trợ định dạng JPG, JPEG và PNG."
)

if anh_tai_len is not None:

    anh_goc = Image.open(anh_tai_len).convert("RGB")

    # ======================================
    # 7. TIEN XU LY ANH
    # ======================================

    anh = anh_goc.resize((100, 100))
    anh = np.array(anh, dtype=np.float32)
    anh = anh / 255.0
    anh = np.expand_dims(anh, axis=0)

    # ======================================
    # 8. DU DOAN
    # ======================================

    du_doan = model.predict(anh, verbose=0)[0]

    vi_tri = np.argmax(du_doan)
    do_tin_cay = float(du_doan[vi_tri])

    ten_qua = loai_qua[vi_tri]
    ten_viet = ten_tieng_viet[ten_qua]
    icon = bieu_tuong[ten_qua]

    st.markdown("---")

    # ======================================
    # 9. HIEN THI ANH VA KET QUA
    # ======================================

    cot1, cot2 = st.columns([1, 1], gap="large")

    with cot1:

        st.markdown("""
        <div class="card-title">🖼️ Hình ảnh đầu vào</div>
        """, unsafe_allow_html=True)

        st.image(
            anh_goc,
            use_container_width=True
        )

        st.caption("Hình ảnh được tải lên để phân tích.")

    with cot2:

        st.markdown("""
        <div class="card-title">✨ Kết quả nhận diện</div>
        """, unsafe_allow_html=True)

        if do_tin_cay >= nguong:

            st.markdown(f"""
            <div class="result-card">
                <div class="result-icon">{icon}</div>
                <div class="result-label">
                    LOẠI TRÁI CÂY ĐƯỢC NHẬN DIỆN
                </div>
                <div class="result-name">{ten_viet}</div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.warning(
                "Độ tin cậy chưa đạt ngưỡng để đưa ra kết luận."
            )

            st.markdown(f"""
            <div class="result-card">
                <div class="result-icon">{icon}</div>
                <div class="result-label">
                    DỰ ĐOÁN CÓ XÁC SUẤT CAO NHẤT
                </div>
                <div class="result-name">{ten_viet}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="confidence">
            <div class="result-label">ĐỘ TIN CẬY CỦA MÔ HÌNH</div>
            <div class="confidence-value">
                {do_tin_cay * 100:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ======================================
    # 10. XAC SUAT CAC LOP
    # ======================================

    st.markdown("---")

    st.markdown("""
    <div class="section-title">
        📊 Phân tích xác suất
    </div>
    <div class="section-desc">
        So sánh khả năng dự đoán của mô hình trên 6 loại trái cây.
    </div>
    """, unsafe_allow_html=True)

    cot3, cot4 = st.columns([1, 1])

    with cot3:

        for i in range(len(loai_qua)):

            ten = ten_tieng_viet[loai_qua[i]]
            xac_suat = float(du_doan[i])

            st.write(
                f"**{bieu_tuong[loai_qua[i]]} {ten}**"
            )

            st.progress(xac_suat)

            st.caption(
                f"Xác suất: {xac_suat * 100:.2f}%"
            )

    with cot4:

        st.markdown("""
        <div class="card">
            <div class="card-title">🤖 Thông tin mô hình</div>
            <p>Kiến trúc: <strong>CNN</strong></p>
            <p>Số lớp phân loại: <strong>6</strong></p>
            <p>Đầu vào: <strong>100 × 100 pixels</strong></p>
            <p>Phương pháp: <strong>Image Classification</strong></p>
            <p>Ngưỡng tin cậy: <strong>80%</strong></p>
        </div>
        """, unsafe_allow_html=True)

else:

    st.markdown("""
    <div class="card" style="text-align:center;padding:40px;">
        <div style="font-size:55px;">🍎 🍌 🍇</div>
        <h3 style="color:#315C43;">
            Sẵn sàng nhận diện trái cây?
        </h3>
        <p style="color:#849187;">
            Hãy tải lên hình ảnh để Fruit AI bắt đầu phân tích.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <strong>🍓 Fruit AI</strong><br>
    Smart Fruit Recognition System<br>
    Powered by Convolutional Neural Network (CNN)
</div>
""", unsafe_allow_html=True)
