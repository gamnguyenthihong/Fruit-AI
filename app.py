import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==============================
# 1. CAU HINH
# ==============================

st.set_page_config(
    page_title="Fruit AI",
    page_icon="🍓",
    layout="wide"
)

loai_qua = ["Apple", "Banana", "Grape", "Mango", "Orange", "Strawberry"]

ten_tieng_viet = {
    "Apple": "Táo",
    "Banana": "Chuối",
    "Grape": "Nho",
    "Mango": "Xoài",
    "Orange": "Cam",
    "Strawberry": "Dâu tây"
}

nguong = 0.8

# ==============================
# 2. CSS GIAO DIEN
# ==============================

st.markdown("""
<style>
.stApp {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #e9f8ef, #f1f7ff);
    padding: 30px;
    border-radius: 22px;
    border: 1px solid #e1e9e4;
    margin-bottom: 25px;
}

.hero h1 {
    color: #183b32;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #53665f;
    font-size: 17px;
}

.result-box {
    background: white;
    padding: 25px;
    border-radius: 20px;
    border: 1px solid #e6eaf0;
}

.result-name {
    font-size: 32px;
    font-weight: bold;
    color: #1b7053;
}

.small-note {
    color: #718096;
    font-size: 14px;
}

.footer {
    text-align: center;
    color: #8995a5;
    padding-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# 3. TAI MO HINH
# ==============================

@st.cache_resource
def tai_mo_hinh():
    return tf.keras.models.load_model("CNN_Fruit_Classifier.keras")

model = tai_mo_hinh()

# ==============================
# 4. HEADER
# ==============================

st.markdown("""
<div class="hero">
    <h1>🍓 Fruit AI</h1>
    <p>
        Hệ thống nhận diện trái cây sử dụng
        mô hình Convolutional Neural Network (CNN).
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("### 🔍 Nhận diện trái cây")
st.write("Tải lên một hình ảnh để hệ thống phân tích và dự đoán.")

# ==============================
# 5. KHU VUC TAI ANH
# ==============================

anh_tai_len = st.file_uploader(
    "Chọn ảnh trái cây",
    type=["jpg", "jpeg", "png"],
    help="Hỗ trợ ảnh JPG, JPEG và PNG."
)

# ==============================
# 6. XU LY VA DU DOAN
# ==============================

if anh_tai_len is not None:

    anh_goc = Image.open(anh_tai_len).convert("RGB")

    cot1, cot2 = st.columns([1, 1])

    with cot1:

        st.markdown("### 🖼️ Ảnh đầu vào")
        st.image(anh_goc, use_container_width=True)

    # Xu ly anh
    anh = anh_goc.resize((100, 100))
    anh = np.array(anh, dtype=np.float32)
    anh = anh / 255.0
    anh = np.expand_dims(anh, axis=0)

    # Du doan
    du_doan = model.predict(anh, verbose=0)[0]

    vi_tri = np.argmax(du_doan)
    do_tin_cay = float(du_doan[vi_tri])

    ten_qua = loai_qua[vi_tri]
    ten_viet = ten_tieng_viet[ten_qua]

    with cot2:

        st.markdown("### 📊 Kết quả")

        if do_tin_cay < nguong:

            st.warning("Không đủ độ tin cậy để đưa ra kết luận.")

            st.markdown(
                f"**Dự đoán gần nhất:** {ten_viet}"
            )

            st.metric(
                "Độ tin cậy",
                f"{do_tin_cay * 100:.2f}%"
            )

        else:

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="small-note">Loại quả được nhận diện</div>
                    <div class="result-name">{ten_viet}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Độ tin cậy",
                f"{do_tin_cay * 100:.2f}%"
            )

        # ==============================
        # 7. XAC SUAT 6 LOP
        # ==============================

        st.markdown("### 📈 Xác suất từng loại quả")

        for i in range(len(loai_qua)):

            ten = ten_tieng_viet[loai_qua[i]]
            xac_suat = float(du_doan[i])

            st.write(
                f"{ten}: {xac_suat * 100:.2f}%"
            )

            st.progress(xac_suat)

# ==============================
# 8. FOOTER
# ==============================

st.markdown("""
<div class="footer">
    Fruit AI | CNN Fruit Classification
</div>
""", unsafe_allow_html=True)
