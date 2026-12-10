
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os


# ==========================================
# 1. CAU HINH GIAO DIEN
# ==========================================

st.set_page_config(
    page_title="Fruit AI",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

/* Nen trang */
.stApp {
    background: #f4f7fb;
}

/* An thanh dieu huong mac dinh */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Giam khoang trong */
.block-container {
    max-width: 1100px;
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

/* Tieu de */
.main-title {
    text-align: center;
    color: #173b57;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 3px;
}

.sub-title {
    text-align: center;
    color: #718096;
    font-size: 15px;
    margin-bottom: 22px;
}

/* Khung noi dung */
.main-card {
    background: white;
    border-radius: 20px;
    padding: 22px;
    border: 1px solid #e5edf5;
    box-shadow: 0 5px 22px rgba(30, 60, 90, 0.06);
}

/* Tieu de khu vuc */
.section-title {
    color: #234b68;
    font-size: 19px;
    font-weight: 750;
    margin-bottom: 12px;
}

/* Ket qua */
.result-card {
    background: #f0f7ff;
    border: 1px solid #d9eafa;
    border-radius: 15px;
    padding: 17px;
    margin-top: 10px;
}

.result-name {
    color: #174b75;
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
}

.result-label {
    color: #64748b;
    font-size: 13px;
}

/* Chan trang */
.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    margin-top: 18px;
}

/* Nut bam */
.stButton button {
    border-radius: 10px;
    height: 43px;
    font-weight: 650;
}

/* Hop tai anh */
[data-testid="stFileUploader"] {
    background: #f8fbff;
    border: 1px dashed #a8c6df;
    border-radius: 13px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. DUONG DAN FILE
# ==========================================

MODEL_PATH = "CNN_Fruit_Classifier.keras"
CONFIG_PATH = "fruit_ood_config.npz"


# ==========================================
# 3. TAI MO HINH VA CAU HINH
# ==========================================

@st.cache_resource
def load_system():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    config = np.load(
        CONFIG_PATH,
        allow_pickle=False
    )

    class_means = config["class_means"]
    inverse_covariance = config["inverse_covariance"]

    threshold_softmax = float(
        config["threshold_softmax"]
    )

    threshold_mahalanobis = float(
        config["threshold_mahalanobis"]
    )

    loai_qua = config["loai_qua"].tolist()

    # Lay dac trung tu Dense 128
    feature_model = tf.keras.Model(
        inputs=model.input,
        outputs=model.layers[-3].output
    )

    return (
        model,
        feature_model,
        class_means,
        inverse_covariance,
        threshold_softmax,
        threshold_mahalanobis,
        loai_qua
    )


# ==========================================
# 4. KIEM TRA FILE
# ==========================================

if not os.path.exists(MODEL_PATH):
    st.error("Khong tim thay file CNN_Fruit_Classifier.keras")
    st.stop()

if not os.path.exists(CONFIG_PATH):
    st.error("Khong tim thay file fruit_ood_config.npz")
    st.stop()


# Tai he thong
try:

    (
        model,
        feature_model,
        class_means,
        inverse_covariance,
        threshold_softmax,
        threshold_mahalanobis,
        loai_qua

    ) = load_system()

except Exception as e:

    st.error("Khong the tai he thong: " + str(e))
    st.stop()


# ==========================================
# 5. HAM MAHALANOBIS
# ==========================================

def tinh_mahalanobis(features):

    distances = []

    for i in range(len(loai_qua)):

        diff = features - class_means[i]

        distance = np.einsum(
            "nd,de,ne->n",
            diff,
            inverse_covariance,
            diff
        )

        distances.append(distance)

    return np.array(distances).T


# ==========================================
# 6. HAM NHAN DIEN
# ==========================================

def nhan_dien_qua(image):

    # Resize anh
    image_resize = image.resize((100, 100))

    # Chuyen thanh mang so
    image_array = np.array(
        image_resize,
        dtype=np.float32
    )

    # Them chieu batch
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # CNN du doan
    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = np.argmax(probabilities)

    confidence = float(
        np.max(probabilities)
    )

    ten_qua_du_doan = loai_qua[predicted_index]

    # Trich xuat dac trung
    features = feature_model.predict(
        image_array,
        verbose=0
    )

    # Tinh Mahalanobis
    distances = tinh_mahalanobis(features)[0]

    min_distance = float(
        np.min(distances)
    )

    nearest_class = int(
        np.argmin(distances)
    )

    # Kiem tra dieu kien OSR + OOD
    if (
        confidence >= threshold_softmax
        and min_distance <= threshold_mahalanobis
        and nearest_class == predicted_index
    ):

        ket_qua = ten_qua_du_doan
        trang_thai = "Chap nhan"

    else:

        ket_qua = "Khong thuoc 6 nhom da nhan dien"
        trang_thai = "Tu choi"

    return {
        "ten_qua": ten_qua_du_doan,
        "ket_qua": ket_qua,
        "confidence": confidence,
        "distance": min_distance,
        "trang_thai": trang_thai,
        "probabilities": probabilities
    }


# ==========================================
# 7. PHAN DAU GIAO DIEN
# ==========================================

st.markdown(
    '<div class="main-title">🍓 Fruit AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Hệ thống nhận diện trái cây thông minh '
    'bằng CNN kết hợp OSR + OOD Detection'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 8. KHUNG NHAN DIEN CHINH
# ==========================================

with st.container(border=True):

    col_left, col_right = st.columns(
        [1, 1.15],
        gap="large"
    )

    # --------------------------------------
    # COT TRAI: TAI ANH
    # --------------------------------------

    with col_left:

        st.markdown(
            '<div class="section-title">📷 Hình ảnh đầu vào</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Tải ảnh trái cây lên",
            type=["jpg", "jpeg", "png"],
            help="Chọn ảnh JPG, JPEG hoặc PNG."
        )

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption="Ảnh đã tải lên",
                use_container_width=True
            )

        else:

            st.info(
                "Hãy tải một hình ảnh lên để bắt đầu nhận diện."
            )

            st.markdown("""
            **Định dạng hỗ trợ:** JPG, JPEG, PNG

            **Kích thước xử lý:** 100 × 100 pixel

            **Số nhóm nhận diện:** 6 loại quả
            """)

    # --------------------------------------
    # COT PHAI: KET QUA
    # --------------------------------------

    with col_right:

        st.markdown(
            '<div class="section-title">🔍 Kết quả nhận diện</div>',
            unsafe_allow_html=True
        )

        if uploaded_file is None:

            st.info(
                "Kết quả nhận diện sẽ xuất hiện tại đây."
            )

        else:

            with st.spinner("Đang phân tích hình ảnh..."):

                ket_qua = nhan_dien_qua(image)

            # Ket qua cuoi cung
            if ket_qua["trang_thai"] == "Chap nhan":

                st.success("✓ Hình ảnh được chấp nhận")

            else:

                st.error("✕ Hình ảnh bị từ chối")

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-label">'
                'KẾT QUẢ CUỐI CÙNG'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-name">'
                + ket_qua["ket_qua"]
                + '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

            st.write("")

            # Thong tin CNN
            st.markdown("**Thông tin dự đoán của CNN**")

            st.write(
                "Loại quả CNN dự đoán:",
                "**" + ket_qua["ten_qua"] + "**"
            )

            st.write(
                "Độ tin cậy:",
                "**"
                + str(round(
                    ket_qua["confidence"] * 100, 2
                ))
                + "%**"
            )

            st.progress(
                float(ket_qua["confidence"])
            )

            # Thong tin OOD
            st.markdown("**Thông tin kiểm tra OOD**")

            st.write(
                "Mahalanobis Distance:",
                "**" + str(round(
                    ket_qua["distance"], 4
                )) + "**"
            )

            st.write(
                "Ngưỡng Mahalanobis:",
                "**" + str(round(
                    threshold_mahalanobis, 4
                )) + "**"
            )

            if ket_qua["trang_thai"] == "Chap nhan":

                st.caption(
                    "Ảnh vượt qua các điều kiện kiểm tra."
                )

            else:

                st.caption(
                    "Ảnh không đáp ứng đầy đủ điều kiện "
                    "nhận diện của hệ thống."
                )


# ==========================================
# 9. CHI TIET XAC SUAT 6 LOP
# ==========================================

if uploaded_file is not None:

    with st.expander("Xem xác suất dự đoán của 6 loại quả"):

        probabilities = ket_qua["probabilities"]

        for i, ten in enumerate(loai_qua):

            probability = float(probabilities[i])

            col_name, col_percent = st.columns([3, 1])

            with col_name:
                st.write(ten.capitalize())

            with col_percent:
                st.write(
                    str(round(probability * 100, 2)) + "%"
                )

            st.progress(probability)


# ==========================================
# 10. CHAN TRANG
# ==========================================

st.markdown("""
<div class="footer">
    FRUIT AI • CNN + OPEN-SET RECOGNITION + OOD DETECTION
    <br>
    Hệ thống hỗ trợ nhận diện 6 loại trái cây
</div>
""", unsafe_allow_html=True)
