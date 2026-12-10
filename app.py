
import os
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image


# =====================================================
# 1. CAU HINH
# =====================================================

st.set_page_config(
    page_title="Fruit AI",
    page_icon="🍎",
    layout="wide"
)

MODEL_PATH = "CNN_Fruit_Classifier.keras"
CONFIG_PATH = "fruit_ood_config.npz"

LOAI_QUA = [
    "apple",
    "banana",
    "grape",
    "mango",
    "orange",
    "strawberry"
]


# =====================================================
# 2. GIAO DIEN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8f5;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 850;
    color: #176b45;
}

.sub-title {
    text-align: center;
    color: #718078;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #176b45;
    margin-bottom: 15px;
}

.result-card {
    background: white;
    border: 1px solid #dce9df;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    margin-top: 15px;
}

.result-name {
    font-size: 30px;
    font-weight: 850;
    color: #176b45;
}

.result-small {
    color: #718078;
    font-size: 14px;
    margin-top: 8px;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #9dbca7;
    border-radius: 14px;
    padding: 18px;
}

.stButton > button {
    width: 100%;
    height: 48px;
    background: #198754;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 750;
}

.stButton > button:hover {
    background: #146c43;
    color: white;
}

.footer {
    text-align: center;
    color: #89958d;
    font-size: 13px;
    padding: 30px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. TAI MO HINH CNN VA OOD
# =====================================================

@st.cache_resource
def tai_he_thong():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Khong tim thay CNN_Fruit_Classifier.keras"
        )

    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            "Khong tim thay fruit_ood_config.npz"
        )

    # Tai CNN
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Khoi tao CNN
    anh_mau = np.zeros(
        (1, 100, 100, 3),
        dtype=np.float32
    )

    model.predict(anh_mau, verbose=0)

    # Tao feature_model GIONG CELL 47
    feature_model = tf.keras.Sequential(
        model.layers[:-2]
    )

    # Tai cau hinh OOD
    config = np.load(CONFIG_PATH)

    class_means = config["class_means"]

    inverse_covariance = config["inverse_covariance"]

    threshold_softmax = float(
        config["threshold_softmax"]
    )

    threshold_mahalanobis = float(
        config["threshold_mahalanobis"]
    )

    loai_qua = config["loai_qua"].tolist()

    # Kiem tra tinh tuong thich
    if loai_qua != LOAI_QUA:
        raise ValueError(
            "Thu tu loai qua trong file OOD khong khop."
        )

    # Kiem tra feature_model
    features_mau = feature_model.predict(
        anh_mau,
        verbose=0
    )

    if features_mau.shape[1:] != class_means.shape[1:]:
        raise ValueError(
            "Kich thuoc dac trung khong khop voi class_means."
        )

    if inverse_covariance.shape != (
        class_means.shape[1],
        class_means.shape[1]
    ):
        raise ValueError(
            "Kich thuoc inverse_covariance khong hop le."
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


# =====================================================
# 4. TINH MAHALANOBIS DISTANCE
# GIONG CELL 51
# =====================================================

def tinh_mahalanobis(
    features,
    class_means,
    inverse_covariance
):

    so_lop = len(class_means)

    distances = []

    for i in range(so_lop):

        diff = features - class_means[i]

        distance = np.einsum(
            "nd,de,ne->n",
            diff,
            inverse_covariance,
            diff
        )

        distances.append(distance)

    distances = np.array(distances).T

    return distances


# =====================================================
# 5. HAM NHAN DIEN OSR + OOD
# GIONG CELL 55
# =====================================================

def nhan_dien_qua(
    image,
    model,
    feature_model,
    class_means,
    inverse_covariance,
    threshold_softmax,
    threshold_mahalanobis,
    loai_qua
):

    # DOC VA CHUAN BI ANH
    image = image.convert("RGB")

    image = image.resize((100, 100))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # KHONG CHIA 255
    # GIONG NOTEBOOK

    # BUOC 1: CNN
    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        np.max(probabilities)
    )

    predicted_class = loai_qua[predicted_index]

    # BUOC 2: FEATURE EXTRACTION
    features = feature_model.predict(
        image_array,
        verbose=0
    )
    print("===== KIEM TRA DAC TRUNG =====")

    print("Feature shape:", features.shape)

    print("Feature min:", np.min(features))
    print("Feature max:", np.max(features))

    print("Feature mean:", np.mean(features))
    print("Feature norm:", np.linalg.norm(features))

    print("Class means min:", np.min(class_means))
    print("Class means max:", np.max(class_means))

    print("Class means norm:", np.linalg.norm(class_means))

    print("==============================")

    # BUOC 3: MAHALANOBIS
    distances = tinh_mahalanobis(
        features,
        class_means,
        inverse_covariance
    )[0]

    min_distance = float(
        np.min(distances)
    )

    nearest_class = int(
        np.argmin(distances)
    )

    nearest_class_name = loai_qua[nearest_class]

    # BUOC 4: KIEM TRA 3 DIEU KIEN
    softmax_ok = (
        confidence >= threshold_softmax
    )

    mahalanobis_ok = (
        min_distance <= threshold_mahalanobis
    )

    class_match_ok = (
        nearest_class == predicted_index
    )

    # GIU NGUYEN DIEU KIEN CELL 55
    if (
        confidence >= threshold_softmax
        and min_distance <= threshold_mahalanobis
        and nearest_class == predicted_index
    ):

        ket_qua = predicted_class
        trang_thai = "Chấp nhận"

    else:

        ket_qua = "Không thuộc 6 nhóm đã nhận diện"
        trang_thai = "Từ chối"

    return {
        "ket_qua": ket_qua,
        "trang_thai": trang_thai,
        "du_doan_cnn": predicted_class,
        "nearest_class": nearest_class_name,
        "confidence": confidence,
        "min_distance": min_distance,
        "distances": distances,
        "probabilities": probabilities,
        "softmax_ok": softmax_ok,
        "mahalanobis_ok": mahalanobis_ok,
        "class_match_ok": class_match_ok
    }


# =====================================================
# 6. TIEU DE
# =====================================================

st.markdown(
    '<div class="main-title">🍎 FRUIT AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'HỆ THỐNG NHẬN DIỆN VÀ KIỂM TRA TRÁI CÂY'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 7. KHOI DONG HE THONG
# =====================================================

try:

    (
        model,
        feature_model,
        class_means,
        inverse_covariance,
        threshold_softmax,
        threshold_mahalanobis,
        loai_qua
    ) = tai_he_thong()

    st.success("Hệ thống AI đã sẵn sàng!")

except Exception as e:

    st.error(f"Không thể tải hệ thống: {e}")

    st.stop()


# =====================================================
# 8. TAI ANH
# =====================================================

st.markdown(
    '<div class="section-title">📷 TẢI ẢNH TRÁI CÂY</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Chọn ảnh từ máy tính",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)


# =====================================================
# 9. PHAN TICH ANH
# =====================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            '<div class="section-title">🖼️ ẢNH ĐẦU VÀO</div>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            use_container_width=True
        )

        st.caption(
            f"Kích thước ảnh: {image.width} × {image.height}"
        )

    with col2:

        st.markdown(
            '<div class="section-title">🔍 KẾT QUẢ PHÂN TÍCH</div>',
            unsafe_allow_html=True
        )

        if st.button("PHÂN TÍCH ẢNH"):

            with st.spinner("Đang phân tích hình ảnh..."):

                try:

                    result = nhan_dien_qua(
                        image,
                        model,
                        feature_model,
                        class_means,
                        inverse_covariance,
                        threshold_softmax,
                        threshold_mahalanobis,
                        loai_qua
                    )

                    st.session_state["result"] = result

                except Exception as e:

                    st.error(
                        f"Lỗi xử lý ảnh: {e}"
                    )

        if "result" in st.session_state:

            result = st.session_state["result"]

            if result["trang_thai"] == "Chấp nhận":

                st.success("✓ ẢNH ĐƯỢC CHẤP NHẬN")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-name">
                            🍎 {result["ket_qua"].upper()}
                        </div>
                        <div class="result-small">
                            Kết quả nhận diện cuối cùng
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.warning("⚠ ẢNH BỊ TỪ CHỐI")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-name"
                             style="color:#d97706; font-size:23px;">
                            {result["ket_qua"]}
                        </div>
                        <div class="result-small">
                            Ảnh chưa đáp ứng đầy đủ điều kiện OSR + OOD
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# =====================================================
# 10. CHI TIET KIEM TRA
# =====================================================

if "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 CÁC CHỈ SỐ PHÂN TÍCH</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Độ tin cậy CNN",
            f'{result["confidence"] * 100:.2f}%'
        )

    with c2:

        st.metric(
            "Mahalanobis Distance",
            f'{result["min_distance"]:.4f}'
        )

    with c3:

        st.metric(
            "Ngưỡng Mahalanobis",
            f'{threshold_mahalanobis:.4f}'
        )

    st.markdown(
        '<div class="section-title">🧠 KIỂM TRA OSR + OOD</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        if result["softmax_ok"]:
            st.success("✓ Softmax đạt")
        else:
            st.error("✗ Softmax không đạt")

    with c2:

        if result["mahalanobis_ok"]:
            st.success("✓ Mahalanobis đạt")
        else:
            st.error("✗ Mahalanobis không đạt")

    with c3:

        if result["class_match_ok"]:
            st.success("✓ Lớp gần nhất trùng CNN")
        else:
            st.error("✗ Lớp gần nhất khác CNN")

    # CHI TIET CHAN DOAN

    with st.expander("Xem thông tin chẩn đoán"):

        st.write("**CNN dự đoán:**", result["du_doan_cnn"])

        st.write(
            "**Lớp gần nhất Mahalanobis:**",
            result["nearest_class"]
        )

        st.write(
            "**Ngưỡng Softmax:**",
            threshold_softmax
        )

        st.write(
            "**Confidence:**",
            result["confidence"]
        )

        st.write(
            "**Mahalanobis Distance:**",
            result["min_distance"]
        )

        st.write(
            "**Ngưỡng Mahalanobis:**",
            threshold_mahalanobis
        )

        st.write("**Khoảng cách tới từng lớp:**")

        for i, fruit in enumerate(loai_qua):

            st.write(
                f"{fruit}: {float(result['distances'][i]):.6f}"
            )

    # XAC SUAT CNN

    st.divider()

    st.markdown(
        '<div class="section-title">📈 XÁC SUẤT CNN</div>',
        unsafe_allow_html=True
    )

    for i, fruit in enumerate(loai_qua):

        probability = float(
            result["probabilities"][i]
        )

        st.write(
            f"**{fruit.capitalize()}** — "
            f"{probability * 100:.2f}%"
        )

        st.progress(probability)


# =====================================================
# 11. THONG TIN HE THONG
# =====================================================

st.divider()

with st.expander("ℹ️ Giới thiệu hệ thống"):

    st.markdown("""
    **Fruit AI gồm hai thành phần:**

    1. CNN: Nhận diện 6 loại trái cây.
    2. OSR + OOD: Kiểm tra ảnh có thuộc phạm vi 6 nhóm đã học hay không.

    **Các phương pháp sử dụng:**

    - Softmax Confidence.
    - Feature Extraction.
    - Mahalanobis Distance.
    - Open Set Recognition (OSR).
    - Out-of-Distribution Detection (OOD).
    """)

st.markdown(
    """
    <div class="footer">
        FRUIT AI | CNN + OSR + OOD
        <br>
        Ứng dụng nhận diện trái cây bằng trí tuệ nhân tạo
    </div>
    """,
    unsafe_allow_html=True
)
