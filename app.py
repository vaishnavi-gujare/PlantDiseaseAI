
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image, ImageOps

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1712;
    color: #f1f5f2;
}

[data-testid="stSidebar"] {
    background-color: #12241b;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #65d99a;
}

.subtitle {
    color: #a8bdb0;
    font-size: 16px;
}

.result-card {
    background: #162b20;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #315c43;
    margin-bottom: 15px;
}

.section-title {
    color: #72dfa1;
    font-size: 23px;
    font-weight: 700;
}

.small-text {
    color: #b8c9bf;
}

div.stButton > button {
    background-color: #24a35a;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #188447;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD MODEL AND CLASS NAMES
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "best_plant_disease_model.keras"
    )

@st.cache_data
def load_classes():
    with open("class_names.json", "r") as file:
        return json.load(file)

try:
    model = load_model()
    class_names = load_classes()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ==========================================
# 4. DISEASE INFORMATION DATABASE
# ==========================================

disease_info = {

    "Pepper__bell___Bacterial_spot": {
        "status": "Disease",
        "name": "Bacterial Spot - Pepper",
        "description": "A bacterial disease affecting pepper leaves and fruits. It can cause leaf damage and reduce plant health.",
        "symptoms": [
            "Small water-soaked spots on leaves.",
            "Dark brown or black lesions.",
            "Yellowing around infected areas.",
            "Leaf dropping in severe cases."
        ],
        "treatment": [
            "Remove heavily infected leaves.",
            "Avoid overhead watering.",
            "Maintain proper spacing and air circulation.",
            "Use disease-free seeds and transplants.",
            "Consult local agricultural experts about approved copper-based products."
        ]
    },

    "Pepper__bell___healthy": {
        "status": "Healthy",
        "name": "Healthy Pepper Plant",
        "description": "The uploaded pepper leaf is classified as healthy by the AI model.",
        "symptoms": [
            "No obvious disease symptoms detected.",
            "Leaves generally maintain normal green colour.",
            "No prominent visible lesions."
        ],
        "treatment": [
            "Continue regular watering.",
            "Provide adequate sunlight.",
            "Maintain balanced nutrition.",
            "Inspect leaves regularly for early disease symptoms."
        ]
    },

    "Potato___Early_blight": {
        "status": "Disease",
        "name": "Early Blight - Potato",
        "description": "A fungal disease commonly associated with Alternaria solani. It usually affects older potato leaves first.",
        "symptoms": [
            "Brown circular spots on leaves.",
            "Concentric rings resembling a target.",
            "Yellowing around spots.",
            "Premature leaf drying."
        ],
        "treatment": [
            "Remove infected plant debris.",
            "Avoid prolonged leaf wetness.",
            "Rotate crops with non-host plants.",
            "Use healthy seed potatoes.",
            "Seek local advice about approved fungicides."
        ]
    },

    "Potato___Late_blight": {
        "status": "Disease",
        "name": "Late Blight - Potato",
        "description": "A destructive disease caused by Phytophthora infestans. It can spread rapidly under cool and humid conditions.",
        "symptoms": [
            "Irregular dark brown leaf lesions.",
            "Water-soaked patches.",
            "White fungal-like growth under leaves in humid conditions.",
            "Rapid leaf and stem damage."
        ],
        "treatment": [
            "Remove and safely dispose of infected plant material.",
            "Avoid overhead irrigation.",
            "Improve field ventilation.",
            "Monitor plants frequently during humid weather.",
            "Consult an agricultural expert about locally approved late blight management."
        ]
    },

    "Potato___healthy": {
        "status": "Healthy",
        "name": "Healthy Potato Plant",
        "description": "The AI model classifies the uploaded potato leaf as healthy.",
        "symptoms": [
            "No obvious disease spots detected.",
            "Generally normal leaf appearance.",
            "No prominent visible lesions."
        ],
        "treatment": [
            "Maintain proper irrigation.",
            "Use balanced fertilizers.",
            "Remove weeds around the crop.",
            "Inspect plants regularly."
        ]
    },

    "Tomato_Bacterial_spot": {
        "status": "Disease",
        "name": "Bacterial Spot - Tomato",
        "description": "A bacterial disease that can affect tomato leaves, stems and fruits.",
        "symptoms": [
            "Small dark spots on leaves.",
            "Yellowing around lesions.",
            "Leaf damage and premature dropping.",
            "Raised or rough spots on fruits."
        ],
        "treatment": [
            "Remove severely infected plant material.",
            "Avoid handling wet plants.",
            "Use disease-free seeds and transplants.",
            "Avoid overhead irrigation.",
            "Consult experts about approved disease management products."
        ]
    },

    "Tomato_Early_blight": {
        "status": "Disease",
        "name": "Early Blight - Tomato",
        "description": "A fungal disease caused by Alternaria solani that commonly affects older tomato leaves.",
        "symptoms": [
            "Dark brown circular leaf spots.",
            "Concentric ring patterns.",
            "Yellow areas around spots.",
            "Lower leaves may dry and fall."
        ],
        "treatment": [
            "Remove affected lower leaves.",
            "Avoid watering foliage.",
            "Use crop rotation.",
            "Maintain good spacing.",
            "Use approved fungicides only as locally recommended."
        ]
    },

    "Tomato_Late_blight": {
        "status": "Disease",
        "name": "Late Blight - Tomato",
        "description": "A serious disease caused by Phytophthora infestans that can spread quickly in cool, wet weather.",
        "symptoms": [
            "Large irregular dark leaf patches.",
            "Water-soaked lesions.",
            "White growth under leaves during humid conditions.",
            "Rapid plant deterioration."
        ],
        "treatment": [
            "Remove infected plant parts.",
            "Avoid overhead watering.",
            "Keep plants properly spaced.",
            "Monitor during cool and wet conditions.",
            "Consult an agricultural expert for appropriate management."
        ]
    },

    "Tomato_Leaf_Mold": {
        "status": "Disease",
        "name": "Leaf Mold - Tomato",
        "description": "A fungal disease caused by Passalora fulva, commonly favoured by high humidity.",
        "symptoms": [
            "Pale green or yellow patches on upper leaf surfaces.",
            "Olive-green or grey fuzzy growth underneath leaves.",
            "Leaves may curl and dry.",
            "Reduced plant vigour."
        ],
        "treatment": [
            "Improve ventilation.",
            "Reduce excessive humidity.",
            "Avoid wetting leaves.",
            "Remove affected leaves carefully.",
            "Use locally approved fungicide guidance if needed."
        ]
    },

    "Tomato_Septoria_leaf_spot": {
        "status": "Disease",
        "name": "Septoria Leaf Spot - Tomato",
        "description": "A fungal disease caused by Septoria lycopersici, often starting on older lower leaves.",
        "symptoms": [
            "Small circular spots.",
            "Dark margins around spots.",
            "Light grey or tan centres.",
            "Yellowing and leaf drop."
        ],
        "treatment": [
            "Remove infected lower leaves.",
            "Avoid overhead irrigation.",
            "Clear crop debris.",
            "Use crop rotation.",
            "Seek advice about approved fungicides."
        ]
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "status": "Pest",
        "name": "Two-Spotted Spider Mites - Tomato",
        "description": "Tiny plant-feeding mites that damage leaves by sucking out their contents.",
        "symptoms": [
            "Tiny pale dots on leaves.",
            "Yellow or bronze discolouration.",
            "Fine webbing under leaves.",
            "Drying of severely damaged leaves."
        ],
        "treatment": [
            "Inspect the undersides of leaves.",
            "Wash foliage with a gentle stream of water.",
            "Remove heavily infested leaves.",
            "Encourage natural predators where possible.",
            "Use suitable miticides only according to local guidance."
        ]
    },

    "Tomato__Target_Spot": {
        "status": "Disease",
        "name": "Target Spot - Tomato",
        "description": "A fungal disease associated with Corynespora cassiicola.",
        "symptoms": [
            "Brown circular leaf lesions.",
            "Target-like concentric rings.",
            "Yellowing around infected areas.",
            "Leaf drying and premature dropping."
        ],
        "treatment": [
            "Remove infected leaves.",
            "Maintain proper plant spacing.",
            "Avoid overhead irrigation.",
            "Remove infected crop debris.",
            "Consult local experts about suitable fungicides."
        ]
    },

    "Tomato__Tomato_mosaic_virus": {
        "status": "Disease",
        "name": "Tomato Mosaic Virus",
        "description": "A viral disease that can affect tomato growth and leaf development.",
        "symptoms": [
            "Light and dark green mosaic patterns.",
            "Leaf distortion.",
            "Reduced leaf size.",
            "Stunted plant growth."
        ],
        "treatment": [
            "Remove infected plants to reduce spread.",
            "Avoid handling healthy plants after infected plants.",
            "Disinfect tools appropriately.",
            "Control weeds that may harbour infection.",
            "Use certified virus-free seeds and transplants."
        ]
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "status": "Disease",
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": "A viral disease commonly transmitted by whiteflies.",
        "symptoms": [
            "Upward curling of leaves.",
            "Yellowing of leaf margins.",
            "Stunted plant growth.",
            "Reduced flowering and fruit production."
        ],
        "treatment": [
            "Remove severely infected plants.",
            "Monitor and manage whitefly populations.",
            "Use insect-proof nets where suitable.",
            "Remove weeds around the crop.",
            "Use resistant varieties when available."
        ]
    },

    "Tomato_healthy": {
        "status": "Healthy",
        "name": "Healthy Tomato Plant",
        "description": "The AI model classifies the uploaded tomato leaf as healthy.",
        "symptoms": [
            "No obvious disease symptoms detected.",
            "Generally normal green leaf appearance.",
            "No prominent visible lesions."
        ],
        "treatment": [
            "Continue regular watering.",
            "Provide sufficient sunlight.",
            "Maintain balanced soil nutrition.",
            "Inspect leaves regularly."
        ]
    }
}


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:
    st.title("🌿 PlantCare AI")

    st.write("AI-Powered Plant Disease Detection")

    st.divider()

    st.subheader("About Project")

    st.write(
        "This application uses a deep learning "
        "MobileNetV2 model to classify plant leaf images "
        "into 15 categories."
    )

    st.divider()

    st.subheader("Supported Plants")

    st.write("🌶️ Bell Pepper")
    st.write("🥔 Potato")
    st.write("🍅 Tomato")

    st.divider()

    st.caption("Model: MobileNetV2")
    st.caption("Framework: TensorFlow")
    st.caption("Classes: 15")


# ==========================================
# 6. MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="main-title">🌱 Plant Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Detect plant diseases using Artificial Intelligence '
    'and Deep Learning.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Model", "MobileNetV2")

with col2:
    st.metric("Supported Classes", "15")

with col3:
    st.metric("Best Validation Accuracy", "92.80%")


st.divider()


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">📸 Upload Plant Leaf Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a clear image of a bell pepper, potato "
    "or tomato leaf."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 8. PREDICTION HISTORY
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# 9. PREDICTION
# ==========================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.divider()

        image_col, info_col = st.columns([1, 1])

        with image_col:
            st.subheader("Uploaded Leaf")
            st.image(
                image,
                use_container_width=True
            )

        with info_col:

            st.subheader("Image Information")

            st.write(f"Image size: {image.size[0]} × {image.size[1]}")

            st.write(f"Image format: {uploaded_file.type}")

            detect = st.button(
                "🔍 Detect Plant Disease",
                type="primary"
            )

        if detect:

            with st.spinner("AI is analysing your leaf image..."):

                resized_image = image.resize((224, 224))

                image_array = np.array(
                    resized_image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))

                confidence = float(
                    predictions[predicted_index] * 100
                )

                predicted_class = class_names[predicted_index]

                info = disease_info.get(predicted_class)

                if info is None:
                    st.error("Disease information not available.")
                    st.stop()

                st.session_state.history.insert(
                    0,
                    {
                        "disease": info["name"],
                        "confidence": confidence
                    }
                )

                st.session_state.history = (
                    st.session_state.history[:10]
                )

            st.divider()

            # RESULT SECTION

            st.markdown(
                '<div class="section-title">📊 Detection Results</div>',
                unsafe_allow_html=True
            )

            if confidence < 60:

                st.warning(
                    "⚠️ Uncertain Prediction: "
                    "The model confidence is low. "
                    "Please upload a clearer leaf image "
                    "or consult an agricultural expert."
                )

            else:

                if info["status"] == "Healthy":
                    st.success("🌿 Healthy Leaf Detected!")

                else:
                    st.warning("Disease/Pest Classification Detected")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.write("### Predicted Class")
                st.subheader(info["name"])

                st.markdown("</div>", unsafe_allow_html=True)

            with result_col2:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.write("### Confidence Score")

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.markdown("</div>", unsafe_allow_html=True)


            # DISEASE INFORMATION

            st.divider()

            st.markdown(
                '<div class="section-title">📖 Disease Information</div>',
                unsafe_allow_html=True
            )

            st.write(info["description"])


            # SYMPTOMS

            st.markdown(
                '<div class="section-title">🔎 Symptoms</div>',
                unsafe_allow_html=True
            )

            for symptom in info["symptoms"]:
                st.markdown(f"- {symptom}")


            # TREATMENT

            st.markdown(
                '<div class="section-title">🛡️ Prevention & Management</div>',
                unsafe_allow_html=True
            )

            for treatment in info["treatment"]:
                st.markdown(f"- {treatment}")


            # TOP THREE PREDICTIONS

            st.divider()

            st.markdown(
                '<div class="section-title">📈 Top 3 Predictions</div>',
                unsafe_allow_html=True
            )

            top_indices = np.argsort(predictions)[-3:][::-1]

            for index in top_indices:

                percentage = float(
                    predictions[index] * 100
                )

                st.write(
                    f"**{class_names[index].replace('_', ' ')}** "
                    f"— {percentage:.2f}%"
                )

                st.progress(
                    min(max(percentage / 100, 0.0), 1.0)
                )


    except Exception as e:

        st.error(f"Something went wrong: {e}")


# ==========================================
# 10. PREDICTION HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">🕘 Prediction History</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    for number, item in enumerate(
        st.session_state.history,
        start=1
    ):

        st.write(
            f"**{number}. {item['disease']}** "
            f"— {item['confidence']:.2f}%"
        )

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:

    st.info("No predictions yet. Upload a leaf image to get started.")


# ==========================================
# 11. DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "Disclaimer: This is an AI-based educational prediction "
    "system, not a certified agricultural diagnostic tool. "
    "Predictions may be inaccurate, especially for unclear "
    "or unfamiliar images. Always verify serious crop problems "
    "with an agricultural expert."
)

st.caption(
    "Developed using Python | TensorFlow | MobileNetV2 | Streamlit"
)
