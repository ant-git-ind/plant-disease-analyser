import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = r"D:\intern\lea-dis-det"
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "google_prior_model.keras")
CLASS_NAMES_PATH = os.path.join(ARTIFACTS_DIR, "google_class_names.json")

DISEASE_REMEDIES = {
    "Pepper__bell___Bacterial_spot": {
        "status": "Unhealthy",
        "cure": [
            "Remove and destroy heavily infected leaves and fallen debris immediately.",
            "Apply a copper-based bactericide/fungicide spray every 7–10 days during wet weather.",
            "Avoid working around wet plants to stop bacteria from spreading."
        ],
        "prevent": [
            "Use certified disease-free seeds or transplants.",
            "Water at the base of the plant (drip irrigation) instead of overhead watering.",
            "Rotate peppers and tomatoes out of the same soil for at least 2–3 years."
        ],
        "grow": [
            "Give plants 18–24 inches of spacing for good airflow.",
            "Ensure 6–8 hours of direct sunlight daily and well-draining soil.",
            "Apply a balanced fertilizer (avoid excess nitrogen, which attracts disease)."
        ]
    },
    "Pepper__bell___healthy": {
        "status": "Healthy",
        "cure": ["No treatment needed — your bell pepper leaf looks healthy!"],
        "prevent": [
            "Keep watering at the soil level to prevent fungal and bacterial spots.",
            "Inspect leaf undersides weekly for aphids, spider mites, or early spots."
        ],
        "grow": [
            "Maintain consistent soil moisture without waterlogging.",
            "Feed with calcium- and potassium-rich fertilizer once flowering starts."
        ]
    },
    "Potato___Early_blight": {
        "status": "Unhealthy",
        "cure": [
            "Prune off lower infected leaves showing dark concentric rings and discard them.",
            "Spray with a fungicide containing chlorothalonil, mancozeb, or copper.",
            "Repeat treatment every 7–14 days if humid conditions continue."
        ],
        "prevent": [
            "Mulch around the base to prevent soil spores from splashing onto leaves.",
            "Practice a 2–3 year crop rotation away from potatoes and tomatoes.",
            "Avoid overhead irrigation late in the day."
        ],
        "grow": [
            "Hill soil around the stems to protect developing tubers.",
            "Provide steady nutrients, especially potassium, to keep older leaves resilient."
        ]
    },
    "Potato___Late_blight": {
        "status": "Unhealthy",
        "cure": [
            "Remove and bag infected foliage immediately (do NOT compost it).",
            "Apply protective fungicides (copper-based, mancozeb, or chlorothalonil) promptly.",
            "If severe across most of the plant, harvest sound tubers and clear the plant to stop spread."
        ],
        "prevent": [
            "Plant certified blight-free seed potatoes.",
            "Ensure wide plant spacing so leaves dry quickly after rain or dew.",
            "Destroy volunteer potato plants growing from previous seasons."
        ],
        "grow": [
            "Use well-drained soil and avoid keeping foliage damp overnight.",
            "Monitor closely during cool, wet, and humid weather."
        ]
    },
    "Potato___healthy": {
        "status": "Healthy",
        "cure": ["No treatment needed — your potato leaf looks healthy!"],
        "prevent": [
            "Keep the soil well-mulched and avoid wetting the leaves while watering.",
            "Watch for Colorado potato beetles and early dark spots on lower leaves."
        ],
        "grow": [
            "Keep soil evenly moist while tubers are forming.",
            "Hill soil around the base as the plant grows."
        ]
    },
    "Tomato_Bacterial_spot": {
        "status": "Unhealthy",
        "cure": [
            "Trim infected leaves using sanitized scissors and dispose of them away from the garden.",
            "Spray a copper-based bactericide/fungicide at 7-day intervals during humid weather.",
            "Wash hands and tools after handling affected plants."
        ],
        "prevent": [
            "Start with clean, disease-free seeds and seedlings.",
            "Water only the soil around the roots and mulch to stop soil splash.",
            "Rotate out of nightshades (tomato, pepper, potato, brinjal) for 2–3 years."
        ],
        "grow": [
            "Stake or cage plants to lift foliage off the ground.",
            "Provide full sunlight and steady airflow between branches."
        ]
    },
    "Tomato_Early_blight": {
        "status": "Unhealthy",
        "cure": [
            "Remove affected lower leaves with brown target-like spots immediately.",
            "Apply chlorothalonil, copper, or neem-oil-based fungicide every 7–10 days.",
            "Clean up all fallen leaves from the soil surface."
        ],
        "prevent": [
            "Apply straw or dry leaf mulch under the plant.",
            "Prune lower suckers so bottom leaves do not touch wet soil.",
            "Avoid overhead watering."
        ],
        "grow": [
            "Feed lightly with balanced compost or fertilizer to prevent nutrient stress.",
            "Keep plants staked for maximum sunlight and airflow."
        ]
    },
    "Tomato_Late_blight": {
        "status": "Unhealthy",
        "cure": [
            "Act immediately: remove and bag all infected leaves, stems, and fruits.",
            "Apply a copper-based or chlorothalonil fungicide to protect remaining healthy tissue.",
            "Do not compost infected plant material."
        ],
        "prevent": [
            "Choose blight-resistant tomato varieties.",
            "Space plants generously and avoid watering in the evening.",
            "Remove weeds around tomatoes that trap humidity."
        ],
        "grow": [
            "Grow in full sun with fast-draining soil.",
            "Keep foliage dry by watering strictly at the root zone."
        ]
    },
    "Tomato_Leaf_Mold": {
        "status": "Unhealthy",
        "cure": [
            "Remove heavily affected leaves and dispose of them in sealed waste.",
            "Improve ventilation immediately (especially in greenhouses or covered areas).",
            "Use a fungicide such as chlorothalonil, copper, or potassium bicarbonate."
        ],
        "prevent": [
            "Keep humidity below 85% with strong airflow and wider spacing.",
            "Avoid getting leaves wet during watering.",
            "Sanitize trellises, stakes, and pots between seasons."
        ],
        "grow": [
            "Prune excess lower foliage so air circulates freely through the canopy.",
            "Water early in the morning so any stray moisture evaporates fast."
        ]
    },
    "Tomato_Septoria_leaf_spot": {
        "status": "Unhealthy",
        "cure": [
            "Pinch off spotted lower leaves as soon as they appear (avoid working when wet).",
            "Spray with a copper fungicide, chlorothalonil, or mancozeb every 7–10 days.",
            "Clear all fallen debris around the base."
        ],
        "prevent": [
            "Add a thick layer of mulch to block fungal spores from splashing up from soil.",
            "Rotate crops for 2–3 years and control nightshade weeds.",
            "Use drip or base watering only."
        ],
        "grow": [
            "Train plants vertically on stakes or cages.",
            "Ensure at least 6 hours of direct sunlight daily."
        ]
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "status": "Unhealthy",
        "cure": [
            "Spray a strong jet of water on the undersides of leaves to dislodge mites.",
            "Apply insecticidal soap, neem oil, or a horticultural oil spray every 5–7 days.",
            "Remove severely webbed or bronzed leaves."
        ],
        "prevent": [
            "Keep plants well-watered — spider mites thrive in hot, dry, dusty conditions.",
            "Avoid broad-spectrum chemical pesticides that kill beneficial predatory insects.",
            "Inspect the undersides of leaves regularly during hot weather."
        ],
        "grow": [
            "Mist surrounding areas lightly in extreme heat to reduce dust.",
            "Maintain healthy, well-fed soil so plants recover faster."
        ]
    },
    "Tomato__Target_Spot": {
        "status": "Unhealthy",
        "cure": [
            "Remove infected leaves and fruits showing concentric rings.",
            "Apply a broad-spectrum fungicide (chlorothalonil, mancozeb, or copper-based) as directed.",
            "Avoid overhead irrigation to slow spore spread."
        ],
        "prevent": [
            "Increase plant spacing and prune inner shoots to improve airflow.",
            "Remove crop residue completely at the end of the season.",
            "Rotate tomatoes with non-host crops."
        ],
        "grow": [
            "Mulch the soil base and stake plants high off the ground.",
            "Provide balanced nutrition and regular root-zone watering."
        ]
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "status": "Unhealthy",
        "cure": [
            "There is no chemical cure for viral infections — remove and bag severely infected plants early to stop spread.",
            "Control whiteflies (the virus carrier) using yellow sticky traps, neem oil, or insecticidal soap.",
            "Clear weeds nearby that host whiteflies."
        ],
        "prevent": [
            "Use fine insect-proof netting over young seedlings.",
            "Plant TYLCV-resistant tomato varieties.",
            "Inspect new transplants carefully for whiteflies before planting."
        ],
        "grow": [
            "Protect remaining healthy plants with consistent whitefly monitoring.",
            "Keep plants strong with balanced watering and organic compost."
        ]
    },
    "Tomato__Tomato_mosaic_virus": {
        "status": "Unhealthy",
        "cure": [
            "No chemical cure exists for mosaic virus — uproot and discard infected plants promptly.",
            "Do NOT compost infected plants or reuse their soil immediately.",
            "Disinfect hands and pruning tools thoroughly with soap or rubbing alcohol."
        ],
        "prevent": [
            "Avoid handling plants after using tobacco products (wash hands well with soap).",
            "Buy certified virus-free seeds and resistant varieties.",
            "Control sap-sucking pests like aphids and thrips."
        ],
        "grow": [
            "Keep garden tools clean between every plant you prune.",
            "Replace heavily contaminated potting soil before replanting."
        ]
    },
    "Tomato_healthy": {
        "status": "Healthy",
        "cure": ["No treatment needed — your tomato leaf looks healthy!"],
        "prevent": [
            "Water at the base, mulch the soil, and prune lower leaves touching the ground.",
            "Check weekly for early spots, webbing, or whiteflies."
        ],
        "grow": [
            "Provide 6–8 hours of direct sunlight and steady, deep watering.",
            "Support plants with stakes or cages and fertilize lightly every 2–3 weeks."
        ]
    }
}

# Simple, subtle font styling
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    h1 {
        font-size: 2.1rem !important;
        font-weight: 700 !important;
        color: #2e7d32 !important;
        letter-spacing: 0.3px;
    }
    h2 {
        font-size: 1.4rem !important;
        font-weight: 600 !important;
        color: #388e3c !important;
        margin-top: 1rem !important;
    }
    h3 {
        font-size: 1.12rem !important;
        font-weight: 600 !important;
        color: #558b2f !important;
    }
    p, li {
        font-size: 0.98rem !important;
        line-height: 1.55 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def prep_img(img: Image.Image) -> np.ndarray:
    resized = img.resize((128, 128))
    arr = tf.keras.utils.img_to_array(resized)
    arr = np.expand_dims(arr, axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(arr)


model, class_names = load_artifacts()

st.title("Plant Disease Detector & Care Guide")

uploaded_file = st.file_uploader(
    "Upload a leaf image...",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    inp = prep_img(image)
    probs = model.predict(inp, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    pred_label = class_names[top_idx]
    conf = float(probs[top_idx]) * 100

    info = DISEASE_REMEDIES.get(pred_label)
    if info and info["status"] == "Healthy":
        st.success(f"Prediction: **{pred_label}** (Healthy Leaf)")
    else:
        st.error(f"Detected Disease: **{pred_label}**")

    st.info(f"Confidence: **{conf:.2f}%**")

    if info:
        st.subheader("Action & Care Guide")
        if info["status"] == "Unhealthy":
            st.markdown("### How to Cure / Treat It")
            for step in info["cure"]:
                st.write(f"- {step}")
        else:
            st.write(info["cure"][0])

        st.markdown("### How to Prevent It")
        for step in info["prevent"]:
            st.write(f"- {step}")

        st.markdown("### How to Grow the Plant Healthily")
        for step in info["grow"]:
            st.write(f"- {step}")
    else:
        st.warning("No remedy entry found for this class label.")
