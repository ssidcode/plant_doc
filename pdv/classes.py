"""PlantVillage class list (38 classes) and helpers to turn folder names into readable labels."""

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
NUM_CLASSES = len(CLASS_NAMES)

_CROP_FIX = {
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Maize (Corn)",
    "Pepper,_bell": "Bell pepper (Capsicum)",
}
_DISEASE_FIX = {
    "Cercospora_leaf_spot Gray_leaf_spot": "Cercospora / Gray leaf spot",
    "Common_rust_": "Common rust",
    "Esca_(Black_Measles)": "Esca (Black measles)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf blight (Isariopsis)",
    "Haunglongbing_(Citrus_greening)": "Huanglongbing (Citrus greening)",
    "Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite",
    "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato_mosaic_virus": "Mosaic virus",
}


def split_label(name: str):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')."""
    crop, disease = name.split("___")
    crop = _CROP_FIX.get(crop, crop.replace("_", " "))
    disease = _DISEASE_FIX.get(disease, disease.replace("_", " ").strip())
    return crop, disease


def is_healthy(name: str) -> bool:
    return name.endswith("___healthy")


def crop_of(name: str) -> str:
    return split_label(name)[0]
