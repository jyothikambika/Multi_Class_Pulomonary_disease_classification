"""
Streamlit app for Lung Disease Classification.
Upload a chest X-ray image to get a prediction (Bacterial Pneumonia, COVID-19, Normal, Tuberculosis, Viral Pneumonia).
"""
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import LungDiseaseEfficientNetV2L, INPUT_SIZE, NUM_CLASSES

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pth"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

# Must match training preprocessing
NORMALIZATION_MEAN = [0.49495694, 0.49495694, 0.49495694]
NORMALIZATION_STD = [0.24466455, 0.24466455, 0.24466455]

CLASS_NAMES = [
    "Bacterial Pneumonia",
    "Corona Virus Disease",
    "Normal",
    "Tuberculosis",
    "Viral Pneumonia",
]


@st.cache_resource
def load_model():
    """Load the trained model (best_model.pth or latest checkpoint)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LungDiseaseEfficientNetV2L(pretrained=False)
    model.eval()

    if BEST_MODEL_PATH.exists():
        state = torch.load(BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        st.sidebar.success("Loaded best_model.pth")
    elif CHECKPOINT_DIR.exists():
        checkpoints = sorted(CHECKPOINT_DIR.glob("checkpoint_epoch_*.pt"))
        if not checkpoints:
            st.error("No checkpoints found. Train the model in the notebook first.")
            return None, None
        latest = checkpoints[-1]
        ckpt = torch.load(latest, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        st.sidebar.info(f"Loaded checkpoint: {latest.name}")
    else:
        st.error("No model found. Train the model in the notebook and save best_model.pth or checkpoints.")
        return None, None

    model = model.to(device)
    return model, device


def get_inference_transform():
    """Same preprocessing as validation in the notebook."""
    return transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
    ])


def predict(model, device, image_tensor):
    """Run inference and return class index and probabilities."""
    with torch.no_grad():
        x = image_tensor.unsqueeze(0).to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        pred_idx = probs.argmax(dim=1).item()
    return pred_idx, probs[0].cpu().numpy()


def main():
    st.set_page_config(
        page_title="Lung Disease Classification",
        page_icon="🫁",
        layout="centered",
    )
    st.title("🫁 Lung Disease Classification")
    st.markdown(
        "Upload a chest X-ray image. The model predicts: **Bacterial Pneumonia**, **COVID-19**, **Normal**, **Tuberculosis**, or **Viral Pneumonia**."
    )

    model, device = load_model()
    if model is None:
        return

    transform = get_inference_transform()

    uploaded = st.file_uploader(
        "Choose an image (JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Chest X-ray image",
    )

    if uploaded is not None:
        try:
            pil_image = Image.open(uploaded)
        except Exception as e:
            st.error(f"Could not open image: {e}")
            return

        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_image, caption="Uploaded image", use_container_width=True)

        with col2:
            image_tensor = transform(pil_image)
            pred_idx, probs = predict(model, device, image_tensor)
            pred_label = CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx])

            st.subheader("Prediction")
            st.markdown(f"**{pred_label}** ({confidence * 100:.1f}%)")
            st.progress(confidence)

            st.subheader("All classes")
            for i, name in enumerate(CLASS_NAMES):
                p = float(probs[i])
                st.write(f"{name}: {p * 100:.1f}%")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**How to run**")
    st.sidebar.code("streamlit run app.py --server.port 3000", language="bash")


if __name__ == "__main__":
    main()
