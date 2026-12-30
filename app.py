import hashlib
import os
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

MODEL_ID = "google/vit-base-patch16-224"
RELEASE_URL = (
    "https://github.com/ShanmukhD/paddy-vit-baseline/releases/download/"
    "v1.0-vit-base/vit_paddy_best.pt"
)
EXPECTED_SHA256 = (
    "a5c0c28f7bf6c4db2f7c3fd441a1cb5215bc6d0102c7c80251d87fe741c9713c"
)
DEFAULT_CACHE = Path.home() / ".cache" / "paddy-disease" / "vit_paddy_best.pt"
CACHE_PATH = Path(os.environ.get("PADDY_MODEL_CACHE", str(DEFAULT_CACHE)))

INDEX_TO_DISEASE = {
    0: "tungro",
    1: "brown_spot",
    2: "bacterial_leaf_blight",
    3: "bacterial_leaf_streak",
    4: "blast",
    5: "downy_mildew",
    6: "dead_heart",
    7: "hispa",
    8: "normal",
    9: "bacterial_panicle_blight",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_verified_checkpoint(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and sha256_file(dest) == EXPECTED_SHA256:
        return dest

    tmp_path = dest.with_suffix(".pt.part")
    with st.spinner("Downloading vit_paddy_best.pt from v1.0-vit-base..."):
        urllib.request.urlretrieve(RELEASE_URL, tmp_path)

    actual_hash = sha256_file(tmp_path)
    if actual_hash != EXPECTED_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for vit_paddy_best.pt: expected {EXPECTED_SHA256}, got {actual_hash}"
        )

    tmp_path.replace(dest)
    return dest


@st.cache_resource
def load_model_and_processor():
    ckpt_path = ensure_verified_checkpoint(CACHE_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViTForImageClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(INDEX_TO_DISEASE),
        ignore_mismatched_sizes=True,
    )
    state = torch.load(ckpt_path, map_location=device)
    state_dict = (
        state["state_dict"]
        if isinstance(state, dict) and "state_dict" in state
        else state
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    return model, processor, device


st.set_page_config(page_title="Paddy Doctor", page_icon="🌾")
st.title("🌾 Paddy Disease Classifier")
st.caption(
    "Model: google/vit-base-patch16-224 (v1.0-vit-base · Val Acc 0.9587 · Macro-F1 0.9547)"
)

try:
    model, processor, device = load_model_and_processor()
except Exception as exc:
    st.error(f"Model setup failed: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a paddy leaf image...", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=0).cpu().tolist()

    ranked = sorted(
        ((INDEX_TO_DISEASE[i], probs[i]) for i in range(len(INDEX_TO_DISEASE))),
        key=lambda x: x[1],
        reverse=True,
    )

    top_label, top_prob = ranked[0]
    st.subheader(f"Top Prediction: `{top_label}` ({top_prob:.2%})")
    for label, prob in ranked:
        st.write(f"**{label}**: {prob:.4f}")