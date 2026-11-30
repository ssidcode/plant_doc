"""Plant Disease Detection & Treatment Visualizer — Streamlit front end.

run:  streamlit run app.py
"""
import glob
import io
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pdv import cv_utils as cvu
from pdv.classes import is_healthy, split_label
from pdv.pipeline import PlantDoctor, annotate
from pdv.report import to_json, to_markdown

ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Plant Doctor", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.sev {padding:2px 10px;border-radius:12px;font-weight:600;color:#fff;display:inline-block}
.sev-None{background:#2e7d32}.sev-Low{background:#7cb342}.sev-Moderate{background:#f9a825}
.sev-High{background:#ef6c00}.sev-Severe{background:#c62828}
.small{font-size:0.85rem;color:#666}
</style>""", unsafe_allow_html=True)


def sample_label(path):
    stem = os.path.basename(path)[:-4]
    if stem == "field_powdery_mildew":
        return "Field photo: powdery mildew on a bean/cucumber-type leaf (soil + neighbouring leaves)"
    if "___" not in stem:
        return "Multi-leaf demo (4 leaves)"
    return " / ".join(split_label(stem.replace("leaf_spot_Gray", "leaf_spot Gray").replace("mites_Two", "mites Two")))


@st.cache_resource
def get_model():
    return PlantDoctor()


doctor = get_model()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Add a leaf photo")
    src = st.radio("Source", ["Upload", "Camera", "Sample images"], horizontal=True, label_visibility="collapsed")
    img, name = None, None
    if src == "Upload":
        f = st.file_uploader("JPG / PNG", type=["jpg", "jpeg", "png"])
        if f:
            img, name = np.array(Image.open(f).convert("RGB")), f.name
    elif src == "Camera":
        f = st.camera_input("Take a photo of one leaf")
        if f:
            img, name = np.array(Image.open(f).convert("RGB")), "camera.jpg"
    else:
        samples = sorted(glob.glob(os.path.join(ROOT, "samples", "*.jpg")))
        if samples:
            labels = [sample_label(s) for s in samples]
            choice = st.selectbox("Sample (held-out test images)", range(len(samples)), format_func=lambda i: labels[i])
            img, name = np.array(Image.open(samples[choice]).convert("RGB")), os.path.basename(samples[choice])

    st.header("2 · Options")
    whole = st.checkbox("Photo shows a single leaf (skip leaf detection)", value=False)
    max_leaves = st.slider("Max leaves to analyse", 1, 12, 6)
    long_side = st.select_slider("Working resolution (long side, px)", [256, 384, 512, 768, 1024], value=512)

    with st.expander("Models in use"):
        for k, v in doctor.status.items():
            st.markdown(f"**{k.title()}**: {v}")

# ------------------------------------------------------------------ main
st.title("🌿 Plant Disease Detection & Treatment Visualizer")
st.caption("Detect leaves → identify disease → highlight infected tissue → see a generated healthy leaf → get treatment guidance")

if img is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 🔍 Detection\nFinds each leaf in the photo and identifies the crop and disease (38 crop-disease classes).")
    c2.markdown("#### 🎯 Segmentation\nMarks the infected pixels on the leaf and measures what % of the leaf is affected.")
    c3.markdown("#### 🎨 Generation\nAn inpainting GAN repaints the infected areas to show what the healthy leaf should look like.")
    st.info("Add a photo from the sidebar to begin. Tip: one leaf, filling most of the frame, in daylight.")
    st.stop()

scale = long_side / max(img.shape[:2])
if scale < 1:
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

with st.spinner("Analysing leaves…"):
    results = doctor.analyse(img, whole_image=whole, max_leaves=max_leaves)

left, right = st.columns([3, 2])
left.image(annotate(img, results), caption="Detected leaves (red = infected tissue)", width="stretch")
with right:
    st.subheader("Summary")
    if not results:
        st.warning("No leaf detected. Try ticking 'single leaf' or retake the photo closer.")
    n_dis = sum(not is_healthy(r.label) for r in results)
    a, b = st.columns(2)
    a.metric("Leaves analysed", len(results))
    b.metric("Leaves with disease", n_dis)
    for i, r in enumerate(results, 1):
        crop, disease = split_label(r.label) if r.label != "unknown" else ("?", "?")
        sev = r.guidance.get("severity", "None / trace").split(" ")[0].strip("/")
        st.markdown(f"**Leaf {i}** — {crop}: *{disease}* ({r.confidence:.0%}) "
                    f"<span class='sev sev-{sev}'>{r.lesion_pct:.1f}% · {r.guidance.get('severity', '')}</span>",
                    unsafe_allow_html=True)
    if results:
        md = to_markdown(results, name)
        st.download_button("⬇️ Download report (.md)", md, file_name="plant_report.md")
        st.download_button("⬇️ Download data (.json)", to_json(results), file_name="plant_report.json")

for i, r in enumerate(results, 1):
    crop, disease = split_label(r.label) if r.label != "unknown" else ("?", "?")
    with st.expander(f"Leaf {i}: {crop} — {disease}", expanded=(i == 1)):
        c = st.columns(4)
        c[0].image(r.crop, caption="Detected leaf", width="stretch")
        c[1].image(cvu.overlay_mask(r.crop, r.lesion_mask), caption=f"Infected area: {r.lesion_pct:.1f}%",
                   width="stretch")
        c[2].image(cvu.heatmap_overlay(r.crop, r.lesion_prob), caption="Lesion probability", width="stretch")
        c[3].image(r.healed, caption="Generated healthy version", width="stretch")

        if r.note:
            st.info(r.note)
        st.markdown("**Diagnosis (top 3)**")
        for n, p in r.top_k:
            cc, dd = split_label(n)
            st.progress(min(1.0, p), text=f"{cc} — {dd}: {p:.1%}")
        if r.confidence < 0.5:
            st.warning("Low confidence. Retake the photo in daylight with one leaf filling the frame, "
                       "or show the leaf to an expert.")

        g = r.guidance
        if g:
            st.markdown(f"**Cause:** {g['cause']}  \n**Symptoms to look for:** {g['symptoms']}  \n"
                        f"**Severity:** {g['severity']} — {g['action']}")
            t1, t2, t3, t4 = st.tabs(["🌱 Field practices", "🍃 Organic / biological", "🧪 Chemical", "🛡️ Prevention"])
            t1.markdown("\n".join(f"- {s}" for s in g["cultural"]))
            t2.markdown("\n".join(f"- {s}" for s in g["organic"]))
            t3.markdown("\n".join(f"- {s}" for s in g["chemical"]))
            t4.markdown(g["prevention"])
            st.caption(g["disclaimer"])
