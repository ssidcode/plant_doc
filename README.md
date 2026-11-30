# 🌿 Plant Doctor: Plant Disease Detection & Treatment Visualizer

A farmer uploads a photo of a plant. The app then:

| Stage | Concept | What it does | Model |
|---|---|---|---|
| 1. Leaf detection | Object detection / region proposals | Finds each leaf in the photo and draws a box | Vegetation index + background-colour foreground + distance-transform **watershed** (optional **YOLOv8** for field photos) |
| 2. Disease identification | Image classification | Top-3 diseases with confidence, **pooled across crops** so unseen crops still get the right disease | **ImageNet-pretrained MobileNetV3-Large**, fine-tuned on PlantVillage (pasted on cluttered backgrounds) + PlantDoc field photos |
| 3. Infection localisation | Semantic segmentation | Pixel mask of infected tissue (incl. white mildew coating), lesion heat-map, % of leaf infected → severity grade | **U-Net** (background / healthy leaf / lesion) trained on cluttered composites |
| 4. Healthy-leaf visual | Image generation (conditional GAN, pix2pix-style) | Restores the leaf to healthy: removes coating, repaints lesions | **Residual U-Net generator + PatchGAN discriminator** trained on *synthetic disease* painted on healthy leaves |
| 5. Guidance | Knowledge base | Cause, symptoms, field / organic / chemical options, prevention, severity-based action | Curated IPM rules (`pdv/treatments.py`) |

Each learned stage has a classical fallback, so the app still runs when a weight file is missing.

Some post-processing rules combine the learned and classical parts:
- **Subtle symptoms**: when the classifier says "diseased" but the U-Net finds almost no lesion pixels (e.g. apple scab), a more sensitive colour rule runs inside the leaf mask.
- **Diffuse diseases** (mosaic virus, leaf-curl virus, citrus greening, spider mites, powdery mildew) show symptoms across the whole leaf. For these the app says that the infected-area % understates the problem.
- **Background suppression**: lesion pixels that match the background colour, or sit on the outer rim of the leaf, are dropped.

```
photo ──► leaf detector ──► for each leaf crop ─┬─► classifier ──► disease + confidence ─┐
                                                ├─► U-Net ──► lesion mask ──► severity % ├─► report + treatment
                                                └─► (lesion mask) ─► GAN inpainter ─► healthy leaf image
```

## Results (held-out data, CPU training on 2 cores)

| Model | Test set | Score |
|---|---|---|
| Classifier (38 classes) | PlantVillage, clean lab photos | **94.8 %** top-1 (98.5 % healthy-vs-diseased) |
| | PlantVillage leaves pasted on unseen cluttered backgrounds | **83.2 %** top-1 |
| | **PlantDoc test: real field photos** (27 classes, 236 images) | **57.6 %** top-1, **93.2 %** healthy-vs-diseased, 73.3 % correct crop |
| | Powdery mildew, field photos | recalled in **5 of 6** test images |
| Segmenter | Leaf IoU (cluttered / clean) | **0.83 / 0.92** |
| | Lesion IoU (cluttered / clean), vs. pseudo-labels | **0.47 / 0.47** |
| Generator | PSNR in the masked region, synthetic disease on held-out healthy leaves | input 16.9 dB → restored **24.7 dB** |

How to read these:
- PlantDoc is a hard benchmark (cluttered, hand-held, mislabelled images); 57.6 % over 27 fine-grained classes from a small CPU-trained model is reasonable, and the mistakes are mostly between visually similar diseases or crops, not healthy-vs-diseased (93 %).
- The lesion IoU is measured against colour-rule pseudo-labels, not expert masks.
- Segmenter and generator numbers are on synthetic or composited data; no expert-labelled field masks exist for these crops.

## Quick start

```bash
pip install -r requirements.txt   # includes timm
streamlit run app.py            # web UI (upload / phone camera / sample images)
python predict.py my_leaf.jpg   # CLI: writes annotated image, panels and a report to results/
```

The `samples/` folder has one PlantVillage image per class (drawn from the dataset split files, so some may have been seen in training; the honest accuracy figures are the PlantDoc test numbers above), `zz_multi_leaf_demo.jpg` (four pasted leaves for testing detection) and `field_powdery_mildew.jpg` (a real field photo of squash powdery mildew on soil/leaf clutter).

## Re-training

```bash
# data: PlantVillage  https://github.com/spMohanty/PlantVillage-Dataset   (raw/color + raw/segmented)
#       PlantDoc      https://github.com/pratikkayal/PlantDoc-Dataset      (real field photos)
python scripts/prepare_data.py     --root PlantVillage-Dataset/raw --size 128 --per-class 110   # shipped models used ~110/class
python scripts/prepare_plantdoc.py --root PlantDoc-Dataset --size 128
python scripts/fetch_pretrained.py                       # ImageNet weights for the classifier
python scripts/train_classifier.py --epochs 8            # ~2 min/epoch on 2 CPU cores
python scripts/train_segmenter.py  --epochs 8            # ~3 min/epoch
python scripts/train_generator.py  --epochs 10           # ~4.5 min/epoch; then --resume ... --l1w 20 for 8 more
# optional learned leaf detector for cluttered field photos (needs a GPU)
python scripts/train_yolo_leaf.py --plantdoc PlantDoc-Object-Detection-Dataset
```

## What changed after the first version (field-photo failures)

A user photo of powdery mildew on a bean/cucumber-type leaf (soil and neighbouring leaves behind it) was diagnosed as late blight, with "lesions" on the soil, and the healthy-leaf image looked unchanged. Causes and fixes:

| Problem | Cause | Fix |
|---|---|---|
| Wrong disease | Trained only on lab photos with plain backgrounds, from scratch; crop-specific classes split the mildew evidence between squash and cherry | Pretrained backbone; PlantVillage leaves **pasted on cluttered backgrounds**; **PlantDoc** real photos added; probabilities **pooled per disease across crops** |
| Lesions on soil / edges | Segmenter never saw cluttered scenes, so "leaf" included background | Same background-composite augmentation for the U-Net, with distractor leaves labelled as background |
| Mildew not segmented | Colour rules looked for brown/dark tissue; mildew is a pale, low-saturation coating | New relative-whiteness rule (`mildew_mask_classical`) used for labels and at inference |
| Generator did nothing | It only filled *holes*; a coating spread over the leaf is not a hole, and the holes were wrong anyway | Rebuilt as a **restoration GAN** trained on synthetic disease (`pdv/synth.py`), residual output so veins survive under the coating, wider masks |

## How each part works

**Detection (`pdv/cv_utils.py::detect_leaves`)**
1. The Excess-Green index `ExG = 2g − r − b` on normalised RGB, thresholded with Otsu, gives a vegetation mask.
2. Yellow and brown tissue next to green tissue is added, so diseased edges are not cut off. Holes are then filled.
3. A distance transform finds leaf "centres". These become markers for a watershed, which splits leaves that touch.
4. Each region becomes a padded bounding box. Each leaf's watershed region is also used to remove soil and neighbouring leaves from its masks.
5. If a YOLOv8 leaf model exists at `weights/leaf_yolo.pt`, it is used instead.

**Classification (`scripts/train_classifier.py`)**
- ImageNet-pretrained MobileNetV3-Large (timm) with a new 38-way head, fine-tuned with AdamW, one-cycle LR, label smoothing and class weights.
- Training mixes PlantVillage (70 % pasted onto random backgrounds: real PlantDoc crops, soil/grass textures, distractor leaves, random scale/rotation) with PlantDoc field photos repeated twice.
- Inference averages flips, then **pools probabilities per disease across crops** and reports the best-matching crop for the winning disease. A note appears when the crop itself is not matched confidently.

**Segmentation (`scripts/train_segmenter.py`)**
PlantVillage has no lesion masks, so labels are built with **weak supervision**:
- **Leaf mask**: from PlantVillage's background-removed "segmented" images; real gaps between lobes stay background.
- **Lesion pseudo-labels**: HSV/Lab colour rules (brown/necrotic hue, dark or grey necrosis, yellow chlorosis, colour outliers). **Powdery mildew** uses a separate rule: pale, desaturated pixels relative to the leaf's own green (saturation < 0.6x and brightness > 1.05x the green reference).
- The U-Net trains on cluttered composites, so it learns leaf-versus-soil. At inference, for mildew the rule is also unioned in.

**Generation (`scripts/train_generator.py`, `pdv/synth.py`)**
Paired data without paired photos: paint **synthetic disease** on healthy leaves (necrotic spots with yellow halos, real lesions transplanted from diseased leaves, white mildew coating, yellow mottling), and train a conditional GAN to restore the original.
- Input: the diseased-looking image + a mask (exact, loose, or whole-leaf). Output: image + learned correction (residual), pasted back only inside the mask.
- Loss = L1 in the mask (weight 8, later 20) + L1 overall + gradient-L1 (keeps veins crisp) + 0.05-0.1 LSGAN PatchGAN.
- At inference the GAN's 128 px output is not pasted in directly (it would look blurry at full size):
  - **coatings (mildew)**: only its *correction* is up-sampled and added to the full-resolution crop, so veins and fine texture show through;
  - **lesions (blight, spots, rot)**: the mask is widened (17 px) to cover the brown/yellow fringe, the fill colour is diffused in from the healthy tissue around the lesion (multi-scale normalised convolution, so the centre of a large lesion also gets it), and real texture is copied in tiles from healthy parts of the *same leaf*.

**Severity → action (`pdv/treatments.py`)**
Infected area as a share of the leaf maps to a grade: <1 % none, <5 % low, <20 % moderate, <50 % high, ≥50 % severe. Each grade has its own advice. Chemical advice lists *active ingredients only* and always points to the label and to a local expert (KVK / Kisan Call Centre 1800-180-1551).

## Concepts to study (umbrella topics)

- **Image processing**: colour spaces (RGB/HSV/CIELAB), vegetation indices (ExG), Otsu thresholding, morphology (open/close/dilate, hole filling), connected components, distance transform, watershed, Telea inpainting
- **CNN classification**: depthwise-separable convolution, inverted residuals (MobileNetV2/V3), squeeze-and-excitation, BatchNorm (and its momentum), label smoothing, class imbalance, one-cycle LR, data augmentation, test-time augmentation, transfer learning
- **Segmentation**: encoder–decoder and skip connections (U-Net), Dice vs cross-entropy, IoU, weak supervision / pseudo-labels
- **Generative models**: GANs, LSGAN loss, PatchGAN discriminator, conditional image-to-image translation (pix2pix), image inpainting, masked reconstruction losses, PSNR
- **Detection (optional path)**: bounding boxes, IoU/NMS, one-stage detectors (YOLO), VOC → YOLO label format, mAP
- **Deployment**: Streamlit, model caching, CPU inference

## Limitations (honest notes)

- **The generated image can only repair what was segmented.** If a lesion is missed (e.g. a patch on the leaf edge, some small apple-scab spots, subtle mosaic mottling) it stays in the "healthy" picture. The lesion mask is learned from colour-rule pseudo-labels, not expert annotations.

- **Healthy-leaf image**: clearly better on mildew and pale/brown spots; dark necrotic blotches on dark leaves can still leave grey smudges, and big repainted areas look smooth (128 px model). More epochs, higher resolution and a GPU are the fix. It illustrates healthy tissue; it does not predict recovery.
- **Field accuracy**: 57.6 % top-1 on PlantDoc's 27 classes. The healthy/diseased decision (93 %) is far more reliable than the exact disease; always read the top-3 and the confidence. A lab-photo squash mildew sample was still misread as healthy.
- **Crops not in the data** (bean, cucumber, ...): the disease is pooled across crops, but the crop name shown is only the closest trained crop.
- **Lesion masks** are rule-based pseudo-labels; subtle symptoms (viruses, mites) and lesions at the leaf edge are under-segmented. For diffuse diseases the infected-area % understates the problem (the app says so).
- Leaf detection for several leaves in a cluttered field scene needs the YOLO detector (script provided, untested here); the default detector works best with a plain background.
- Treatment text is general guidance; check local recommendations and product labels.

## Possible extensions

- Stable Diffusion inpainting (`diffusers`, GPU) as a higher-fidelity generator backend
- Grad-CAM explanations for the classifier
- Hindi / Gujarati UI and voice output for farmers
- Weather-based disease-risk alerts
- An offline Android app via TorchScript or ONNX
