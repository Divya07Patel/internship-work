"""
TruthLens - AI Image Authenticity Detector
==========================================
Upload any image and TruthLens tells you whether it is most likely:

    * REAL / AUTHENTIC      - an unmodified camera photo
    * AI-GENERATED          - created by a generative model (Midjourney, DALL-E, Stable Diffusion ...)
    * EDITED / MANIPULATED  - a real photo that was retouched, spliced or cloned

How it works (multi-evidence AI/ML pipeline)
--------------------------------------------
 1. Metadata forensics        - EXIF, PNG text chunks, XMP / C2PA markers, editor & AI-tool signatures
 2. Error Level Analysis      - re-compression differences reveal pasted / retouched regions
 3. Noise residual analysis   - camera sensor noise is consistent, AI & edited regions are not
 4. Frequency (FFT) analysis  - generative upsampling leaves periodic spectral peaks
 5. Copy-move detection       - ORB computer-vision features find cloned regions
 6. ML classifier             - Random Forest trained on the forensic features (Excel dataset)
 7. Deep-learning detector    - optional pretrained Vision Transformer / CNN from Hugging Face
 8. Evidence fusion           - all signals are combined into one explainable verdict

Run:   streamlit run app.py
"""

import io
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import ExifTags, Image, ImageChops, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(APP_DIR, "Image_Authenticity_Dataset.xlsx")
DL_MODEL_ID = "umm-maybe/AI-image-detector"  # Hugging Face model (labels: artificial / human)
MAX_SIDE = 1024

CLASSES = ["Real", "AI-Generated", "Edited"]
DISPLAY = {
    "Real": ("Real / Authentic", "#22c55e", "📷"),
    "AI-Generated": ("AI-Generated", "#a855f7", "🤖"),
    "Edited": ("Edited / Manipulated", "#f97316", "✂️"),
}
FEATURES = [
    "ela_mean", "ela_std", "ela_hot_pct", "noise_std", "noise_inconsistency",
    "hf_ratio", "spectral_peak", "exif_present", "editor_flag", "copy_move_pairs",
]
FEATURE_LABELS = {
    "ela_mean": "ELA mean error",
    "ela_std": "ELA spread (std)",
    "ela_hot_pct": "ELA hot pixels (%)",
    "noise_std": "Noise level",
    "noise_inconsistency": "Noise inconsistency",
    "hf_ratio": "High-frequency energy",
    "spectral_peak": "Spectral peak score",
    "exif_present": "Camera EXIF present",
    "editor_flag": "Editing-software flag",
    "copy_move_pairs": "Copy-move pairs",
}

AI_TOKENS = [
    b"trainedalgorithmicmedia", b"midjourney", b"stable diffusion", b"dall-e", b"dalle",
    b"firefly", b"sdxl", b"comfyui", b"automatic1111", b"novelai", b"synthid",
    b"leonardo.ai", b"ideogram", b"imagen", b"gemini",
]
EDITOR_TOKENS = [
    b"photoshop", b"lightroom", b"gimp", b"snapseed", b"canva", b"picsart", b"facetune",
    b"pixelmator", b"affinity photo", b"paint.net", b"luminar", b"fotor",
]


# ----------------------------------------------------------------------------
# Synthetic demo dataset (used to create the Excel file and as a fallback)
# ----------------------------------------------------------------------------
def make_synthetic_dataset(n_per_class: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create a *synthetic* demo dataset of forensic feature vectors.

    The values follow typical forensic behaviour of each class and are meant for
    demonstration. Replace / extend them with real extracted features
    (see the 'Dataset Builder' tab) for production-quality accuracy.
    """
    rng = np.random.default_rng(seed)
    prof = {
        "Real": dict(em=(3.0, .9), es=(2.6, .7), eh=(.9, .4), ns=(3.3, .9), ni=(.42, .10),
                     hf=(.17, .04), sp=(4.7, .5), exif=.85, ed=.07, cm=.6),
        "AI-Generated": dict(em=(1.6, .6), es=(1.2, .4), eh=(.4, .25), ns=(1.5, .5), ni=(.20, .07),
                             hf=(.09, .03), sp=(6.4, .9), exif=.08, ed=.04, cm=.8),
        "Edited": dict(em=(4.2, 1.2), es=(4.8, 1.1), eh=(3.6, 1.2), ns=(3.0, 1.0), ni=(.85, .18),
                       hf=(.16, .05), sp=(4.9, .7), exif=.70, ed=.80, cm=5.0),
    }
    rows = []
    for label in CLASSES:
        p = prof[label]
        for _ in range(n_per_class):
            rows.append({
                "ela_mean": max(.2, rng.normal(*p["em"])),
                "ela_std": max(.2, rng.normal(*p["es"])),
                "ela_hot_pct": max(0., rng.normal(*p["eh"])),
                "noise_std": max(.3, rng.normal(*p["ns"])),
                "noise_inconsistency": max(.03, rng.normal(*p["ni"])),
                "hf_ratio": float(np.clip(rng.normal(*p["hf"]), .01, .5)),
                "spectral_peak": max(2., rng.normal(*p["sp"])),
                "exif_present": float(rng.random() < p["exif"]),
                "editor_flag": float(rng.random() < p["ed"]),
                "copy_move_pairs": float(rng.poisson(p["cm"])),
                "Label": label,
            })
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df.round(3)


# ----------------------------------------------------------------------------
# Forensic modules
# ----------------------------------------------------------------------------
def prepare(img: Image.Image) -> Image.Image:
    """Fix orientation, convert to RGB and cap the size for fast, consistent analysis."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img


def analyze_metadata(img: Image.Image, raw: bytes) -> dict:
    """Module 1 - read EXIF / text chunks and look for AI-tool or editor signatures."""
    meta = {"format": img.format, "size": img.size, "mode": img.mode, "exif": {}, "text": {},
            "ai_hits": [], "editor_hits": [], "has_camera": False, "c2pa": False, "software": None}
    try:
        exif = img.getexif()
        for tag_id, val in exif.items():
            meta["exif"][ExifTags.TAGS.get(tag_id, str(tag_id))] = val
        try:
            for tag_id, val in exif.get_ifd(0x8769).items():  # Exif sub-IFD (exposure data)
                meta["exif"][ExifTags.TAGS.get(tag_id, str(tag_id))] = val
        except Exception:
            pass
    except Exception:
        pass
    for k, v in (img.info or {}).items():  # PNG text chunks (e.g. Stable Diffusion 'parameters')
        if isinstance(v, (str, bytes)) and k not in ("icc_profile", "exif"):
            meta["text"][str(k)] = v.decode("latin-1") if isinstance(v, bytes) else v

    ex = meta["exif"]
    camera_keys = ("Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength")
    meta["has_camera"] = any(k in ex for k in camera_keys)
    meta["software"] = str(ex.get("Software")) if ex.get("Software") else None

    blob = raw.lower() + " ".join(f"{k} {v}" for k, v in {**ex, **meta["text"]}.items()).lower().encode("utf-8", "ignore")
    meta["ai_hits"] = sorted({t.decode() for t in AI_TOKENS if t in blob})
    meta["editor_hits"] = sorted({t.decode() for t in EDITOR_TOKENS if t in blob})
    meta["c2pa"] = b"c2pa" in blob or b"jumbf" in blob
    if "parameters" in meta["text"] and "steps" in meta["text"]["parameters"].lower():
        meta["ai_hits"] = sorted(set(meta["ai_hits"]) | {"stable-diffusion prompt parameters"})
    return meta


def _heat(arr01: np.ndarray, cmap=cv2.COLORMAP_INFERNO) -> np.ndarray:
    u8 = np.uint8(np.clip(arr01, 0, 1) * 255)
    return cv2.cvtColor(cv2.applyColorMap(u8, cmap), cv2.COLOR_BGR2RGB)


def ela_analysis(img: Image.Image, quality: int = 90) -> dict:
    """Module 2 - Error Level Analysis: re-save as JPEG and measure the difference."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(img, Image.open(buf).convert("RGB"))
    arr = np.asarray(diff).astype(np.float32).mean(axis=2)
    mean, std = float(arr.mean()), float(arr.std())
    hot = float((arr > mean + 3 * std).mean() * 100)
    scale = max(np.percentile(arr, 99.5), 1e-3)
    return {"mean": mean, "std": std, "hot_pct": hot, "map": _heat(arr / scale)}


def noise_analysis(img: Image.Image, block: int = 32) -> dict:
    """Module 3 - noise residual (image minus median-filtered image) and block consistency."""
    gray = np.asarray(img.convert("L"))
    resid = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    h, w = (resid.shape[0] // block) * block, (resid.shape[1] // block) * block
    blocks = resid[:h, :w].reshape(h // block, block, w // block, block).std(axis=(1, 3))
    inconsistency = float(blocks.std() / (blocks.mean() + 1e-6))
    norm = (blocks - blocks.min()) / (np.ptp(blocks) + 1e-6)
    up = cv2.resize(norm, (w, h), interpolation=cv2.INTER_NEAREST)
    return {"std": float(resid.std()), "inconsistency": inconsistency, "map": _heat(up, cv2.COLORMAP_VIRIDIS)}


def frequency_analysis(img: Image.Image) -> dict:
    """Module 4 - FFT spectrum; generative upsampling leaves periodic high-frequency peaks."""
    n = 512
    gray = cv2.resize(np.asarray(img.convert("L")).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    gray -= gray.mean()
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    amp = np.abs(np.fft.fftshift(np.fft.fft2(gray * win)))
    mag = np.log1p(amp)
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - n // 2, xx - n // 2) / (n // 2)
    hf_ratio = float(amp[r > 0.5].sum() / (amp.sum() + 1e-9))
    hp = mag - cv2.GaussianBlur(mag, (0, 0), 4)
    mask = (r > 0.25) & (r < 0.95) & (np.abs(yy - n // 2) > 3) & (np.abs(xx - n // 2) > 3)
    vals = hp[mask]
    peak = float(((vals - vals.mean()) / (vals.std() + 1e-9)).max())
    spec = (mag - mag.min()) / (np.ptp(mag) + 1e-9)
    return {"hf_ratio": hf_ratio, "peak": peak, "map": _heat(spec, cv2.COLORMAP_MAGMA)}


def copy_move_analysis(img: Image.Image) -> dict:
    """Module 5 - find cloned regions by matching ORB keypoints against themselves."""
    rgb = np.asarray(img).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kps, des = cv2.ORB_create(nfeatures=2000).detectAndCompute(gray, None)
    pairs = set()
    if des is not None and len(kps) > 10:
        for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, des, k=3):
            others = [x for x in m if x.trainIdx != x.queryIdx]
            if len(others) < 2:
                continue
            a, b = others[0], others[1]
            if a.distance < 30 and a.distance < 0.6 * b.distance:
                p1, p2 = kps[a.queryIdx].pt, kps[a.trainIdx].pt
                if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) > 40:
                    pairs.add(tuple(sorted((a.queryIdx, a.trainIdx))))
    for i, j in pairs:
        p1 = tuple(int(v) for v in kps[i].pt)
        p2 = tuple(int(v) for v in kps[j].pt)
        cv2.line(rgb, p1, p2, (255, 60, 60), 1)
        cv2.circle(rgb, p1, 4, (60, 255, 60), 1)
        cv2.circle(rgb, p2, 4, (60, 255, 60), 1)
    return {"pairs": len(pairs), "map": rgb}


# ----------------------------------------------------------------------------
# Rule engine (explainable evidence)
# ----------------------------------------------------------------------------
def rule_engine(f: dict, meta: dict, size: tuple):
    """Turn forensic measurements into weighted, human-readable evidence."""
    score = {"Real": 0.5, "AI-Generated": 0.0, "Edited": 0.0}
    ev = []

    def add(cls, w, icon, title, detail):
        if cls:
            score[cls] += w
        ev.append({"icon": icon, "title": title, "detail": detail, "leans": cls, "weight": w})

    if meta["ai_hits"]:
        add("AI-Generated", 4.0, "🧬", "AI-generator signature in metadata", ", ".join(meta["ai_hits"]))
    if meta["editor_hits"]:
        add("Edited", 2.5, "🛠️", "Editing software detected", ", ".join(meta["editor_hits"]))
    if meta["c2pa"]:
        add(None, 0, "🔏", "Content Credentials (C2PA) found", "Provenance data exists - verify it with a C2PA tool.")
    ex = meta["exif"]
    if meta["has_camera"] and ("Make" in ex or "Model" in ex):
        add("Real", 2.0, "📷", "Camera EXIF present", f"{ex.get('Make', '')} {ex.get('Model', '')}".strip() or "Exposure data found")
    elif meta["has_camera"]:
        add("Real", 1.0, "📷", "Partial camera data", "Exposure information found in EXIF.")
    else:
        add("AI-Generated", 0.6, "📭", "No camera metadata", "Missing EXIF is common for AI images (but also for screenshots / social-media copies).")
        score["Edited"] += 0.3

    if f["ela_hot_pct"] > 4:
        add("Edited", 2.2, "🔥", "Strong ELA anomalies", f"{f['ela_hot_pct']:.1f}% of pixels re-compress very differently.")
    elif f["ela_hot_pct"] > 1.8:
        add("Edited", 1.2, "🔥", "Moderate ELA anomalies", f"{f['ela_hot_pct']:.1f}% of pixels stand out in the ELA map.")
    if f["ela_std"] < 1.0 and f["ela_mean"] < 1.5:
        add("AI-Generated", 0.8, "🌫️", "Unnaturally uniform ELA", "Very smooth error levels - typical of synthetic or heavily processed images.")

    if f["noise_inconsistency"] > 0.65:
        add("Edited", 1.5, "📉", "Inconsistent sensor noise", f"Noise varies strongly between regions (index {f['noise_inconsistency']:.2f}).")
    elif f["noise_inconsistency"] < 0.25 and f["noise_std"] < 2.0:
        add("AI-Generated", 1.2, "🧼", "Too-clean, uniform noise", "Real sensors leave a noisy fingerprint; this image is suspiciously smooth.")
    elif f["noise_std"] >= 2.0:
        add("Real", 1.2, "🎞️", "Natural noise pattern", f"Noise level {f['noise_std']:.1f} with natural variation.")

    if f["spectral_peak"] > 6.0:
        add("AI-Generated", 1.0, "📡", "Periodic spectral peaks", "Frequency spectrum shows grid-like artefacts left by generative up-sampling.")
    if f["hf_ratio"] < 0.10:
        add("AI-Generated", 0.6, "📻", "Low high-frequency energy", "Fine detail is weaker than in typical camera images.")

    if f["copy_move_pairs"] >= 8:
        add("Edited", 2.0, "👯", "Cloned regions found", f"{int(f['copy_move_pairs'])} matching keypoint pairs inside the same image.")
    elif f["copy_move_pairs"] >= 4:
        add("Edited", 1.0, "👯", "Possible cloning", f"{int(f['copy_move_pairs'])} repeated keypoint pairs.")

    w, h = size
    if w % 64 == 0 and h % 64 == 0 and not meta["has_camera"]:
        add("AI-Generated", 0.5, "📐", "Generator-style resolution", f"{w}x{h} is a multiple of 64 - common for diffusion models.")

    e = np.exp(np.array([score[c] for c in CLASSES]) - max(score.values()))
    probs = e / e.sum()
    return probs, ev


# ----------------------------------------------------------------------------
# Machine learning (Random Forest on the Excel dataset) and deep learning
# ----------------------------------------------------------------------------
def load_dataset():
    try:
        df = pd.read_excel(DATASET_PATH, sheet_name="Dataset")
        if set(FEATURES + ["Label"]).issubset(df.columns):
            return df[FEATURES + ["Label"]].dropna(), "Image_Authenticity_Dataset.xlsx"
    except Exception:
        pass
    return make_synthetic_dataset(), "built-in synthetic demo data"


@st.cache_resource(show_spinner="Training ML classifier ...")
def get_model(extra_json: str = "[]"):
    df, source = load_dataset()
    extra = pd.DataFrame(json.loads(extra_json))
    if not extra.empty:
        df = pd.concat([df, extra[FEATURES + ["Label"]]], ignore_index=True)
    X, y = df[FEATURES], df["Label"]
    clf = RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42, class_weight="balanced")
    cv = float(cross_val_score(clf, X, y, cv=5).mean())
    clf.fit(X, y)
    info = {"cv": cv, "n": len(df), "source": source, "extra": len(extra),
            "importance": dict(zip(FEATURES, clf.feature_importances_)),
            "counts": y.value_counts().to_dict()}
    return clf, info


def ml_proba(clf, feats: dict) -> np.ndarray:
    p = clf.predict_proba(pd.DataFrame([feats])[FEATURES])[0]
    lookup = dict(zip(clf.classes_, p))
    return np.array([lookup.get(c, 0.0) for c in CLASSES])


@st.cache_resource(show_spinner="Loading deep-learning detector (first run downloads the model) ...")
def load_dl_model():
    try:
        from transformers import pipeline
        return pipeline("image-classification", model=DL_MODEL_ID)
    except Exception:
        return None


def dl_predict(pipe, img: Image.Image):
    """Return P(AI-generated) from the pretrained deep model."""
    out = pipe(img, top_k=None)
    p_ai = None
    for o in out:
        lbl = o["label"].lower()
        if "artificial" in lbl or "fake" in lbl or "generated" in lbl or lbl == "ai":
            p_ai = max(p_ai or 0.0, o["score"])
    if p_ai is None:
        for o in out:
            if "human" in o["label"].lower() or "real" in o["label"].lower():
                p_ai = 1 - o["score"]
    return p_ai


def fuse(rule_p, ml_p, dl_p_ai, meta):
    """Module 8 - combine every signal into the final probability vector."""
    base = 0.5 * rule_p + 0.5 * ml_p
    if dl_p_ai is None:
        final = base
    else:
        edit_share = base[2] / (base[0] + base[2] + 1e-9)
        dl_vec = np.array([(1 - dl_p_ai) * (1 - edit_share), dl_p_ai, (1 - dl_p_ai) * edit_share])
        final = 0.25 * rule_p + 0.20 * ml_p + 0.55 * dl_vec
    if meta["ai_hits"]:  # explicit generator signature is near-conclusive
        final = 0.15 * final + 0.85 * np.array([0, 1, 0])
    return final / final.sum()


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def extract_features(raw: bytes, ela_quality: int = 90):
    img0 = Image.open(io.BytesIO(raw))
    img0.load()
    meta = analyze_metadata(img0, raw)
    img = prepare(img0)
    ela, noise = ela_analysis(img, ela_quality), noise_analysis(img)
    freq, cm = frequency_analysis(img), copy_move_analysis(img)
    feats = {
        "ela_mean": ela["mean"], "ela_std": ela["std"], "ela_hot_pct": ela["hot_pct"],
        "noise_std": noise["std"], "noise_inconsistency": noise["inconsistency"],
        "hf_ratio": freq["hf_ratio"], "spectral_peak": freq["peak"],
        "exif_present": float(meta["has_camera"]), "editor_flag": float(bool(meta["editor_hits"])),
        "copy_move_pairs": float(cm["pairs"]),
    }
    return {"img": img, "img0": img0, "meta": meta, "feats": feats,
            "maps": {"ela": ela["map"], "noise": noise["map"], "freq": freq["map"], "cm": cm["map"]}}


def run_analysis(raw: bytes, ela_quality: int, use_dl: bool, extra_json: str) -> dict:
    t0 = time.time()
    res = extract_features(raw, ela_quality)
    rule_p, evidence = rule_engine(res["feats"], res["meta"], res["img0"].size)
    clf, _ = get_model(extra_json)
    ml_p = ml_proba(clf, res["feats"])
    dl_p, dl_ok = None, False
    if use_dl:
        pipe = load_dl_model()
        if pipe is not None:
            dl_p, dl_ok = dl_predict(pipe, res["img"]), True
    final = fuse(rule_p, ml_p, dl_p, res["meta"])
    res.update(rule_p=rule_p, ml_p=ml_p, dl_p=dl_p, dl_ok=dl_ok, final=final,
               evidence=evidence, seconds=time.time() - t0)
    return res


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
CSS = """
<style>
.hero{padding:26px 30px;border-radius:20px;margin-bottom:18px;color:#fff;
 background:linear-gradient(120deg,#0f172a 0%,#312e81 45%,#7c3aed 100%);
 box-shadow:0 10px 30px rgba(76,29,149,.35)}
.hero h1{margin:0;font-size:2.3rem;letter-spacing:.5px}
.hero p{margin:6px 0 0;opacity:.85;font-size:1.02rem}
.verdict{padding:22px 26px;border-radius:18px;color:#fff;margin-bottom:12px}
.verdict h2{margin:0;font-size:2rem}
.verdict .sub{opacity:.92;margin-top:4px}
.chip{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.8rem;font-weight:600;
 margin:2px 6px 2px 0;background:rgba(127,127,127,.18)}
.ev{padding:10px 14px;border-left:5px solid;border-radius:8px;margin:6px 0;background:rgba(127,127,127,.10)}
.ev b{font-size:.98rem}.ev span{opacity:.8;font-size:.88rem}
</style>
"""

COLOR_BY_CLASS = {"Real": "#22c55e", "AI-Generated": "#a855f7", "Edited": "#f97316", None: "#64748b"}


def gauge(value: float, title: str, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "%"},
        title={"text": title}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                                      "bgcolor": "rgba(127,127,127,.15)"}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def prob_bars(final: np.ndarray):
    fig = go.Figure(go.Bar(
        x=[round(p * 100, 1) for p in final], y=[DISPLAY[c][0] for c in CLASSES], orientation="h",
        marker_color=[DISPLAY[c][1] for c in CLASSES], text=[f"{p * 100:.1f}%" for p in final],
        textposition="auto"))
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 100]),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def show_result(res: dict, filename: str):
    final = res["final"]
    top = int(np.argmax(final))
    conf = float(final[top])
    cls = CLASSES[top]
    name, color, icon = DISPLAY[cls]
    inconclusive = conf < 0.45
    if inconclusive:
        name, color, icon = "Inconclusive", "#64748b", "❓"

    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        st.image(res["img"], caption=f"{filename}  -  {res['img0'].size[0]}x{res['img0'].size[1]} px", use_container_width=True)
    with c2:
        st.markdown(
            f"<div class='verdict' style='background:linear-gradient(120deg,{color},{color}aa)'>"
            f"<h2>{icon} {name}</h2><div class='sub'>Confidence: <b>{conf * 100:.1f}%</b> "
            f"&nbsp;|&nbsp; analysed in {res['seconds']:.1f}s</div></div>", unsafe_allow_html=True)
        chips = ["ML classifier", "Forensic rules"] + (["Deep-learning model"] if res["dl_ok"] else [])
        st.markdown("".join(f"<span class='chip'>✔ {c}</span>" for c in chips), unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge(final[1] * 100, "AI-generated likelihood", "#a855f7"), use_container_width=True)
        g2.plotly_chart(prob_bars(final), use_container_width=True)
        if inconclusive:
            st.info("The signals disagree, so no single class is convincing. Try the original file (not a screenshot) or enable the deep-learning model.")

    tabs = st.tabs(["🧾 Evidence", "🔥 ELA", "📉 Noise", "📡 Frequency", "👯 Copy-move", "🗂 Metadata", "🔢 Features"])
    with tabs[0]:
        for e in sorted(res["evidence"], key=lambda x: -x["weight"]):
            c = COLOR_BY_CLASS[e["leans"]]
            lean = f"leans {DISPLAY[e['leans']][0]}" if e["leans"] else "informational"
            st.markdown(f"<div class='ev' style='border-color:{c}'><b>{e['icon']} {e['title']}</b> "
                        f"<span>({lean})</span><br><span>{e['detail']}</span></div>", unsafe_allow_html=True)
        if res["dl_ok"]:
            st.markdown(f"<div class='ev' style='border-color:#a855f7'><b>🧠 Deep-learning detector</b><br>"
                        f"<span>Pretrained model estimates {res['dl_p'] * 100:.1f}% probability that the image is AI-generated.</span></div>",
                        unsafe_allow_html=True)
        st.caption("Each model's own opinion:")
        st.dataframe(pd.DataFrame({"Class": [DISPLAY[c][0] for c in CLASSES],
                                   "Forensic rules %": (res["rule_p"] * 100).round(1),
                                   "ML classifier %": (res["ml_p"] * 100).round(1),
                                   "Final fused %": (final * 100).round(1)}), hide_index=True, use_container_width=True)
    with tabs[1]:
        a, b = st.columns(2)
        a.image(res["img"], caption="Original", use_container_width=True)
        b.image(res["maps"]["ela"], caption="Error Level Analysis (bright = re-compresses differently)", use_container_width=True)
        st.caption("Uniform brightness suggests an untouched image. Bright patches that differ from their surroundings hint at pasted or retouched areas. ELA is most reliable for JPEG files.")
    with tabs[2]:
        a, b = st.columns(2)
        a.image(res["img"], caption="Original", use_container_width=True)
        b.image(res["maps"]["noise"], caption="Block noise map (bright = noisier)", use_container_width=True)
        st.caption("A camera sensor leaves a consistent noise fingerprint. Patchy noise suggests splicing; very low, flat noise suggests synthetic generation.")
    with tabs[3]:
        a, b = st.columns(2)
        a.image(res["maps"]["freq"], caption="FFT magnitude spectrum", use_container_width=True)
        b.metric("Spectral peak score", f"{res['feats']['spectral_peak']:.2f}")
        b.metric("High-frequency energy", f"{res['feats']['hf_ratio']:.3f}")
        st.caption("Bright dots or grid patterns away from the centre are artefacts of the up-sampling layers used by many image generators.")
    with tabs[4]:
        st.image(res["maps"]["cm"], caption=f"{int(res['feats']['copy_move_pairs'])} cloned keypoint pair(s) found", use_container_width=True)
        st.caption("Red lines connect identical-looking regions inside the same picture - a classic sign of clone-stamp editing.")
    with tabs[5]:
        m = res["meta"]
        st.write(f"**Format:** {m['format']}  |  **Mode:** {m['mode']}  |  **Software tag:** {m['software'] or '-'}")
        rows = {**{f"EXIF: {k}": v for k, v in m["exif"].items() if not isinstance(v, (bytes, dict))},
                **{f"Text: {k}": v for k, v in m["text"].items()}}
        if rows:
            st.dataframe(pd.DataFrame({"Field": list(rows), "Value": [str(v)[:200] for v in rows.values()]}),
                         hide_index=True, use_container_width=True)
        else:
            st.warning("No EXIF or text metadata found. This image was probably exported, screenshotted or generated.")
    with tabs[6]:
        st.dataframe(pd.DataFrame({"Feature": [FEATURE_LABELS[k] for k in FEATURES],
                                   "Value": [round(res["feats"][k], 3) for k in FEATURES]}),
                     hide_index=True, use_container_width=True)

    report = {"file": filename, "verdict": name, "confidence_pct": round(conf * 100, 1),
              **{f"prob_{c}": round(float(p) * 100, 1) for c, p in zip(CLASSES, final)},
              **{k: round(v, 3) for k, v in res["feats"].items()}}
    return report


def main():
    st.set_page_config(page_title="TruthLens - AI Image Authenticity Detector", page_icon="🔍", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<div class='hero'><h1>🔍 TruthLens</h1><p>Upload an image - our AI/ML forensic lab tells you whether it is "
                "<b>real</b>, <b>AI-generated</b> or <b>edited</b>, and shows you the evidence.</p></div>", unsafe_allow_html=True)

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("extra_rows", [])
    extra_json = json.dumps(st.session_state["extra_rows"])

    with st.sidebar:
        st.header("⚙️ Settings")
        ela_q = st.slider("ELA re-save quality", 75, 95, 90, help="Lower = stronger ELA signal.")
        use_dl = st.toggle("Use deep-learning detector", value=False,
                           help="Runs a pretrained Hugging Face model (needs torch + transformers; ~350 MB download on first use).")
        st.divider()
        _, info = get_model(extra_json)
        st.metric("ML model CV accuracy", f"{info['cv'] * 100:.1f}%")
        st.caption(f"Trained on {info['n']} samples from {info['source']}.")
        st.divider()
        st.caption("⚠️ No detector is 100% accurate. Treat results as evidence, not proof.")

    t_detect, t_model, t_builder, t_about = st.tabs(["🔍 Analyze Image", "🧠 Model Insights", "🗂 Dataset Builder", "ℹ️ How it works"])

    with t_detect:
        up = st.file_uploader("Drop an image here", type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"])
        if up is not None:
            with st.spinner("Running forensic analysis ..."):
                res = run_analysis(up.getvalue(), ela_q, use_dl, extra_json)
            if use_dl and not res["dl_ok"]:
                st.warning("Deep-learning model could not be loaded (install torch + transformers and check your internet). Using forensic + ML only.")
            report = show_result(res, up.name)
            key = (up.name, up.size, use_dl)
            if st.session_state.get("last_key") != key:
                st.session_state["last_key"] = key
                st.session_state["history"].append({"time": time.strftime("%H:%M:%S"), **report})
        else:
            st.info("👆 Upload a JPG / PNG / WEBP image to begin. Try a phone photo, an AI image and a retouched image to compare.")
        if st.session_state["history"]:
            with st.expander(f"🕘 Scan history ({len(st.session_state['history'])})"):
                hist = pd.DataFrame(st.session_state["history"])
                st.dataframe(hist, hide_index=True, use_container_width=True)
                st.download_button("⬇️ Download history (CSV)", hist.to_csv(index=False).encode(), "scan_history.csv", "text/csv")

    with t_model:
        _, info = get_model(extra_json)
        c1, c2, c3 = st.columns(3)
        c1.metric("5-fold CV accuracy", f"{info['cv'] * 100:.1f}%")
        c2.metric("Training samples", info["n"])
        c3.metric("Samples you added", info["extra"])
        imp = pd.Series(info["importance"]).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=[FEATURE_LABELS[k] for k in imp.index], orientation="h", marker_color="#7c3aed"))
        fig.update_layout(title="Which forensic features matter most?", height=420, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Class balance: {info['counts']}. The bundled Excel dataset is synthetic demo data - add real samples in the Dataset Builder tab to make the model learn from your own images.")

    with t_builder:
        st.subheader("Teach the model with your own images")
        st.write("Upload images whose true type you **know**, pick the label, and add them to the training set. "
                 "The ML classifier retrains instantly. You can also download the rows and paste them into the Excel `Dataset` sheet.")
        label = st.selectbox("True label of these images", CLASSES)
        files = st.file_uploader("Training images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="builder")
        if files and st.button("➕ Add to training set & retrain", type="primary"):
            for f in files:
                feats = extract_features(f.getvalue(), ela_q)["feats"]
                st.session_state["extra_rows"].append({**feats, "Label": label})
            st.success(f"Added {len(files)} image(s). Model retrained.")
            st.rerun()
        if st.session_state["extra_rows"]:
            df = pd.DataFrame(st.session_state["extra_rows"]).round(3)
            st.dataframe(df, use_container_width=True)
            a, b = st.columns(2)
            a.download_button("⬇️ Download rows (CSV)", df.to_csv(index=False).encode(), "new_training_rows.csv", "text/csv")
            if b.button("🗑 Clear added rows"):
                st.session_state["extra_rows"] = []
                st.rerun()

    with t_about:
        st.markdown("""
### The 8-step detection pipeline
1. **Metadata forensics** - looks for camera EXIF, AI-tool prompts (e.g. Stable Diffusion `parameters`), IPTC *trainedAlgorithmicMedia*, and editor signatures.
2. **Error Level Analysis (ELA)** - re-compresses the image; edited areas react differently from the rest.
3. **Noise residual analysis** - real sensors leave consistent noise; AI images are too clean, spliced images are patchy.
4. **Frequency analysis (FFT)** - generative up-sampling leaves periodic peaks in the spectrum.
5. **Copy-move detection** - ORB keypoints reveal cloned regions.
6. **Random Forest classifier** - trained on the forensic features stored in the Excel dataset.
7. **Deep-learning detector (optional)** - a pretrained Hugging Face image classifier for AI-generated images.
8. **Evidence fusion** - rules, ML and deep learning are blended into one explainable verdict.

### Limitations
* Screenshots, heavy compression and social-media re-uploads erase many forensic traces.
* New generators improve constantly - a clean result is never a guarantee.
* The bundled dataset is synthetic; train on real images for best accuracy.
* Use the result as supporting evidence together with source checking (reverse image search, provenance).
""")


if __name__ == "__main__":
    main()
