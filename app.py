"""app.py - AnemiaScan Streamlit app: YOLO box + CNN classifier + Grad-CAM.
Run:  streamlit run app.py"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from cnn_utils import GradCAM, build_model, eval_tf, overlay_cam

MODEL_PATH = "outputs/anemiascan_model.pt"
YOLO_PATH = "outputs/yolo_best.pt"

st.set_page_config(page_title="AnemiaScan", page_icon="🩸", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');
:root {
  --ink:#10242e; --muted:#5b6f7a; --line:#d9e2e8; --paper:#f2f6f8; --card:#ffffff;
  --teal:#0f766e; --teal-soft:#e0f2ef; --red:#b42318; --amber:#b54708; --green:#067647;
}
#MainMenu, footer, .stAppDeployButton {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.stApp {background: var(--paper);}
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1180px;}
section[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid var(--line);}

.ds, .ds * {font-family: 'Manrope', 'Segoe UI', Arial, sans-serif;}
.head {display:flex; align-items:center; gap:16px; margin-bottom:6px;}
.mark {width:52px; height:52px; border-radius:14px; background:var(--teal); color:#fff;
       display:flex; align-items:center; justify-content:center; font-size:1.6rem;}
.title {font-size:2.2rem; font-weight:800; color:var(--ink); line-height:1.1; letter-spacing:-0.02em;}
.sub {color:var(--muted); font-size:1.02rem; margin-top:2px;}
.banner {border:1px solid #f0d9a8; background:#fff9ea; color:#5d4300; border-radius:12px;
         padding:12px 16px; margin:16px 0 22px; font-size:.93rem; line-height:1.5;}
.sec {font-size:1.12rem; font-weight:800; color:var(--ink); margin:2px 0 10px;}
.panel {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:22px 24px;
        color:var(--ink);}
.verdict {font-size:1.85rem; font-weight:800; line-height:1.15; margin:0 0 4px; letter-spacing:-0.01em;}
.score-row {display:flex; align-items:baseline; justify-content:space-between; margin:16px 0 8px;}
.score-row .lab {color:var(--muted); font-size:.95rem;}
.score-row .num {font-size:1.5rem; font-weight:800;}
.gauge {position:relative; height:14px; background:#e6edf1; border-radius:999px;}
.gauge .fill {position:absolute; left:0; top:0; height:100%; border-radius:999px;}
.gauge .tick {position:absolute; top:-6px; width:3px; height:26px; background:var(--ink); border-radius:2px;}
.legend {color:var(--muted); font-size:.84rem; margin-top:10px;}
.advice {margin-top:16px; padding-top:14px; border-top:1px solid var(--line); line-height:1.55;}
.facts {display:flex; gap:10px; flex-wrap:wrap; margin-top:16px;}
.fact {background:var(--paper); border-radius:10px; padding:8px 12px; font-size:.85rem; color:var(--muted);}
.fact b {color:var(--ink);}
.steps {display:flex; flex-direction:column; gap:16px; padding:6px 0;}
.step {display:flex; gap:14px; align-items:flex-start;}
.step .n {flex:0 0 32px; height:32px; border-radius:50%; background:var(--teal-soft); color:var(--teal);
          font-weight:800; display:flex; align-items:center; justify-content:center;}
.step .t {font-weight:700; color:var(--ink);}
.step .d {color:var(--muted); font-size:.92rem; margin-top:1px;}
.pill {display:inline-block; border-radius:999px; padding:5px 12px; font-size:.84rem; font-weight:700; margin-top:8px;}
.pill.ok {background:#e3f4ea; color:var(--green);}
.pill.warn {background:#fdf0e1; color:var(--amber);}
.cap {color:var(--muted); font-size:.88rem; line-height:1.5; margin-top:6px;}
.side-title {font-weight:800; color:var(--ink); margin:2px 0 6px;}
.side-text {color:var(--muted); font-size:.9rem; line-height:1.55;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    b = torch.load(MODEL_PATH, map_location="cpu")
    m = build_model(b["arch"], len(b["classes"]), pretrained=False)
    m.load_state_dict(b["state_dict"])
    m.eval()
    return m, b, GradCAM(m)


@st.cache_resource
def load_yolo():
    """YOLO detector for the conjunctiva. Returns None if the weights are missing."""
    if not Path(YOLO_PATH).exists():
        return None
    try:
        from ultralytics import YOLO
        return YOLO(YOLO_PATH)
    except Exception:
        return None


def detect_box(yolo, img, conf):
    """Return ((x1, y1, x2, y2), confidence) of the best box, or None."""
    r = yolo.predict(img, imgsz=416, conf=conf, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())
    x1, y1, x2, y2 = [float(v) for v in r.boxes.xyxy[i].tolist()]
    return (x1, y1, x2, y2), float(r.boxes.conf[i])


def draw_box(img, box, score):
    out = img.copy()
    d = ImageDraw.Draw(out)
    w = max(3, img.width // 150)
    x1, y1, x2, y2 = box
    d.rectangle([x1, y1, x2, y2], outline=(15, 118, 110), width=w)
    label = f"conjunctiva {score*100:.0f}%"
    fs = max(16, img.width // 28)                  # label size grows with the photo
    try:
        font = ImageFont.load_default(size=fs)
    except TypeError:                              # older Pillow: fixed small font
        font = ImageFont.load_default()
    l, t, r, b = d.textbbox((0, 0), label, font=font)
    tw, th = r - l, b - t
    top = max(0, y1 - th - 14)
    d.rectangle([x1, top, x1 + tw + 16, top + th + 12], fill=(15, 118, 110))
    d.text((x1 + 8 - l, top + 6 - t), label, fill=(255, 255, 255), font=font)
    return out


def crop_box(img, box, pad=0.10):
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return img.crop((max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                     min(img.width, int(x2 + pw)), min(img.height, int(y2 + ph))))


try:
    model, bundle, cam_tool = load()
except FileNotFoundError:
    st.error("Model not found. Train it first (python train_cnn.py ...) and run python compare_models.py.")
    st.stop()

yolo = load_yolo()
pos, thr = bundle["pos_idx"], float(bundle["threshold"])

with st.sidebar:
    st.markdown('<div class="ds"><div class="side-title">Models in use</div>'
                f'<div class="side-text"><b>Classifier:</b> {bundle["arch"]}<br>'
                f'<b>Detector:</b> {"YOLOv8n" if yolo is not None else "not found (outputs/yolo_best.pt)"}<br>'
                '<b>Explanation:</b> Grad-CAM</div></div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="ds"><div class="side-title">Settings</div></div>', unsafe_allow_html=True)
    det_conf = st.slider("Box detection sensitivity", 0.05, 0.60, 0.15, 0.05,
                         help="Lower finds more boxes, but some may be wrong.")
    use_crop = st.checkbox("Classify only the boxed region", value=False,
                           help="Off: classify the whole photo (same as training). "
                                "On: classify the crop inside the box.")
    st.divider()
    st.markdown('<div class="ds"><div class="side-title">How to take the photo</div>'
                '<div class="side-text">Gently pull down the lower eyelid.<br>'
                'Show the inner pink or red surface.<br>'
                'Use natural daylight, not coloured light.<br>'
                'Take it sharp and close up, with no filters.</div></div>', unsafe_allow_html=True)

st.markdown('<div class="ds"><div class="head"><div class="mark">🩸</div><div>'
            '<div class="title">AnemiaScan</div>'
            '<div class="sub">Check an eye photo for signs of anemia</div></div></div>'
            '<div class="banner"><b>Screening aid only, not a diagnosis.</b> Only a blood test '
            '(hemoglobin) can confirm anemia, and a "lower likelihood" result does not rule it out.</div></div>',
            unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history, st.session_state.last = [], None

left, right = st.columns([5, 6], gap="large")
with left:
    st.markdown('<div class="ds"><div class="sec">Photo</div></div>', unsafe_allow_html=True)
    t1, t2 = st.tabs(["Upload", "Camera"])
    with t1:
        up = st.file_uploader("Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    with t2:
        cam = st.camera_input("Photo", label_visibility="collapsed")
    file = up or cam

result = None
if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")

    # Step 1: YOLO finds the conjunctiva
    det = detect_box(yolo, img, det_conf) if yolo is not None else None
    low_conf = False
    if yolo is not None and det is None:           # second try with a very low limit
        det = detect_box(yolo, img, 0.03)
        low_conf = det is not None
    shown = draw_box(img, det[0], det[1]) if det else img

    # Step 2: the CNN classifies the whole photo or the crop
    base = crop_box(img, det[0]) if (det and use_crop) else img
    pil = base.resize((256, 256))                    # same size pipeline as training
    x = eval_tf(pil).unsqueeze(0)
    with st.spinner("Analysing..."):
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].numpy()
        heat, _ = cam_tool(x, class_idx=pos)
    p = float(probs[pos])
    rgb = np.array(pil.resize((224, 224)))
    # Area the model focused on: the region where the heatmap is strongest
    mask = heat >= 0.6
    focus_pct = float(mask.mean()) * 100
    fimg = Image.fromarray(rgb)
    if mask.any():
        ys, xs = np.where(mask)
        ImageDraw.Draw(fimg).rectangle([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                       outline=(255, 140, 0), width=3)
    result = (p, overlay_cam(rgb, heat), rgb, np.array(fimg), focus_pct)

    with left:
        st.image(shown, use_container_width=True)
        if yolo is None:
            st.markdown('<div class="ds"><span class="pill warn">YOLO weights not found, so no box is drawn</span></div>',
                        unsafe_allow_html=True)
        elif det and low_conf:
            st.markdown(f'<div class="ds"><span class="pill warn">Box found with LOW confidence ({det[1]*100:.0f}% sure). '
                        'Check that it sits on the inner eyelid.</span></div>', unsafe_allow_html=True)
        elif det:
            st.markdown(f'<div class="ds"><span class="pill ok">Inner eyelid found ({det[1]*100:.0f}% sure)</span></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="ds"><span class="pill warn">No inner eyelid found, so the whole photo was used. '
                        'Try a clearer close-up or lower the detection sensitivity.</span></div>',
                        unsafe_allow_html=True)

with right:
    st.markdown('<div class="ds"><div class="sec">Result</div></div>', unsafe_allow_html=True)
    if result is None:
        st.markdown("""
<div class="ds"><div class="panel"><div class="steps">
<div class="step"><div class="n">1</div><div><div class="t">Add a photo</div>
<div class="d">Upload a close-up of the inner lower eyelid, or take one with the camera.</div></div></div>
<div class="step"><div class="n">2</div><div><div class="t">We find the inner eyelid</div>
<div class="d">A detector draws a box around the conjunctiva.</div></div></div>
<div class="step"><div class="n">3</div><div><div class="t">You get a score and a heatmap</div>
<div class="d">The score shows how likely the photo is to show anemia, and the heatmap shows what the model looked at.</div></div></div>
</div></div></div>""", unsafe_allow_html=True)
    else:
        p, over, rgb, focus, focus_pct = result
        if p >= thr:
            band, color, msg = "Higher likelihood of anemia", "#b42318", "Please get a hemoglobin blood test and see a doctor."
        elif p >= thr * 0.7:
            band, color, msg = "Borderline", "#b54708", "Retake the photo in better light, and consider a blood test if you have symptoms such as tiredness, dizziness or pale skin."
        else:
            band, color, msg = "Lower likelihood of anemia", "#067647", "No sign of pallor in this photo. If you have symptoms, still consider a blood test."
        boxtxt = f"{det[1]*100:.0f}%" if (file and det) else "none"
        st.markdown(f"""
<div class="ds"><div class="panel">
<div class="verdict" style="color:{color}">{band}</div>
<div class="score-row"><span class="lab">Anemia score</span><span class="num" style="color:{color}">{p*100:.0f}%</span></div>
<div class="gauge"><div class="fill" style="width:{min(p*100,100):.0f}%;background:{color}"></div><div class="tick" style="left:{thr*100:.0f}%"></div></div>
<div class="legend">The dark marker is the cut-off at {thr*100:.0f}%. Scores above it are flagged.</div>
<div class="advice">{msg}</div>
<div class="facts"><div class="fact">Cut-off <b>{thr*100:.0f}%</b></div>
<div class="fact">Box confidence <b>{boxtxt}</b></div>
<div class="fact">Non-anemic score <b>{(1-p)*100:.0f}%</b></div>
<div class="fact">Focus area <b>{focus_pct:.0f}% of image</b></div>
<div class="fact">Model <b>{bundle['arch']}</b></div></div>
</div></div>""", unsafe_allow_html=True)
        h = hashlib.md5(file.getvalue()).hexdigest()
        if h != st.session_state.last:
            st.session_state.last = h
            st.session_state.history.append({"Result": band, "Score": f"{p*100:.0f}%"})

if result is not None:
    st.markdown('<div class="ds"><div class="sec" style="margin-top:26px">How the model decided</div></div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="large")
    c1.image(result[2], caption="Image the classifier saw", use_container_width=True)
    c2.image(result[1], caption="Grad-CAM heatmap", use_container_width=True)
    c3.image(result[3], caption="Area the model focused on (orange box)", use_container_width=True)
    st.markdown('<div class="ds"><div class="cap"><b>Reading the heatmap.</b> Red and yellow areas pushed the '
                'score the most. Blue areas had little effect. The orange box surrounds the strongest area. '
                'It shows where the model looked, not a defect: anemia has no spot or lesion to outline. '
                'A good result has its red areas on the pink inner eyelid. If they sit on the eyebrow, '
                'skin or edges, treat the score with caution.</div></div>', unsafe_allow_html=True)

if st.session_state.history:
    st.markdown('<div class="ds"><div class="sec" style="margin-top:26px">Recent checks</div></div>',
                unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.history[::-1]), use_container_width=True)
