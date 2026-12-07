"""사진 한 장 / 웹캠 → RF·CNN 예측을 이미지 위에 표시. 실행: uv run --with gradio python app.py"""
import gradio as gr
import joblib
import numpy as np
from PIL import Image, ImageDraw

from signlight import config as C
from signlight.features import build
from signlight.images import load_rgb, to_model_input
from signlight.landmarks import extract

RF = joblib.load("models/rf_geom.joblib")
CNN = None
try:
    from tensorflow import keras
    CNN = keras.models.load_model("models/cnn_plain_s42.keras")  # ponytail: 모델 1개만 사용
except Exception as e:
    print("CNN 로드 실패:", e)


def top(proba, classes):
    j = int(np.argmax(proba))
    return C.TARGET_CLASSES[int(classes[j])], float(proba[j])


def run(img):
    """img: RGB uint8 배열 → (표시용 이미지, RF 라벨, CNN 라벨)"""
    if img is None:
        return None, None, None
    lm = extract([img], 1)
    if lm["det"][0]:
        p = RF.predict_proba(build(lm["lm"], lm["right"]))[0]
        rf = top(p, RF.classes_)
    else:
        rf = None
    cnn = top(p2 := CNN.predict(to_model_input(img, C.CNN_SIZE)[None], verbose=0)[0], range(len(p2))) if CNN else None
    pil = Image.fromarray(img)
    pil.thumbnail((800, 800))
    d = ImageDraw.Draw(pil)
    txt = [f"RF: {rf[0]} {rf[1]:.0%}" if rf else "RF: no hand",
           f"CNN: {cnn[0]} {cnn[1]:.0%}" if cnn else "CNN: none"]
    for k, t in enumerate(txt):
        w = d.textlength(t) * 2
        d.rectangle([pil.width - w - 14, 6 + k * 24, pil.width - 4, 28 + k * 24], fill="black")
        d.text((pil.width - w - 8, 10 + k * 24), t, fill="yellow", font_size=16)
    lab = lambda r: {r[0]: r[1]} if r else {"-": 1.0}
    return np.array(pil), lab(rf), lab(cnn)


def from_file(path):
    return run(load_rgb(path)) if path else (None, None, None)  # HEIC/EXIF 처리


with gr.Blocks(title="수어 알파벳 인식: RF vs CNN") as demo:
    gr.Markdown("# 수어 알파벳 인식: RF vs CNN")
    with gr.Row():  # 왼쪽: 입력 탭, 가운데: 결과 이미지, 오른쪽: RF/CNN 라벨
        with gr.Column():
            with gr.Tab("사진 업로드"):
                f = gr.File(file_types=[".heic", ".heif", ".jpg", ".jpeg", ".png"], type="filepath", label="사진 (HEIC 포함)")
            with gr.Tab("웹캠 실시간"):
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="웹캠")
        out_img = gr.Image(label="결과", interactive=False)
        with gr.Column():
            outs = [out_img, gr.Label(label="RF (손 관절)"), gr.Label(label="CNN (이미지)")]
    f.change(from_file, f, outs)
    cam.stream(run, cam, outs, stream_every=1.0)

demo.launch(server_name="127.0.0.1")
