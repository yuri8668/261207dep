"""사진 여러 장·zip / 웹캠 → RF·CNN 예측을 이미지 위에 표시. 실행: uv run --with gradio python app.py"""
import os
import tempfile
import zipfile

import gradio as gr
import joblib
import numpy as np
from PIL import Image, ImageDraw

from signlight import config as C
from signlight.features import build
from signlight.images import load_rgb, to_model_input
from signlight.landmarks import extract

EXT = (".heic", ".heif", ".jpg", ".jpeg", ".png")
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


def predict(img):
    rf = None
    rf_status = "no hand"
    try:
        lm = extract([img], 1)
    except FileNotFoundError:
        rf_status = "model missing"
    else:
        if lm["det"][0]:
            proba = RF.predict_proba(build(lm["lm"], lm["right"]))[0]
            rf = top(proba, RF.classes_)
    cnn = None
    if CNN is not None:
        proba = CNN.predict(to_model_input(img, C.CNN_SIZE)[None], verbose=0)[0]
        cnn = top(proba, range(len(proba)))
    return rf, cnn, rf_status


def render_prediction(img, rf, cnn, rf_status):
    pil = Image.fromarray(img)
    pil.thumbnail((800, 800))
    d = ImageDraw.Draw(pil)
    txt = [f"RF: {rf[0]} {rf[1]:.2%}" if rf else f"RF: {rf_status}",
           f"CNN: {cnn[0]} {cnn[1]:.2%}" if cnn else "CNN: none"]
    for k, t in enumerate(txt):
        w = d.textlength(t) * 2
        d.rectangle([pil.width - w - 14, 6 + k * 24, pil.width - 4, 28 + k * 24], fill="black")
        d.text((pil.width - w - 8, 10 + k * 24), t, fill="yellow", font_size=16)
    return np.array(pil)


def run(img):
    """웹캠 프레임 → 표시용 이미지, RF 라벨, CNN 라벨."""
    if img is None:
        return None, None, None
    rf, cnn, rf_status = predict(img)
    rf_label = {rf[0]: rf[1]} if rf else {rf_status: 1.0}
    cnn_label = {cnn[0]: cnn[1]} if cnn else {"-": 1.0}
    return render_prediction(img, rf, cnn, rf_status), rf_label, cnn_label


def expand(paths, temp_dir):
    """사진 경로와 화면에 표시할 이름을 반환한다."""
    for p in paths or []:
        if p.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(p) as archive:
                    d = tempfile.mkdtemp(dir=temp_dir)
                    archive.extractall(d)
            except (OSError, RuntimeError, zipfile.BadZipFile):
                gr.Warning(f"압축 파일을 열 수 없습니다. {os.path.basename(p)}")
                continue
            for root, folders, names in os.walk(d):
                folders.sort()
                for name in sorted(names):
                    if name.lower().endswith(EXT) and not name.startswith("._"):
                        path = os.path.join(root, name)
                        display_name = f"{os.path.basename(p)}/{os.path.relpath(path, d)}"
                        yield path, display_name.replace(os.sep, "/")
        elif p.lower().endswith(EXT) and not os.path.basename(p).startswith("._"):
            yield p, os.path.basename(p)


def from_files(paths):
    photos = []
    disagreements = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for path, name in expand(paths, temp_dir):
            try:
                img = load_rgb(path)
            except (OSError, ValueError):
                gr.Warning(f"사진을 읽을 수 없습니다. {name}")
                continue
            rf, cnn, rf_status = predict(img)
            photo = render_prediction(img, rf, cnn, rf_status), name
            photos.append(photo)
            if rf and cnn and rf[0] != cnn[0]:
                disagreements.append(photo)
    return photos, disagreements


with gr.Blocks(title="수어 알파벳 인식: RF vs CNN") as demo:
    gr.Markdown("# 수어 알파벳 인식: RF vs CNN")
    with gr.Tab("사진·zip 업로드"):
        f = gr.File(file_count="multiple", file_types=[*EXT, ".zip"], type="filepath", label="사진 여러 장 또는 zip (HEIC 포함)")
        with gr.Tab("전체"):
            all_photos = gr.Gallery(columns=3, height="auto", object_fit="contain", show_label=False)
        with gr.Tab("RF·CNN 예측 불일치"):
            disagreements = gr.Gallery(columns=3, height="auto", object_fit="contain", show_label=False)
    with gr.Tab("웹캠 실시간"):
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="웹캠")
            outs = [gr.Image(label="결과", interactive=False), gr.Label(label="RF (손 관절)"), gr.Label(label="CNN (이미지)")]
    f.change(from_files, f, [all_photos, disagreements])
    cam.stream(run, cam, outs, stream_every=1.0)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
