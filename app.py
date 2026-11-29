from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import pandas as pd
import streamlit as st

from recognizer import describe_gesture, train

BASE = Path(__file__).parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
TRANSLATIONS = {
    "Спасибо": "Рақмет", "Привет": "Сәлем", "Пока": "Сау бол",
    "Любовь": "Махаббат", "Как дела?": "Қалың қалай?",
    "Здравствуйте": "Сәлеметсіз бе",
}

@st.cache_resource
def classifier():
    return train(BASE / "signai_gestures.csv")

@st.cache_data
def model_bytes():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "hand.task"
        urlretrieve(MODEL_URL, path)
        return path.read_bytes()

def recognize(upload):
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes()), num_hands=2
    )
    rows = []
    index = 0
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("video" + Path(upload.name).suffix.lower())
        path.write_bytes(upload.getbuffer())
        video = cv2.VideoCapture(str(path))
        try:
            with vision.HandLandmarker.create_from_options(options) as detector:
                while True:
                    ok, frame = video.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    for hand, side in zip(result.hand_landmarks, result.handedness):
                        for point, landmark in enumerate(hand):
                            rows.append((index, side[0].category_name, point, landmark.x, landmark.y))
                    index += 1
        finally:
            video.release()
    if not index:
        raise ValueError("Видео не удалось прочитать. Попробуйте MP4.")
    if not rows:
        raise ValueError("Кисть не обнаружена. Проверьте, видна ли рука в кадре.")
    points = pd.DataFrame(rows, columns=["frame", "hand", "point", "x", "y"])
    return classifier().predict([describe_gesture(points)])[0]

st.set_page_config(page_title="SignAI", page_icon="👋")
st.title("SignAI")
st.write("Загрузите короткое видео, где один раз показан один из шести жестов.")
st.caption("Словарь: " + " · ".join(TRANSLATIONS))
clip = st.file_uploader("Видео с жестом", type=["mp4", "mov", "m4v", "webm"])
if st.button("Распознать", type="primary", disabled=clip is None):
    try:
        with st.spinner("Ищем руку и сравниваем движение с примерами…"):
            word = recognize(clip)
        st.subheader("Ближайший жест")
        st.success(f"{word} / {TRANSLATIONS[word]}")
    except ValueError as error:
        st.warning(str(error))
    except OSError as error:
        st.error(f"Не удалось открыть видео или загрузить модель MediaPipe. {error}")
