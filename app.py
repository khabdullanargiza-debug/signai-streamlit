
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from collections import deque
import time
import threading

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from recognizer import describe_gesture, train

BASE = Path(__file__).parent

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

TRANSLATIONS = {
    "Спасибо": "Рақмет",
    "Привет": "Сәлем",
    "Пока": "Сау бол",
    "Любовь": "Махаббат",
    "Как дела?": "Қалың қалай?",
    "Здравствуйте": "Сәлеметсіз бе",
}


@st.cache_resource
def classifier():
    return train(BASE / "signai_gestures (2).csv")


@st.cache_data
def model_bytes():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "hand.task"
        urlretrieve(MODEL_URL, path)
        return path.read_bytes()


def make_detector(data):
    vision = mp.tasks.vision

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=data
        ),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )

    return vision.HandLandmarker.create_from_options(
        options
    )


def get_points(frame, detector, index):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = detector.detect(
        mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
    )

    rows = []

    for hand, side in zip(
        result.hand_landmarks,
        result.handedness
    ):
        for point, landmark in enumerate(hand):
            rows.append((
                index,
                side[0].category_name,
                point,
                landmark.x,
                landmark.y
            ))

    return rows


def predict_rows(rows, model):

    if not rows:
        raise ValueError("Рука не обнаружена.")

    points = pd.DataFrame(
        rows,
        columns=["frame", "hand", "point", "x", "y"]
    )

    detected_frames = points["frame"].nunique()

    if detected_frames < 5:
        raise ValueError("Недостаточно кадров с рукой.")

    vector = describe_gesture(points).reshape(1, -1)

    probabilities = model.predict_proba(vector)[0]

    order = np.argsort(probabilities)[::-1]

    best = order[0]

    word = model.classes_[best]

    confidence = float(probabilities[best])

    second = (
        float(probabilities[order[1]])
        if len(order) > 1 else 0
    )

    scores = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_, probabilities
        )
    }

    return word, confidence, second, scores, detected_frames


def recognize(upload):

    rows = []
    index = 0

    with TemporaryDirectory() as directory:

        path = Path(directory) / (
            "video" + Path(upload.name).suffix.lower()
        )

        path.write_bytes(upload.getbuffer())

        video = cv2.VideoCapture(str(path))

        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        try:
            with make_detector(model_bytes()) as detector:

                while True:
                    ok, frame = video.read()

                    if not ok:
                        break

                    rows.extend(
                        get_points(frame, detector, index)
                    )

                    index += 1

        finally:
            video.release()

    if not index:
        raise ValueError("Не удалось прочитать видео.")

    result = predict_rows(rows, classifier())

    return (*result, index)


class LiveRecognizer(VideoProcessorBase):

    def __init__(self, model, data):

        self.model = model
        self.detector = make_detector(data)

        self.history = deque()

        self.last_sample = 0
        self.last_prediction = 0
        self.last_hand = 0

        self.index = 0

        self.word = None
        self.confidence = 0

        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        now = time.monotonic()

        if now - self.last_sample >= 0.1:

            self.last_sample = now
            self.index += 1

            rows = get_points(
                image,
                self.detector,
                self.index
            )

            if rows:
                self.history.append((now, rows))
                self.last_hand = now

            while (
                self.history
                and now - self.history[0][0] > 3
            ):
                self.history.popleft()

            if now - self.last_hand > 0.8:

                self.history.clear()

                with self.lock:
                    self.word = None
                    self.confidence = 0

            if (
                len(self.history) >= 8
                and now - self.last_prediction >= 0.5
            ):

                self.last_prediction = now

                all_rows = [
                    row
                    for _, batch in self.history
                    for row in batch
                ]

                try:

                    word, confidence, second, _, _ = (
                        predict_rows(all_rows, self.model)
                    )

                    if (
                        confidence >= 0.65
                        and confidence - second >= 0.20
                    ):

                        with self.lock:
                            self.word = word
                            self.confidence = confidence

                    else:

                        with self.lock:
                            self.word = None
                            self.confidence = 0

                except ValueError:

                    with self.lock:
                        self.word = None
                        self.confidence = 0

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def get_result(self):

        with self.lock:
            return self.word, self.confidence

    def __del__(self):

        try:
            self.detector.close()
        except Exception:
            pass


st.set_page_config(
    page_title="SignAI",
    page_icon="👋"
)

st.title("👋 SignAI")

st.write(
    "Переводчик жестового языка "
    "на основе искусственного интеллекта."
)

mode = st.radio(
    "Выберите режим",
    ["Загрузка видео", "Живая камера"],
    horizontal=True
)

st.caption(
    "Словарь: " + " · ".join(TRANSLATIONS)
)


if mode == "Загрузка видео":

    st.subheader("Загрузите видео с жестом")

    clip = st.file_uploader(
        "Видео",
        type=["mp4", "mov", "m4v", "webm"]
    )

    if st.button(
        "Распознать",
        type="primary",
        disabled=clip is None
    ):

        try:

            with st.spinner("Распознаём жест..."):

                (
                    word,
                    confidence,
                    second,
                    scores,
                    detected_frames,
                    total_frames
                ) = recognize(clip)

            st.subheader("Результат распознавания")

            if (
                confidence >= 0.65
                and confidence - second >= 0.20
            ):

                st.success("Жест распознан")

                col1, col2 = st.columns(2)

                with col1:
                    st.caption("Русский")
                    st.header(word)

                with col2:
                    st.caption("Қазақша")
                    st.header(
                        TRANSLATIONS.get(word, word)
                    )

            else:

                st.warning(
                    "Не удалось уверенно распознать жест."
                )

            with st.expander(
                "Подробности распознавания"
            ):

                st.write(
                    f"Кадров с рукой: "
                    f"{detected_frames} из {total_frames}"
                )

                st.write(
                    f"Оценка классификатора: "
                    f"{confidence:.1%}"
                )

                for label, score in sorted(
                    scores.items(),
                    key=lambda item: item[1],
                    reverse=True
                ):

                    st.write(f"{label}: {score:.1%}")
                    st.progress(float(score))

        except Exception as error:
            st.error(str(error))


elif mode == "Живая камера":

    st.subheader("Распознавание в реальном времени")

    st.info(
        "Нажмите START, разрешите доступ "
        "к камере и покажите один жест."
    )

    model = classifier()
    data = model_bytes()

    ctx = webrtc_streamer(
        key="signai-live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },
        video_processor_factory=lambda: LiveRecognizer(
            model, data
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=False
    )

    st.subheader("Перевод жеста")

    @st.fragment(run_every="0.5s")
    def live_result():

        processor = ctx.video_processor

        if ctx.state.playing and processor is not None:

            word, confidence = processor.get_result()

            if word:

                st.success("Жест распознан")

                col1, col2 = st.columns(2)

                with col1:
                    st.caption("Русский")
                    st.header(word)

                with col2:
                    st.caption("Қазақша")
                    st.header(
                        TRANSLATIONS.get(word, word)
                    )

                st.caption(
                    f"Оценка классификатора: "
                    f"{confidence:.1%}"
                )

                st.progress(float(confidence))

            else:
                st.info("Покажите жест перед камерой.")

        else:

            st.info("Включите камеру для распознавания.")

    live_result()


st.divider()

st.caption(
    "SignAI · QUADRA AI · КТ3"
)
