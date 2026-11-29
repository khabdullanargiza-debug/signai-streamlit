
import streamlit as st
import av
import cv2
import time
import secrets
import threading
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path
from collections import deque
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from recognizer import describe_gesture, train

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)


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
    "Здравствуйте": "Сәлеметсіз бе"
}


@st.cache_resource
def shared_rooms():
    return {}, threading.Lock()


@st.cache_resource
def load_classifier():
    return train(BASE / "signai_gestures (2).csv")


@st.cache_data
def load_detector_data():

    with TemporaryDirectory() as directory:

        path = Path(directory) / "hand.task"

        urlretrieve(MODEL_URL, path)

        return path.read_bytes()


def make_detector(data):

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=data
        ),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )

    return (
        mp.tasks.vision.HandLandmarker
        .create_from_options(options)
    )


def get_points(frame, detector, index):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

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


def predict_gesture(rows, model):

    if not rows:
        return None, 0

    points = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "hand",
            "point",
            "x",
            "y"
        ]
    )

    if points["frame"].nunique() < 5:
        return None, 0

    vector = describe_gesture(points).reshape(1, -1)

    probabilities = model.predict_proba(vector)[0]

    order = np.argsort(probabilities)[::-1]

    best = order[0]

    confidence = float(probabilities[best])

    second = (
        float(probabilities[order[1]])
        if len(order) > 1 else 0
    )

    if (
        confidence >= 0.65
        and confidence - second >= 0.20
    ):

        return str(model.classes_[best]), confidence

    return None, 0


def fit_frame(image):

    height, width = image.shape[:2]

    scale = min(640 / width, 480 / height)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    canvas = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    x = (640 - new_width) // 2
    y = (480 - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return canvas


class CallProcessor(VideoProcessorBase):

    def __init__(
        self,
        room,
        user,
        model,
        detector_data,
        rooms,
        lock
    ):

        self.room = room
        self.user = user

        self.rooms = rooms
        self.lock = lock

        self.model = model
        self.detector = make_detector(detector_data)

        self.history = deque()

        self.last_sample = 0
        self.last_prediction = 0
        self.last_hand = 0
        self.last_word_time = 0

        self.index = 0

        self.word = None
        self.confidence = 0


    def recv(self, frame):

        original = frame.to_ndarray(
            format="bgr24"
        )

        now = time.monotonic()

        # Распознавание жестов

        if now - self.last_sample >= 0.1:

            self.last_sample = now
            self.index += 1

            rows = get_points(
                original,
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

                    word, confidence = predict_gesture(
                        all_rows,
                        self.model
                    )

                    if word:

                        self.word = word

                        self.confidence = confidence

                        self.last_word_time = now

                except ValueError:
                    pass

        if now - self.last_word_time > 5:

            self.word = None
            self.confidence = 0

        image = fit_frame(original)

        # Передача видео и перевода

        with self.lock:

            for name in list(self.rooms):

                members = self.rooms[name]

                for uid in list(members):

                    if now - members[uid]["time"] > 15:

                        del members[uid]

                if not members:

                    del self.rooms[name]

            members = self.rooms.setdefault(
                self.room,
                {}
            )

            if (
                self.user not in members
                and len(members) >= 2
            ):

                other = None
                full = True

            else:

                full = False

                members[self.user] = {
                    "frame": image.copy(),
                    "time": now,
                    "word": self.word,
                    "confidence": self.confidence
                }

                other = next(
                    (
                        data["frame"].copy()
                        for uid, data in members.items()
                        if uid != self.user
                    ),
                    None
                )

        if other is None:

            other = np.zeros(
                (480, 640, 3),
                dtype=np.uint8
            )

            label = (
                "Room is full"
                if full
                else "Waiting for participant..."
            )

            cv2.putText(
                other,
                label,
                (35, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        cv2.putText(
            image,
            "You",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        combined = np.hstack(
            [image, other]
        )

        return av.VideoFrame.from_ndarray(
            combined,
            format="bgr24"
        )


    def on_ended(self):

        with self.lock:

            members = self.rooms.get(
                self.room,
                {}
            )

            members.pop(
                self.user,
                None
            )

            if not members:

                self.rooms.pop(
                    self.room,
                    None
                )


    def __del__(self):

        try:
            self.detector.close()
        except Exception:
            pass


def create_room():

    st.session_state["live_room"] = (
        secrets.token_hex(16)
    )


def show_live_call():

    st.subheader(
        "📹 Видеозвонок с ИИ-переводом"
    )

    st.write(
        "Общайтесь через видеосвязь "
        "и переводите жесты в реальном времени."
    )

    if "live_room" not in st.session_state:

        st.session_state.live_room = ""

    if "live_user" not in st.session_state:

        st.session_state.live_user = (
            secrets.token_hex(12)
        )

    st.button(
        "Создать комнату",
        type="primary",
        on_click=create_room
    )

    room = st.text_input(
        "Код комнаты",
        key="live_room"
    ).strip()

    if not room:

        st.info(
            "Создайте комнату или введите "
            "код собеседника."
        )

        return

    if (
        len(room) != 32
        or any(
            c not in "0123456789abcdef"
            for c in room
        )
    ):

        st.warning(
            "Введите корректный код комнаты."
        )

        return

    user = st.session_state.live_user

    st.success(
        "Комната готова к подключению"
    )

    st.code(
        room,
        language=None
    )

    st.info(
        "Отправьте код собеседнику. "
        "Он должен открыть SignAI, "
        "ввести этот код и нажать START."
    )

    st.caption(
        "Видео обрабатывается сервером SignAI. "
        "Не публикуйте код комнаты."
    )

    model = load_classifier()

    detector_data = load_detector_data()

    rooms, lock = shared_rooms()

    ctx = webrtc_streamer(
        key=f"live-call-{room}",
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
        video_processor_factory=lambda: CallProcessor(
            room,
            user,
            model,
            detector_data,
            rooms,
            lock
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=False
    )

    st.caption(
        "Слева — вы, справа — собеседник."
    )

    st.divider()

    st.subheader(
        "🤖 Автоматический перевод жестов"
    )

    @st.fragment(run_every="0.5s")
    def show_subtitles():

        if not ctx.state.playing:

            st.info(
                "Нажмите START для начала перевода."
            )

            return

        now = time.monotonic()

        with lock:

            members = rooms.get(room, {})

            own = members.get(user)

            connected = (
                own is not None
                and now - own["time"] <= 5
            )

            own_word = (
                own["word"]
                if connected else None
            )

            own_confidence = (
                own["confidence"]
                if connected else 0
            )

            other = next(
                (
                    data
                    for uid, data in members.items()
                    if uid != user
                    and now - data["time"] <= 5
                ),
                None
            ) if connected else None

            other_word = (
                other["word"]
                if other else None
            )

            other_confidence = (
                other["confidence"]
                if other else 0
            )

        if not connected:

            st.warning(
                "Ожидание подключения к комнате."
            )

        elif other:

            st.success(
                "Собеседник подключён"
            )

        else:

            st.info(
                "Ожидание собеседника..."
            )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Ваш жест")

            if own_word:

                st.success(own_word)

                st.write(
                    TRANSLATIONS.get(
                        own_word,
                        own_word
                    )
                )

                st.caption(
                    f"Оценка ИИ: {own_confidence:.1%}"
                )

            else:

                st.info(
                    "Покажите жест"
                )

        with col2:

            st.markdown(
                "### Жест собеседника"
            )

            if other_word:

                st.success(other_word)

                st.write(
                    TRANSLATIONS.get(
                        other_word,
                        other_word
                    )
                )

                st.caption(
                    f"Оценка ИИ: {other_confidence:.1%}"
                )

            else:

                st.info(
                    "Ожидание жеста"
                )

    show_subtitles()

    st.divider()

    st.caption(
        "ИИ распознаёт шесть изученных жестов. "
        "Результаты могут содержать ошибки. "
        "Передача звука пока не подключена."
    )
