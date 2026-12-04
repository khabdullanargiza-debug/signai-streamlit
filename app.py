import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from urllib.parse import quote
from collections import deque

import time
import threading
import asyncio
import io
import base64
import re

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import edge_tts
import speech_recognition as sr

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from recognizer import describe_gesture, train
from live_call import show_live_call


# НАСТРОЙКИ ПРИЛОЖЕНИЯ

st.set_page_config(
    page_title="SignAI — Общение без барьеров",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ДИЗАЙН SIGNAI

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FC;
    color: #20243C;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #20243C !important;
    font-weight: 700;
}

p, label {
    color: #41465D;
}

.stButton > button {
    width: 100%;
    min-height: 52px;
    border-radius: 14px;
    font-weight: 600;
    border: 1px solid #DADDF0;
    background-color: #FFFFFF;
    color: #41465D;
}

.stButton > button[kind="primary"] {
    background-color: #6255D9;
    color: #FFFFFF !important;
    border: none;
}

.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    border-color: #6255D9;
    color: #6255D9;
}

.stButton > button[kind="primary"]:hover {
    background-color: #5143C4;
    color: #FFFFFF !important;
}

.stLinkButton > a {
    border-radius: 12px;
    font-weight: 600;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF;
    border: 2px dashed #C6C6EB;
    border-radius: 16px;
}

[data-testid="stAlert"] {
    border-radius: 14px;
}

[data-testid="stProgress"] {
    border-radius: 10px;
}

[data-testid="stExpander"] {
    border-radius: 14px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px;
}

.signai-hero {
    background: linear-gradient(
        125deg,
        #4338A8,
        #7765E6
    );
    padding: 36px;
    border-radius: 24px;
    margin-bottom: 24px;
    color: white;
}

.signai-logo {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.signai-tag {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 12px;
    margin-top: 15px;
    color: white;
}

.signai-title {
    font-size: 32px;
    font-weight: 750;
    margin-top: 22px;
    margin-bottom: 10px;
    color: white;
}

.signai-description {
    font-size: 16px;
    line-height: 1.6;
    color: #F0EEFF;
    max-width: 700px;
}

.signai-section {
    padding: 20px 0 8px 0;
    font-size: 23px;
    font-weight: 700;
    color: #20243C;
}

.signai-footer {
    text-align: center;
    padding-top: 20px;
    color: #80859D;
    font-size: 13px;
    line-height: 1.8;
}

@media (max-width: 600px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .signai-hero {
        padding: 24px;
        border-radius: 18px;
    }

    .signai-logo {
        font-size: 28px;
    }

    .signai-title {
        font-size: 24px;
    }

    .signai-description {
        font-size: 14px;
    }
}

@media (prefers-color-scheme: dark) {
    .stApp {
        background-color: #F5F7FC;
    }
}

</style>
""", unsafe_allow_html=True)


# ФАЙЛЫ И МОДЕЛЬ

BASE = Path(__file__).parent

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

GITHUB_RAW = (
    "https://raw.githubusercontent.com/"
    "khabdullanargiza-debug/signai-streamlit/main/"
)

TRANSLATIONS = {
    "Спасибо": "Рақмет",
    "Привет": "Сәлем",
    "Пока": "Сау бол",
    "Любовь": "Махаббат",
    "Как дела?": "Қалың қалай?",
    "Здравствуйте": "Сәлеметсіз бе"
}

LESSONS = {
    "Спасибо": "spasibo[1].mp4",
    "Привет": "privet[1].mp4",
    "Пока": "poka[1].mp4",
    "Любовь": "love[1].mp4",
    "Как дела?": "kak_dela[1].mp4",
    "Здравствуйте": "zdravstvuyte[1].mp4"
}


@st.cache_resource
def classifier():

    return train(
        BASE / "signai_gestures (2).csv"
    )


@st.cache_data
def model_bytes():

    with TemporaryDirectory() as directory:

        path = Path(directory) / "hand.task"

        urlretrieve(MODEL_URL, path)

        return path.read_bytes()


# ОБУЧАЮЩИЕ ВИДЕО

def show_lesson_video(filename):

    url = GITHUB_RAW + quote(
        filename,
        safe=""
    )

    path = BASE / filename

    fallback = ""

    if path.exists():

        encoded = base64.b64encode(
            path.read_bytes()
        ).decode("ascii")

        fallback = (
            "data:video/mp4;base64," + encoded
        )

    components.html(
        f"""
        <html>
        <body style="margin:0;">

            <video
                id="lesson"
                controls
                playsinline
                preload="metadata"
                style="
                    width:100%;
                    height:400px;
                    background:#111;
                    border-radius:16px;
                    object-fit:contain;
                ">
            </video>

            <script>

                const video =
                    document.getElementById("lesson");

                const fallback = "{fallback}";

                let retried = false;

                video.addEventListener("error", () => {{

                    if (!retried && fallback) {{

                        retried = true;
                        video.src = fallback;
                        video.load();

                    }}

                }});

                video.src = "{url}";
                video.load();

            </script>

        </body>
        </html>
        """,
        height=415
    )

    st.link_button(
        "Открыть видео отдельно",
        url
    )


# ОЗВУЧИВАНИЕ

async def generate_audio(text, voice):

    communicate = edge_tts.Communicate(
        text,
        voice
    )

    audio = bytearray()

    async for chunk in communicate.stream():

        if chunk["type"] == "audio":

            audio.extend(chunk["data"])

    return bytes(audio)


def voice_panel(word, key):

    language = st.radio(
        "Язык озвучивания",
        ["Русский", "Қазақша"],
        horizontal=True,
        key=f"language_{key}"
    )

    if language == "Русский":

        text = word
        voice = "ru-RU-SvetlanaNeural"

    else:

        text = TRANSLATIONS.get(
            word,
            word
        )

        voice = "kk-KZ-AigulNeural"

    if st.button(
        "🔊 Озвучить перевод",
        key=f"speak_{key}"
    ):

        try:

            audio = asyncio.run(
                generate_audio(text, voice)
            )

            if not audio:

                raise ValueError(
                    "Не удалось создать аудиозапись."
                )

            st.session_state[f"audio_{key}"] = (
                audio,
                text
            )

        except Exception as error:

            st.warning(
                f"Озвучивание недоступно: {error}"
            )

    saved = st.session_state.get(
        f"audio_{key}"
    )

    if saved and saved[1] == text:

        st.caption(
            f"Озвучено: {saved[1]}"
        )

        st.audio(
            saved[0],
            format="audio/mp3"
        )


# РАСПОЗНАВАНИЕ ЖЕСТОВ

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


def predict_rows(rows, model):

    if not rows:

        raise ValueError(
            "Рука не обнаружена."
        )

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

    detected_frames = points["frame"].nunique()

    if detected_frames < 5:

        raise ValueError(
            "Недостаточно кадров с рукой."
        )

    vector = describe_gesture(
        points
    ).reshape(1, -1)

    probabilities = model.predict_proba(
        vector
    )[0]

    order = np.argsort(
        probabilities
    )[::-1]

    best = order[0]

    word = str(model.classes_[best])

    confidence = float(
        probabilities[best]
    )

    second = (
        float(probabilities[order[1]])
        if len(order) > 1 else 0
    )

    scores = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return (
        word,
        confidence,
        second,
        scores,
        detected_frames
    )


def recognize(upload):

    rows = []
    index = 0

    with TemporaryDirectory() as directory:

        path = Path(directory) / (
            "video"
            + Path(upload.name).suffix.lower()
        )

        path.write_bytes(
            upload.getbuffer()
        )

        video = cv2.VideoCapture(
            str(path)
        )

        if hasattr(
            cv2,
            "CAP_PROP_ORIENTATION_AUTO"
        ):

            video.set(
                cv2.CAP_PROP_ORIENTATION_AUTO,
                1
            )

        try:

            with make_detector(
                model_bytes()
            ) as detector:

                while True:

                    ok, frame = video.read()

                    if not ok:
                        break

                    rows.extend(
                        get_points(
                            frame,
                            detector,
                            index
                        )
                    )

                    index += 1

        finally:

            video.release()

    if not index:

        raise ValueError(
            "Не удалось прочитать видео."
        )

    result = predict_rows(
        rows,
        classifier()
    )

    return (*result, index)


# ЖИВАЯ КАМЕРА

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

        image = frame.to_ndarray(
            format="bgr24"
        )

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

                self.history.append(
                    (now, rows)
                )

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

                    (
                        word,
                        confidence,
                        second,
                        _,
                        _
                    ) = predict_rows(
                        all_rows,
                        self.model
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

            return (
                self.word,
                self.confidence
            )


    def __del__(self):

        try:

            self.detector.close()

        except Exception:

            pass


# ОТОБРАЖЕНИЕ ПЕРЕВОДА

def show_translation(word, confidence):

    st.success(
        "Жест успешно распознан"
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.caption("РУССКИЙ")

            st.header(word)

    with col2:

        with st.container(border=True):

            st.caption("ҚАЗАҚША")

            st.header(
                TRANSLATIONS.get(
                    word,
                    word
                )
            )

    st.caption(
        f"Оценка уверенности ИИ: {confidence:.1%}"
    )

    st.progress(
        float(confidence)
    )


# НАВИГАЦИЯ И ПРИГЛАШЕНИЯ

invited_room = st.query_params.get(
    "room",
    ""
)

if "signai_mode" not in st.session_state:

    if re.fullmatch(
        r"[a-f0-9]{32}",
        invited_room
    ):

        st.session_state.signai_mode = (
            "Видеозвонок"
        )

    else:

        st.session_state.signai_mode = (
            "Главная"
        )

if "last_word" not in st.session_state:

    st.session_state.last_word = None


def change_mode(mode):

    st.session_state.signai_mode = mode


# ИСПРАВЛЕННАЯ ШАПКА САЙТА

st.markdown(
    '<div class="signai-hero">'
    '<div class="signai-logo">👋 SignAI</div>'
    '<div class="signai-tag">'
    'QUADRA AI · ИСКУССТВЕННЫЙ ИНТЕЛЛЕКТ'
    '</div>'
    '<div class="signai-title">'
    'Общение без барьеров'
    '</div>'
    '<div class="signai-description">'
    'Распознавайте жестовый язык, общайтесь '
    'по видеосвязи и изучайте новые жесты '
    'с помощью искусственного интеллекта.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ГЛАВНОЕ МЕНЮ

mode = st.session_state.signai_mode

navigation = [
    ("🏠 Главная", "Главная"),
    ("📹 Видеозвонок", "Видеозвонок"),
    ("📷 Камера", "Живая камера"),
    ("📁 Видео", "Загрузка видео"),
    ("💬 Общение", "Общение"),
    ("📚 Обучение", "Обучение"),
    ("🤖 Консультация с ИИ", "Консультация с ИИ")
]

nav_cols = st.columns(3)

for i, (label, target) in enumerate(navigation):

    with nav_cols[i % 3]:

        st.button(
            label,
            key=f"nav_{i}",
            type=(
                "primary"
                if mode == target
                else "secondary"
            ),
            on_click=change_mode,
            args=(target,),
            use_container_width=True
        )

st.divider()


# ГЛАВНАЯ СТРАНИЦА

if mode == "Главная":

    st.subheader(
        "Возможности SignAI"
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📹 Видеозвонок")

            st.write(
                "Общайтесь с собеседником "
                "и получайте автоматический "
                "перевод жестов во время звонка."
            )

            st.button(
                "Начать видеозвонок",
                key="home_call",
                type="primary",
                on_click=change_mode,
                args=("Видеозвонок",)
            )

        with st.container(border=True):

            st.markdown("### 📁 Загрузка видео")

            st.write(
                "Загрузите запись жеста "
                "и получите перевод на русский "
                "и казахский языки."
            )

            st.button(
                "Загрузить видео",
                key="home_upload",
                on_click=change_mode,
                args=("Загрузка видео",)
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 📷 Живая камера")

            st.write(
                "Показывайте жесты перед камерой "
                "и получайте перевод "
                "в реальном времени."
            )

            st.button(
                "Открыть камеру",
                key="home_camera",
                on_click=change_mode,
                args=("Живая камера",)
            )

        with st.container(border=True):

            st.markdown("### 📚 Обучение")

            st.write(
                "Смотрите обучающие видео, "
                "повторяйте жесты и проверяйте "
                "свои знания."
            )

            st.button(
                "Начать обучение",
                key="home_lessons",
                on_click=change_mode,
                args=("Обучение",)
            )

    with st.container(border=True):

        st.markdown(
            "### 💬 Двустороннее общение"
        )

        st.write(
            "Преобразовывайте речь в текст, "
            "озвучивайте распознанные жесты "
            "и показывайте текстовые ответы."
        )

        st.button(
            "Начать общение",
            key="home_chat",
            on_click=change_mode,
            args=("Общение",)
        )

    st.divider()

    st.subheader(
        "Что умеет распознавать SignAI?"
    )

    for word, translation in TRANSLATIONS.items():

        st.write(
            f"• {word} — {translation}"
        )

    st.info(
        "SignAI — учебный MVP. "
        "На данный момент модель обучена "
        "распознаванию шести жестов."
    )


# РАЗДЕЛ 1. ЗАГРУЗКА ВИДЕО

elif mode == "Загрузка видео":

    st.header(
        "📁 Распознавание видео"
    )

    st.write(
        "Загрузите короткую видеозапись "
        "с одним жестом из словаря SignAI."
    )

    st.caption(
        "Доступные жесты: "
        + " · ".join(TRANSLATIONS)
    )

    clip = st.file_uploader(
        "Выберите видео",
        type=[
            "mp4",
            "mov",
            "m4v",
            "webm"
        ]
    )

    if st.button(
        "✨ Распознать жест",
        type="primary",
        disabled=clip is None
    ):

        st.session_state.pop(
            "video_result",
            None
        )

        st.session_state.pop(
            "audio_video",
            None
        )

        try:

            with st.spinner(
                "ИИ анализирует видео..."
            ):

                st.session_state.video_result = (
                    recognize(clip)
                )

        except Exception as error:

            st.error(str(error))

    result = st.session_state.get(
        "video_result"
    )

    if result:

        (
            word,
            confidence,
            second,
            scores,
            detected_frames,
            total_frames
        ) = result

        st.subheader(
            "Результат распознавания"
        )

        if (
            confidence >= 0.65
            and confidence - second >= 0.20
        ):

            st.session_state.last_word = word

            show_translation(
                word,
                confidence
            )

            voice_panel(
                word,
                "video"
            )

        else:

            st.warning(
                "Не удалось уверенно распознать "
                "жест. Попробуйте другое видео."
            )

        with st.expander(
            "Подробности работы ИИ"
        ):

            st.write(
                f"Кадров с рукой: "
                f"{detected_frames} "
                f"из {total_frames}"
            )

            for label, score in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            ):

                st.write(
                    f"{label}: {score:.1%}"
                )

                st.progress(
                    float(score)
                )


# РАЗДЕЛ 2. ЖИВАЯ КАМЕРА

elif mode == "Живая камера":

    st.header(
        "📷 Перевод в реальном времени"
    )

    st.info(
        "Нажмите START, разрешите доступ "
        "к камере и покажите один жест."
    )

    st.caption(
        "Доступные жесты: "
        + " · ".join(TRANSLATIONS)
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
            model,
            data
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=False
    )

    st.subheader(
        "🤖 Перевод жеста"
    )

    @st.fragment(run_every="0.5s")
    def live_result():

        processor = ctx.video_processor

        if (
            ctx.state.playing
            and processor is not None
        ):

            word, confidence = (
                processor.get_result()
            )

            if word:

                st.session_state.last_word = word

                show_translation(
                    word,
                    confidence
                )

            else:

                st.info(
                    "Покажите жест перед камерой."
                )

        else:

            st.info(
                "Включите камеру "
                "для распознавания."
            )

    live_result()

    st.divider()

    @st.fragment(run_every="1s")
    def live_voice():

        word = st.session_state.last_word

        if word:

            st.caption(
                f"Последний распознанный жест: "
                f"{word}"
            )

            voice_panel(
                word,
                "live"
            )

    live_voice()


# РАЗДЕЛ 3. ОБЩЕНИЕ

elif mode == "Общение":

    st.header(
        "💬 Двустороннее общение"
    )

    st.write(
        "Общайтесь с помощью жестов, "
        "голоса и текстовых сообщений."
    )

    with st.container(border=True):

        st.subheader(
            "👋 Перевод жеста"
        )

        if st.session_state.last_word:

            word = st.session_state.last_word

            st.caption(
                "Последний распознанный жест"
            )

            st.header(
                f"{word} / "
                f"{TRANSLATIONS.get(word, word)}"
            )

            voice_panel(
                word,
                "communication"
            )

        else:

            st.info(
                "Сначала распознайте жест "
                "через камеру или видео."
            )

    with st.container(border=True):

        st.subheader(
            "🎙️ Голосовой ответ"
        )

        speech_language = st.radio(
            "Язык собеседника",
            ["Русский", "Қазақша"],
            horizontal=True
        )

        st.caption(
            "При распознавании запись "
            "отправляется в онлайн-сервис Google."
        )

        audio_recording = st.audio_input(
            "Запишите голосовой ответ"
        )

        if st.button(
            "Преобразовать речь в текст",
            disabled=audio_recording is None
        ):

            st.session_state.pop(
                "speech_text",
                None
            )

            try:

                recognizer = sr.Recognizer()

                with sr.AudioFile(
                    io.BytesIO(
                        audio_recording.getvalue()
                    )
                ) as source:

                    recorded_audio = (
                        recognizer.record(source)
                    )

                language_code = (
                    "ru-RU"
                    if speech_language == "Русский"
                    else "kk-KZ"
                )

                with st.spinner(
                    "Распознаём речь..."
                ):

                    text = recognizer.recognize_google(
                        recorded_audio,
                        language=language_code
                    )

                st.session_state.speech_text = text

            except sr.UnknownValueError:

                st.warning(
                    "Не удалось разобрать речь. "
                    "Попробуйте ещё раз."
                )

            except Exception as error:

                st.warning(
                    f"Распознавание недоступно: "
                    f"{error}"
                )

        if st.session_state.get(
            "speech_text"
        ):

            st.success(
                "Речь успешно распознана"
            )

            st.header(
                st.session_state.speech_text
            )

    with st.container(border=True):

        st.subheader(
            "⌨️ Текстовый ответ"
        )

        message = st.text_area(
            "Напишите ответ собеседнику",
            placeholder="Введите сообщение..."
        )

        if st.button(
            "Показать ответ",
            type="primary",
            disabled=not message.strip()
        ):

            st.session_state.reply_text = message

        if st.session_state.get(
            "reply_text"
        ):

            st.caption(
                "Ответ собеседника"
            )

            st.header(
                st.session_state.reply_text
            )


# РАЗДЕЛ 4. ОБУЧЕНИЕ

elif mode == "Обучение":

    st.header(
        "📚 Изучение жестового языка"
    )

    st.write(
        "Посмотрите обучающее видео, "
        "повторите жест и проверьте "
        "свои знания с помощью ИИ."
    )

    if "completed_lessons" not in st.session_state:

        st.session_state.completed_lessons = set()

    completed = (
        st.session_state.completed_lessons
    )

    with st.container(border=True):

        st.subheader(
            "Ваш прогресс"
        )

        st.metric(
            "Пройдено уроков",
            f"{len(completed)} / {len(LESSONS)}"
        )

        st.progress(
            len(completed) / len(LESSONS)
        )

    selected = st.selectbox(
        "Выберите жест для изучения",
        list(LESSONS.keys())
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.caption("РУССКИЙ")

            st.header(selected)

    with col2:

        with st.container(border=True):

            st.caption("ҚАЗАҚША")

            st.header(
                TRANSLATIONS[selected]
            )

    st.subheader(
        "🎬 Обучающее видео"
    )

    show_lesson_video(
        LESSONS[selected]
    )

    voice_panel(
        selected,
        "lesson"
    )

    st.divider()

    st.subheader(
        "🎯 Проверь себя"
    )

    st.write(
        "Повторите изученный жест, "
        "запишите видео и загрузите "
        "его для проверки."
    )

    practice = st.file_uploader(
        "Загрузите свой жест",
        type=[
            "mp4",
            "mov",
            "m4v",
            "webm"
        ],
        key=f"practice_{selected}"
    )

    if st.button(
        "Проверить мой жест",
        type="primary",
        disabled=practice is None
    ):

        try:

            with st.spinner(
                "Проверяем жест..."
            ):

                (
                    word,
                    confidence,
                    second,
                    _,
                    _,
                    _
                ) = recognize(practice)

            if (
                confidence >= 0.65
                and confidence - second >= 0.20
            ):

                if word == selected:

                    st.session_state.completed_lessons.add(
                        selected
                    )

                    st.success(
                        "Отлично! Вы правильно "
                        "выполнили изучаемый жест!"
                    )

                    st.balloons()

                else:

                    st.warning(
                        f"Модель распознала: {word}. "
                        "Посмотрите урок "
                        "и попробуйте ещё раз."
                    )

                st.caption(
                    f"Оценка ИИ: "
                    f"{confidence:.1%}"
                )

            else:

                st.info(
                    "Не удалось уверенно "
                    "распознать жест. "
                    "Попробуйте ещё раз."
                )

        except Exception as error:

            st.warning(
                str(error)
            )

    st.divider()

    st.subheader(
        "🏆 Ваши результаты"
    )

    for word in LESSONS:

        if word in completed:

            st.write(
                f"✅ {word} — "
                f"{TRANSLATIONS[word]}"
            )

        else:

            st.write(
                f"⬜ {word} — "
                f"{TRANSLATIONS[word]}"
            )

    if len(completed) == len(LESSONS):

        st.success(
            "Поздравляем! Вы прошли "
            "все уроки SignAI!"
        )

    if st.button(
        "Начать обучение заново"
    ):

        st.session_state.completed_lessons = set()

        st.rerun()


# РАЗДЕЛ 5. ВИДЕОЗВОНОК

elif mode == "Видеозвонок":

    st.info("Создайте комнату, отправьте ссылку собеседнику и после его подключения покажите жест в камеру.")
    show_live_call()


elif mode == "Консультация с ИИ":
    st.header("🤖 Консультация с ИИ")
    with st.form("signai_consultation"):
        question = st.text_area(
            "Ваш вопрос о SignAI",
            placeholder="Например, как пригласить собеседника в видеозвонок?",
            max_chars=1500,
        )
        submitted = st.form_submit_button("Спросить ИИ")

    if submitted and not question.strip():
        st.warning("Введите вопрос.")
    elif submitted:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except (FileNotFoundError, KeyError):
            st.warning("Для запуска консультации добавьте GEMINI_API_KEY в Secrets приложения.")
        else:
            payload = {
                "systemInstruction": {"parts": [{"text": (
                    "Ты помощник по SignAI. Отвечай кратко на языке пользователя. "
                    "SignAI распознаёт шесть учебных жестов, переводит их на русский и "
                    "казахский и поддерживает видеозвонки, живую камеру, загрузку видео "
                    "и обучение. Для звонка создай комнату и отправь ссылку собеседнику, "
                    "либо введи полученный код комнаты. После подключения покажи жест "
                    "в камеру. Не выдумывай функции и шаги интерфейса."
                )}]},
                "contents": [{"parts": [{"text": question.strip()}]}],
            }
            request = Request(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                method="POST",
            )
            try:
                with st.spinner("Готовлю ответ…"):
                    with urlopen(request, timeout=25) as response:
                        result = json.load(response)
                candidates = result.get("candidates", [])
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                answer = "\n".join(part["text"] for part in parts if part.get("text") and not part.get("thought"))
                if answer:
                    st.markdown(answer)
                else:
                    st.warning("Ответ не получен. Попробуйте переформулировать вопрос.")
            except HTTPError as error:
                st.error(f"Gemini отклонил запрос. Код ошибки HTTP {error.code}.")
                       except (OSError, ValueError) as error:
                st.error(f"Не удалось получить ответ от Gemini. Тип ошибки: {type(error).__name__}.")


# ИСПРАВЛЕННАЯ НИЖНЯЯ ЧАСТЬ САЙТА

st.divider()

st.markdown(
    '<div class="signai-footer">'
    '<strong>SignAI — Общение без барьеров</strong>'
    '<br>'
    'QUADRA AI · КазГАСА · 2026'
    '<br>'
    'Учебный проект по искусственному интеллекту'
    '<br>'
    'Результаты распознавания могут содержать ошибки.'
    '</div>',
    unsafe_allow_html=True
)
