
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
from video_call import show_video_call
from live_call import show_live_call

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
    "Здравствуйте": "Сәлеметсіз бе",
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
    return train(BASE / "signai_gestures (2).csv")


@st.cache_data
def model_bytes():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "hand.task"
        urlretrieve(MODEL_URL, path)
        return path.read_bytes()


def show_lesson_video(filename):

    url = GITHUB_RAW + quote(filename, safe="")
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
                    height:440px;
                    background:#111;
                    border-radius:14px;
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
        height=455
    )

    st.link_button(
        "Открыть видео отдельно",
        url
    )


async def generate_audio(text, voice):

    communicate = edge_tts.Communicate(text, voice)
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
        text = TRANSLATIONS.get(word, word)
        voice = "kk-KZ-AigulNeural"

    if st.button(
        "🔊 Озвучить перевод",
        key=f"speak_{key}"
    ):
        try:

            audio = asyncio.run(
                generate_audio(text, voice)
            )

            st.session_state[f"audio_{key}"] = (
                audio, text
            )

        except Exception as error:
            st.warning(
                f"Озвучивание недоступно: {error}"
            )

    saved = st.session_state.get(f"audio_{key}")

    if saved and saved[1] == text:
        st.caption(f"Озвучено: {saved[1]}")
        st.audio(saved[0], format="audio/mp3")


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
        frame, cv2.COLOR_BGR2RGB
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
        raise ValueError("Рука не обнаружена.")

    points = pd.DataFrame(
        rows,
        columns=["frame", "hand", "point", "x", "y"]
    )

    detected_frames = points["frame"].nunique()

    if detected_frames < 5:
        raise ValueError(
            "Недостаточно кадров с рукой."
        )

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


def show_translation(word, confidence):

    st.success("Жест распознан")

    col1, col2 = st.columns(2)

    with col1:
        st.caption("Русский")
        st.header(word)

    with col2:
        st.caption("Қазақша")
        st.header(TRANSLATIONS.get(word, word))

    st.caption(
        f"Оценка классификатора: {confidence:.1%}"
    )


st.set_page_config(
    page_title="SignAI",
    page_icon="👋"
)

st.title("👋 SignAI")

st.write(
    "ИИ-переводчик жестового языка"
)

mode = st.radio(
    "Выберите режим",
    [
        "Загрузка видео",
        "Живая камера",
        "Общение",
        "Обучение",
        "Видеозвонок",
        "Видеозвонок SignAI"
    ],
    horizontal=True
)

st.caption(
    "Словарь: " + " · ".join(TRANSLATIONS)
)

if "last_word" not in st.session_state:
    st.session_state.last_word = None


# РЕЖИМ 1. ЗАГРУЗКА ВИДЕО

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

        st.session_state.pop("video_result", None)
        st.session_state.pop("audio_video", None)

        try:

            with st.spinner("Распознаём жест..."):
                st.session_state.video_result = (
                    recognize(clip)
                )

        except Exception as error:
            st.error(str(error))

    result = st.session_state.get("video_result")

    if result:

        (
            word,
            confidence,
            second,
            scores,
            detected_frames,
            total_frames
        ) = result

        st.subheader("Результат распознавания")

        if (
            confidence >= 0.65
            and confidence - second >= 0.20
        ):

            st.session_state.last_word = word

            show_translation(word, confidence)

            voice_panel(word, "video")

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

            for label, score in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            ):
                st.write(f"{label}: {score:.1%}")
                st.progress(float(score))


# РЕЖИМ 2. ЖИВАЯ КАМЕРА

elif mode == "Живая камера":

    st.subheader(
        "Распознавание в реальном времени"
    )

    st.info(
        "Нажмите START и разрешите доступ к камере. "
        "Покажите один жест."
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

                st.session_state.last_word = word

                show_translation(word, confidence)

                st.progress(float(confidence))

            else:

                st.info(
                    "Покажите жест перед камерой."
                )

        else:

            st.info(
                "Включите камеру для распознавания."
            )

    live_result()

    @st.fragment(run_every="1s")
    def live_voice():

        word = st.session_state.last_word

        if word:

            st.caption(
                f"Последний распознанный жест: {word}"
            )

            voice_panel(word, "live")

    live_voice()


# РЕЖИМ 3. ОБЩЕНИЕ

elif mode == "Общение":

    st.subheader("Двустороннее общение")

    if st.session_state.last_word:

        word = st.session_state.last_word

        st.caption("Последний распознанный жест")

        st.header(
            f"{word} / {TRANSLATIONS.get(word, word)}"
        )

        voice_panel(word, "communication")

    else:

        st.info(
            "Сначала распознайте жест через камеру "
            "или загруженное видео."
        )

    st.divider()

    st.subheader("🎙️ Голосовой ответ")

    speech_language = st.radio(
        "Язык собеседника",
        ["Русский", "Қазақша"],
        horizontal=True
    )

    st.caption(
        "При распознавании запись отправляется "
        "в онлайн-сервис Google."
    )

    audio_recording = st.audio_input(
        "Запишите ответ собеседника"
    )

    if st.button(
        "Преобразовать речь в текст",
        disabled=audio_recording is None
    ):

        st.session_state.pop("speech_text", None)

        try:

            recognizer = sr.Recognizer()

            with sr.AudioFile(
                io.BytesIO(audio_recording.getvalue())
            ) as source:

                recorded_audio = recognizer.record(source)

            language_code = (
                "ru-RU"
                if speech_language == "Русский"
                else "kk-KZ"
            )

            with st.spinner("Распознаём речь..."):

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
                f"Распознавание речи недоступно: {error}"
            )

    if st.session_state.get("speech_text"):

        st.success("Речь распознана")

        st.header(st.session_state.speech_text)

    st.divider()

    st.subheader("⌨️ Текстовый ответ")

    message = st.text_area(
        "Напишите ответ собеседнику"
    )

    if st.button(
        "Показать ответ",
        disabled=not message.strip()
    ):

        st.session_state.reply_text = message

    if st.session_state.get("reply_text"):

        st.caption("Ответ собеседника")

        st.header(st.session_state.reply_text)


# РЕЖИМ 4. ОБУЧЕНИЕ

elif mode == "Обучение":

    st.subheader("📚 Изучение жестового языка")

    st.write(
        "Выберите жест, посмотрите обучающее видео "
        "и попробуйте повторить движение."
    )

    if "completed_lessons" not in st.session_state:
        st.session_state.completed_lessons = set()

    completed = st.session_state.completed_lessons

    st.caption(
        f"Пройдено уроков: {len(completed)} из 6"
    )

    st.progress(len(completed) / 6)

    selected = st.selectbox(
        "Выберите жест для изучения",
        list(LESSONS.keys())
    )

    col1, col2 = st.columns(2)

    with col1:
        st.caption("Русский")
        st.header(selected)

    with col2:
        st.caption("Қазақша")
        st.header(TRANSLATIONS[selected])

    st.subheader("Обучающее видео")

    show_lesson_video(LESSONS[selected])

    voice_panel(selected, "lesson")

    st.divider()

    st.subheader("🎯 Проверь себя")

    st.write(
        "Повторите изученный жест, запишите видео "
        "и загрузите его для проверки."
    )

    practice = st.file_uploader(
        "Загрузите свой жест",
        type=["mp4", "mov", "m4v", "webm"],
        key=f"practice_{selected}"
    )

    if st.button(
        "Проверить мой жест",
        type="primary",
        disabled=practice is None
    ):

        try:

            with st.spinner("Проверяем жест..."):

                word, confidence, second, _, _, _ = (
                    recognize(practice)
                )

            if (
                confidence >= 0.65
                and confidence - second >= 0.20
            ):

                if word == selected:

                    st.success(
                        "Отлично! Модель распознала "
                        "изучаемый жест!"
                    )

                    st.session_state.completed_lessons.add(
                        selected
                    )

                    st.balloons()

                else:

                    st.warning(
                        f"Модель распознала: {word}. "
                        "Посмотрите урок и попробуйте снова."
                    )

                st.caption(
                    f"Оценка классификатора: "
                    f"{confidence:.1%}"
                )

            else:

                st.info(
                    "Не удалось уверенно определить жест. "
                    "Попробуйте ещё раз."
                )

        except Exception as error:

            st.warning(str(error))

    st.divider()

    st.subheader("Ваши результаты")

    for word in LESSONS:

        if word in completed:
            st.write(f"✅ {word} — {TRANSLATIONS[word]}")
        else:
            st.write(f"⬜ {word} — {TRANSLATIONS[word]}")

    if len(completed) == 6:

        st.success(
            "Поздравляем! Вы прошли все шесть уроков!"
        )

    if st.button("Начать обучение заново"):

        st.session_state.completed_lessons = set()
        st.rerun()

    st.caption(
        "Учебный прототип использует словарь из шести "
        "жестов. Результат ИИ может содержать ошибки."
    )


# РЕЖИМ 5. ВИДЕОЗВОНОК JITSI

elif mode == "Видеозвонок":

    show_video_call()


# РЕЖИМ 6. ВИДЕОЗВОНОК ВНУТРИ SIGNAI

elif mode == "Видеозвонок SignAI":

    show_live_call()


st.divider()

st.caption(
    "SignAI · QUADRA AI · КТ3"
)
