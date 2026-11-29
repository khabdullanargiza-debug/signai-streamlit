
import streamlit as st
import av
import cv2
import time
import secrets
import threading
import numpy as np
import pandas as pd
import mediapipe as mp
import asyncio
import edge_tts
import re

from pathlib import Path
from collections import deque
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from urllib.parse import urlencode, urlsplit, urlunsplit
from fractions import Fraction

from recognizer import describe_gesture, train

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase,
    AudioProcessorBase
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

    height, width = frame.shape[:2]

    if max(height, width) > 640:

        scale = 640 / max(height, width)

        frame = cv2.resize(
            frame,
            (
                int(width * scale),
                int(height * scale)
            )
        )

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

        self.gesture_id = ""


    def recv(self, frame):

        original = frame.to_ndarray(
            format="bgr24"
        )

        now = time.monotonic()

        if now - self.last_sample >= 0.12:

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
                and now - self.last_prediction >= 0.6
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

                        if word != self.word:

                            self.gesture_id = (
                                secrets.token_hex(8)
                            )

                        self.word = word
                        self.confidence = confidence
                        self.last_word_time = now

                except ValueError:
                    pass

        if now - self.last_word_time > 6:

            self.word = None
            self.confidence = 0
            self.gesture_id = ""

        image = fit_frame(original)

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

                member = members.setdefault(
                    self.user,
                    {
                        "audio": deque(maxlen=8)
                    }
                )

                member.update({
                    "frame": image.copy(),
                    "time": now,
                    "word": self.word,
                    "confidence": self.confidence,
                    "gesture_id": self.gesture_id
                })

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


class CallAudioProcessor(AudioProcessorBase):

    def __init__(
        self,
        room,
        user,
        rooms,
        lock
    ):

        self.room = room
        self.user = user
        self.rooms = rooms
        self.lock = lock

        self.resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=48000
        )

        self.buffer = np.empty(
            0,
            dtype=np.int16
        )

        self.peer = None
        self.pts = 0


    def recv(self, frame):

        now = time.monotonic()

        converted = self.resampler.resample(frame)

        samples = max(
            1,
            round(
                frame.samples * 48000
                / (frame.sample_rate or 48000)
            )
        )

        received = []

        with self.lock:

            members = self.rooms.get(
                self.room,
                {}
            )

            own = members.get(self.user)

            if own is not None:

                if now - own["time"] <= 5:

                    peer_id = next(
                        (
                            uid
                            for uid, data in members.items()
                            if uid != self.user
                            and now - data["time"] <= 5
                        ),
                        None
                    )

                    if peer_id != self.peer:

                        self.peer = peer_id

                        self.buffer = np.empty(
                            0,
                            dtype=np.int16
                        )

                        own["audio"].clear()

                    if peer_id is not None:

                        peer = members[peer_id]

                        for audio_frame in converted:

                            peer["audio"].append((
                                now,
                                audio_frame.to_ndarray()
                                .reshape(-1)
                                .copy()
                            ))

                        while own["audio"]:

                            stamp, data = (
                                own["audio"].popleft()
                            )

                            if now - stamp <= 0.25:

                                received.append(data)

            else:

                self.peer = None

                self.buffer = np.empty(
                    0,
                    dtype=np.int16
                )

        if received:

            self.buffer = np.concatenate(
                [self.buffer] + received
            )

        self.buffer = self.buffer[-4800:]

        output = np.zeros(
            samples,
            dtype=np.int16
        )

        count = min(
            samples,
            len(self.buffer)
        )

        if count:

            output[:count] = (
                self.buffer[:count]
            )

            self.buffer = (
                self.buffer[count:]
            )

        audio = av.AudioFrame.from_ndarray(
            output.reshape(1, -1),
            format="s16",
            layout="mono"
        )

        audio.sample_rate = 48000

        audio.time_base = Fraction(
            1,
            48000
        )

        audio.pts = self.pts

        self.pts += samples

        return audio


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


@st.cache_data(show_spinner=False)
def get_voice_audio(word, language):

    if language == "Русский":

        text = word
        voice = "ru-RU-SvetlanaNeural"

    else:

        text = TRANSLATIONS.get(
            word,
            word
        )

        voice = "kk-KZ-AigulNeural"

    audio = asyncio.run(
        generate_audio(text, voice)
    )

    return audio, text


def create_room():

    st.session_state["live_room"] = (
        secrets.token_hex(16)
    )


def load_invitation():

    invited = st.query_params.get("room", "")

    if (
        re.fullmatch(r"[a-f0-9]{32}", invited)
        and not st.session_state.get("invite_loaded")
    ):

        st.session_state["live_room"] = invited

        st.session_state["invite_loaded"] = True


def show_invitation(room):

    st.markdown("### 🔗 Пригласить собеседника")

    base = getattr(st.context, "url", None)

    if not base:

        base = st.text_input(
            "Адрес сайта SignAI",
            placeholder="https://ваш-сайт.streamlit.app"
        )

    if not base:
        return

    parts = urlsplit(base)

    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
    ):
        return

    url = urlunsplit((
        parts.scheme,
        parts.netloc,
        parts.path,
        urlencode({"room": room}),
        ""
    ))

    st.code(url, language=None)

    whatsapp = (
        "https://wa.me/?"
        + urlencode({
            "text": (
                "Присоединяйся к видеозвонку "
                "SignAI: " + url
            )
        })
    )

    st.link_button(
        "💬 Отправить приглашение в WhatsApp",
        whatsapp
    )

    st.caption(
        "Отправляйте ссылку только собеседнику."
    )


def show_live_call():

    st.subheader(
        "📹 Видеозвонок с ИИ-переводом"
    )

    st.write(
        "Общайтесь через видеосвязь, "
        "используйте голос и жестовый язык."
    )

    load_invitation()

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

    if not re.fullmatch(r"[a-f0-9]{32}", room):

        st.warning(
            "Введите корректный код комнаты."
        )

        return

    user = st.session_state.live_user

    st.success(
        "Комната готова к подключению"
    )

    st.code(room, language=None)

    show_invitation(room)

    st.info(
        "Оба участника должны нажать START "
        "и разрешить доступ к камере."
    )

    st.caption(
        "Видео и звук передаются через сервер "
        "SignAI. Не публикуйте код комнаты."
    )

    microphone = st.checkbox(
        "🎙️ Использовать микрофон",
        value=True,
        key="call_microphone"
    )

    st.caption(
        "Для изменения режима микрофона "
        "остановите и снова запустите звонок."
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
        audio_processor_factory=lambda: CallAudioProcessor(
            room,
            user,
            rooms,
            lock
        ),
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {
                    "ideal": 15,
                    "max": 20
                }
            },
            "audio": {
                "echoCancellation": True,
                "noiseSuppression": True,
                "autoGainControl": True
            } if microphone else False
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

    auto_voice = st.checkbox(
        "🔊 Автоматически озвучивать жесты",
        value=False,
        key=f"auto_voice_{room}"
    )

    language = st.radio(
        "Язык озвучивания",
        ["Русский", "Қазақша"],
        horizontal=True,
        key=f"call_language_{room}"
    )

    st.caption(
        "Автоозвучивание воспроизводит перевод "
        "на вашем устройстве."
    )

    @st.fragment(run_every="0.7s")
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

            gesture_id = (
                other.get("gesture_id", "")
                if other else ""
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

                st.info("Покажите жест")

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

                st.session_state[
                    f"last_peer_{room}"
                ] = other_word

            else:

                st.info("Ожидание жеста")

        st.divider()

        st.subheader("🔊 Озвучивание перевода")

        saved_word = st.session_state.get(
            f"last_peer_{room}"
        )

        speak_manually = st.button(
            "Озвучить последний жест собеседника",
            disabled=saved_word is None,
            key=f"call_speak_{room}"
        )

        spoken_key = f"spoken_gesture_{room}"

        last_spoken = st.session_state.get(
            spoken_key,
            ""
        )

        speak_auto = (
            auto_voice
            and other_word is not None
            and bool(gesture_id)
            and gesture_id != last_spoken
        )

        if speak_manually or speak_auto:

            word_to_speak = (
                other_word
                if speak_auto
                else saved_word
            )

            if speak_auto:

                st.session_state[spoken_key] = (
                    gesture_id
                )

            try:

                audio, text = get_voice_audio(
                    word_to_speak,
                    language
                )

                st.session_state[
                    f"call_audio_{room}"
                ] = (audio, text)

            except Exception as error:

                st.warning(
                    f"Ошибка озвучивания: {error}"
                )

        saved = st.session_state.get(
            f"call_audio_{room}"
        )

        if saved:

            st.caption(
                f"Озвучено: {saved[1]}"
            )

            st.audio(
                saved[0],
                format="audio/mp3",
                autoplay=bool(
                    speak_auto or speak_manually
                )
            )

    show_subtitles()

    st.divider()

    st.caption(
        "SignAI распознаёт шесть изученных жестов. "
        "Результаты ИИ могут содержать ошибки. "
        "Аудиосвязь работает в экспериментальном режиме."
    )
