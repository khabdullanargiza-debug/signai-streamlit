
import streamlit as st
import av
import cv2
import time
import secrets
import threading
import numpy as np

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)


@st.cache_resource
def shared_rooms():
    return {}, threading.Lock()


class CallProcessor(VideoProcessorBase):

    def __init__(self, room, user):

        self.room = room
        self.user = user
        self.rooms, self.lock = shared_rooms()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        image = cv2.resize(image, (640, 480))

        now = time.monotonic()

        with self.lock:

            for name in list(self.rooms):
                members = self.rooms[name]

                for uid in list(members):
                    if now - members[uid][1] > 15:
                        del members[uid]

                if not members:
                    del self.rooms[name]

            members = self.rooms.setdefault(
                self.room, {}
            )

            if self.user not in members and len(members) >= 2:
                other = None
                full = True
            else:
                full = False

                members[self.user] = (
                    image.copy(), now
                )

                other = next(
                    (
                        data[0].copy()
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

        combined = np.hstack([image, other])

        return av.VideoFrame.from_ndarray(
            combined,
            format="bgr24"
        )

    def on_ended(self):

        with self.lock:

            members = self.rooms.get(self.room, {})
            members.pop(self.user, None)

            if not members:
                self.rooms.pop(self.room, None)


def create_room():

    st.session_state["live_room"] = (
        secrets.token_hex(16)
    )


def show_live_call():

    st.subheader("Видеосвязь SignAI")

    st.caption(
        "Экспериментальный видеозвонок "
        "между двумя участниками."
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
        return

    if (
        len(room) != 32
        or any(c not in "0123456789abcdef" for c in room)
    ):
        st.warning("Введите корректный код комнаты.")
        return

    user = st.session_state.live_user

    st.code(room, language=None)

    st.info(
        "Отправьте код собеседнику. "
        "Он должен открыть SignAI, "
        "ввести тот же код и нажать START."
    )

    st.caption(
        "Видео передаётся через сервер SignAI. "
        "Не публикуйте код комнаты."
    )

    webrtc_streamer(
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
            room, user
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=False
    )

    st.caption(
        "Слева — вы, справа — собеседник. "
        "Звук и перевод жестов пока не подключены."
    )
