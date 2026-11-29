
import streamlit as st
import secrets
import re


def create_room():
    st.session_state["call_room_input"] = (
        "SignAI-" + secrets.token_hex(12)
    )


def show_video_call():

    st.subheader("📹 Видеозвонок")

    st.write(
        "Создайте комнату и пригласите "
        "собеседника для общения."
    )

    if "call_room_input" not in st.session_state:
        st.session_state["call_room_input"] = ""

    st.button(
        "Создать видеозвонок",
        type="primary",
        on_click=create_room
    )

    room = st.text_input(
        "Код комнаты",
        key="call_room_input"
    ).strip()

    if room:

        if not re.fullmatch(
            r"[a-zA-Z0-9_-]{8,80}", room
        ):
            st.warning("Некорректный код комнаты.")
            return

        url = f"https://meet.jit.si/{room}"

        st.success("Ссылка на видеозвонок создана!")

        st.caption(
            "Отправьте эту ссылку собеседнику"
        )

        st.code(url, language=None)

        st.link_button(
            "📹 Присоединиться к видеозвонку",
            url
        )

        st.info(
            "Разрешите доступ к камере "
            "и микрофону после перехода."
        )

        st.caption(
            "Видеосвязь предоставляется Jitsi Meet. "
            "Автоматический перевод жестов "
            "внутри звонка пока не подключён."
        )

    else:

        st.info(
            "Создайте новую комнату "
            "или введите код существующей."
        )
