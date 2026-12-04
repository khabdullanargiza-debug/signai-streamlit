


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




