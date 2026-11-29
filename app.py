
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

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


def recognize(upload):
    vision = mp.tasks.vision

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=model_bytes()
        ),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )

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
            with vision.HandLandmarker.create_from_options(
                options
            ) as detector:

                while True:
                    ok, frame = video.read()

                    if not ok:
                        break

                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )

                    result = detector.detect(
                        mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )
                    )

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

                    index += 1

        finally:
            video.release()

    if not index:
        raise ValueError("Не удалось прочитать видео.")

    if not rows:
        raise ValueError("Рука не обнаружена в кадре.")

    points = pd.DataFrame(
        rows,
        columns=["frame", "hand", "point", "x", "y"]
    )

    detected_frames = points["frame"].nunique()

    if detected_frames < 5:
        raise ValueError("Слишком мало кадров с видимой рукой.")

    vector = describe_gesture(points).reshape(1, -1)

    model = classifier()

    probabilities = model.predict_proba(vector)[0]

    order = np.argsort(probabilities)[::-1]

    best = order[0]

    word = model.classes_[best]

    confidence = float(probabilities[best])

    second = (
        float(probabilities[order[1]])
        if len(order) > 1 else 0
    )

    distances, _ = model.kneighbors(vector)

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
        detected_frames,
        index,
        float(distances[0][0])
    )


st.set_page_config(
    page_title="SignAI",
    page_icon="👋"
)

st.title("SignAI")

st.write(
    "Загрузите короткое видео, "
    "на котором показан один жест."
)

st.caption(
    "Словарь: " + " · ".join(TRANSLATIONS)
)

clip = st.file_uploader(
    "Видео с жестом",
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
                total_frames,
                distance
            ) = recognize(clip)

        st.subheader("Результат распознавания")

        if confidence >= 0.65 and confidence - second >= 0.20:
            st.success(
                f"{word} / {TRANSLATIONS.get(word, word)}"
            )
        else:
            st.warning(
                "Не удалось уверенно распознать жест."
            )

        with st.expander("Подробности распознавания"):

            st.write(
                f"Кадров с рукой: "
                f"{detected_frames} из {total_frames}"
            )

            st.write(
                f"Оценка классификатора: {confidence:.1%}"
            )

            st.write(
                f"Расстояние до ближайшего примера: "
                f"{distance:.2f}"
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
