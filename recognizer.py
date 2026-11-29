
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier


def describe_gesture(clip):
    hand = clip.groupby("hand")["frame"].nunique().idxmax()

    coords = clip[clip["hand"] == hand].pivot_table(
        index="frame", columns="point", values=["x", "y"]
    ).sort_index().dropna()

    if len(coords) < 5 or coords.shape[1] != 42:
        raise ValueError("Недостаточно кадров с видимой рукой.")

    x = coords["x"].to_numpy()
    y = coords["y"].to_numpy()

    wrist_x = x[:, 0].copy()
    wrist_y = y[:, 0].copy()

    x = x - wrist_x[:, None]
    y = y - wrist_y[:, None]

    scale = np.median(np.sqrt(x[:, 9]**2 + y[:, 9]**2))
    scale = max(scale, 0.00001)

    x = x / scale
    y = y / scale

    move_x = (wrist_x - wrist_x[0]) / scale
    move_y = (wrist_y - wrist_y[0]) / scale

    if str(hand).lower() == "left":
        x = -x
        move_x = -move_x

    features = np.vstack([
        x.T,
        y.T,
        move_x * 2,
        move_y * 2
    ])

    time = coords.index.to_numpy()
    sample_time = np.linspace(time[0], time[-1], 20)

    return np.concatenate([
        np.interp(sample_time, time, f)
        for f in features
    ])


def train(path):
    data = pd.read_csv(path)
    groups = data.groupby(["жест", "повтор"])

    vectors, labels = [], []

    for (word, _), clip in groups:
        try:
            vectors.append(describe_gesture(clip))
            labels.append(word)
        except ValueError:
            continue

    if len(set(labels)) < 6:
        raise ValueError("Недостаточно обучающих примеров для шести жестов.")

    model = KNeighborsClassifier(
        n_neighbors=min(3, len(labels)),
        weights="distance",
        metric="euclidean"
    )

    return model.fit(vectors, labels)
