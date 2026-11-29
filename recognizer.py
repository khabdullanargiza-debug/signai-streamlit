import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier


def describe_gesture(clip):
    hand = clip.groupby("hand")["frame"].nunique().idxmax()
    coords = clip[clip["hand"] == hand].pivot_table(
        index="frame", columns="point", values=["x", "y"]
    ).sort_index().dropna()
    if len(coords) < 2 or coords.shape[1] != 42:
        raise ValueError("Слишком мало кадров с видимой кистью. Покажите жест ещё раз.")
    features = []
    for axis in ["x", "y"]:
        wrist = coords[(axis, 0)]
        features.extend(coords[axis].subtract(wrist, axis=0).to_numpy().T)
        features.append((wrist - wrist.iloc[0]).to_numpy())
    time = coords.index.to_numpy()
    sample_time = np.linspace(time[0], time[-1], 10)
    return np.concatenate([np.interp(sample_time, time, f) for f in features])


def train(path):
    groups = pd.read_csv(path).groupby(["жест", "повтор"])
    vectors, labels = [], []
    for (word, _), clip in groups:
        vectors.append(describe_gesture(clip))
        labels.append(word)
    return KNeighborsClassifier(n_neighbors=1).fit(vectors, labels)
