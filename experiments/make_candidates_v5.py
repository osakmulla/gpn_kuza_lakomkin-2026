import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

CLEAN_PATH = "data/processed/clean.csv"
STATE_PATH = "data/processed/features_state.csv.gz"
OUT_FOLDER = "submission/"
PUMP_LIMIT = 1
ROTOR_LIMIT = 5
BOTTOM_LIMIT = 3
WEDGE_LIMIT = 0.5
MOVE_LIMIT = 0.05
SPEED_WIDTH = 10
TREND_WIDTH = 60
TREND_LIMIT = 0.05
HL_LOW_LIMIT = 30
HL_HIGH_LIMIT = 75
SMOOTH_WIDTH = 30
CLASSES = 9
BITS = 9


def side_mean(values, times, width, side):
    if side == "left":
        low = np.searchsorted(times, times - width, side="left")
        high = np.searchsorted(times, times, side="right")
    else:
        low = np.searchsorted(times, times, side="left")
        high = np.searchsorted(times, times + width, side="right")
    sums = np.concatenate([[0.0], np.cumsum(values)])
    return (sums[high] - sums[low]) / (high - low)


def smooth_labels(labels, times, width):
    half = width / 2
    low = np.searchsorted(times, times - half, side="left")
    high = np.searchsorted(times, times + half, side="right")
    best_share = np.full(len(labels), -1.0)
    best_label = np.zeros(len(labels), dtype=int)
    for k in range(CLASSES):
        sums = np.concatenate([[0.0], np.cumsum((labels == k).astype(float))])
        share = (sums[high] - sums[low]) / (high - low)
        better = share > best_share
        best_label[better] = k
        best_share[better] = share[better]
    return best_label


def save(name, labels):
    result = pd.DataFrame({"ID": data["ID"].values, "label": labels})
    result.to_csv(OUT_FOLDER + "candidate_" + name + ".csv", index=False)
    changes = 0
    for series in series_list:
        rows = np.where(data["series_id"].values == series)[0]
        series_labels = labels[rows]
        changes = changes + int((series_labels[1:] != series_labels[:-1]).sum())
    shares = np.bincount(labels, minlength=CLASSES) / len(labels) * 100
    print(name, "| интервалов:", changes + len(series_list), "| классов:", len(np.unique(labels)),
          "| доли %:", np.round(shares, 1).tolist())


def smooth_all(labels):
    result = labels.copy()
    for series in series_list:
        rows = np.where(data["series_id"].values == series)[0]
        result[rows] = smooth_labels(labels[rows], all_times[rows], SMOOTH_WIDTH)
    return result


data = pd.read_csv(CLEAN_PATH)
data["Time"] = pd.to_datetime(data["Time"])
series_list = sorted(data["series_id"].unique())

all_times = np.zeros(len(data))
block_speed = np.zeros(len(data))
bit_trend = np.zeros(len(data))
for series in series_list:
    rows = np.where(data["series_id"].values == series)[0]
    first = data["Time"].iloc[rows[0]]
    times = (data["Time"].iloc[rows] - first).dt.total_seconds().values
    all_times[rows] = times
    block = data["TravelingBlockPosition"].values[rows]
    right = side_mean(block, times, SPEED_WIDTH, "right")
    left = side_mean(block, times, SPEED_WIDTH, "left")
    block_speed[rows] = (right - left) / SPEED_WIDTH
    bit = data["BitPosition"].values[rows]
    right = side_mean(bit, times, TREND_WIDTH, "right")
    left = side_mean(bit, times, TREND_WIDTH, "left")
    bit_trend[rows] = (right - left) / TREND_WIDTH

pump = (data["InletFlow"].values > PUMP_LIMIT).astype(int)
rotor = (data["Turn_rotor"].abs().values > ROTOR_LIMIT).astype(int)
bottom = (data["BitPosition"].values < BOTTOM_LIMIT).astype(int)
wedge = (data["WedgePosition"].values > WEDGE_LIMIT).astype(int)
going_up = (bit_trend > TREND_LIMIT).astype(int)
going_down = (bit_trend < -TREND_LIMIT).astype(int)
moving = (np.abs(block_speed) > MOVE_LIMIT).astype(int)
hl_middle = ((data["HL"].values >= HL_LOW_LIMIT) & (data["HL"].values < HL_HIGH_LIMIT)).astype(int)
hl_high = (data["HL"].values >= HL_HIGH_LIMIT).astype(int)

code = (pump * 256 + rotor * 128 + bottom * 64 + wedge * 32
        + going_up * 16 + going_down * 8 + moving * 4 + hl_middle * 2 + hl_high)

counts = np.bincount(code, minlength=2 ** BITS)
top_codes = np.argsort(-counts)[:CLASSES]
code_to_label = np.zeros(2 ** BITS, dtype=int)
for one_code in range(2 ** BITS):
    best_distance = 99
    best_label = 0
    for label in range(CLASSES):
        differences = bin(one_code ^ top_codes[label]).count("1")
        if differences < best_distance:
            best_distance = differences
            best_label = label
    code_to_label[one_code] = best_label
labels_h1 = code_to_label[code]
save("H1_hl_rules30", smooth_all(labels_h1))

table = pd.read_csv(STATE_PATH)
names = [c for c in table.columns if c != "ID" and c != "series_id"]
values = table[names].values
used_codes = np.where(counts > 0)[0]
code_means = np.zeros((len(used_codes), len(names)))
code_weights = np.zeros(len(used_codes))
for i in range(len(used_codes)):
    mask = code == used_codes[i]
    code_means[i] = values[mask].mean(axis=0)
    code_weights[i] = mask.sum()
model = KMeans(n_clusters=CLASSES, n_init=20, random_state=0)
code_labels = model.fit_predict(code_means, sample_weight=code_weights)
code_to_cluster = np.zeros(2 ** BITS, dtype=int)
for i in range(len(used_codes)):
    code_to_cluster[used_codes[i]] = code_labels[i]
labels_h2 = code_to_cluster[code]
save("H2_merge_rules30", smooth_all(labels_h2))
