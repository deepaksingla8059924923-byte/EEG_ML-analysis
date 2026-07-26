import csv
import json
import math
import os
import random
from collections import Counter, defaultdict


INPUT_FILE = "mental-state-cleaned.csv"
OUTPUT_DIR = "processed"
RANDOM_SEED = 42
TEST_SIZE = 0.20


def read_dataset(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        label_index = header.index("Label")
        rows = list(reader)
    return header, label_index, rows


def stratified_split(rows, label_index, test_size, seed):
    by_label = defaultdict(list)
    for row in rows:
        by_label[row[label_index]].append(row)

    rng = random.Random(seed)
    train_rows = []
    test_rows = []

    for label, label_rows in sorted(by_label.items()):
        shuffled = list(label_rows)
        rng.shuffle(shuffled)
        test_count = round(len(shuffled) * test_size)
        test_rows.extend(shuffled[:test_count])
        train_rows.extend(shuffled[test_count:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def split_x_y(rows, label_index):
    x_rows = []
    y_rows = []
    for row in rows:
        y_rows.append([row[label_index]])
        x_rows.append([float(value) for i, value in enumerate(row) if i != label_index])
    return x_rows, y_rows


def fit_standard_scaler(x_rows):
    row_count = len(x_rows)
    col_count = len(x_rows[0])
    means = [0.0] * col_count
    variances = [0.0] * col_count

    for row in x_rows:
        for i, value in enumerate(row):
            means[i] += value
    means = [value / row_count for value in means]

    for row in x_rows:
        for i, value in enumerate(row):
            diff = value - means[i]
            variances[i] += diff * diff

    scales = []
    for variance in variances:
        scale = math.sqrt(variance / row_count)
        scales.append(scale if scale != 0.0 else 1.0)

    return means, scales


def transform(x_rows, means, scales):
    return [
        [(value - means[i]) / scales[i] for i, value in enumerate(row)]
        for row in x_rows
    ]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def label_counts(y_rows):
    return dict(sorted(Counter(row[0] for row in y_rows).items()))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    header, label_index, rows = read_dataset(INPUT_FILE)
    feature_header = [name for i, name in enumerate(header) if i != label_index]
    label_header = ["Label"]

    train_rows, test_rows = stratified_split(
        rows,
        label_index=label_index,
        test_size=TEST_SIZE,
        seed=RANDOM_SEED,
    )

    x_train, y_train = split_x_y(train_rows, label_index)
    x_test, y_test = split_x_y(test_rows, label_index)

    means, scales = fit_standard_scaler(x_train)
    x_train_scaled = transform(x_train, means, scales)
    x_test_scaled = transform(x_test, means, scales)

    write_csv(os.path.join(OUTPUT_DIR, "X_train_scaled.csv"), feature_header, x_train_scaled)
    write_csv(os.path.join(OUTPUT_DIR, "X_test_scaled.csv"), feature_header, x_test_scaled)
    write_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), label_header, y_train)
    write_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), label_header, y_test)

    scaler = {
        "type": "StandardScaler",
        "note": "Means and scales were fit on X_train only, then applied to X_train and X_test.",
        "feature_names": feature_header,
        "mean": means,
        "scale": scales,
    }
    with open(os.path.join(OUTPUT_DIR, "standard_scaler.json"), "w") as f:
        json.dump(scaler, f)

    summary = {
        "input_file": INPUT_FILE,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "total_shape": [len(rows), len(header)],
        "X_train_shape": [len(x_train_scaled), len(feature_header)],
        "X_test_shape": [len(x_test_scaled), len(feature_header)],
        "y_train_shape": [len(y_train), 1],
        "y_test_shape": [len(y_test), 1],
        "train_label_counts": label_counts(y_train),
        "test_label_counts": label_counts(y_test),
        "outputs": [
            "processed/X_train_scaled.csv",
            "processed/X_test_scaled.csv",
            "processed/y_train.csv",
            "processed/y_test.csv",
            "processed/standard_scaler.json",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
