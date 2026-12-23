import pandas as pd
import cv2
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from config import ANNOTATIONS, MODEL_PATH, RANDOM_STATE, TEST_SIZE
from features import segment_coins, describe_coin
from model import build_model

def load_rows():
    df = pd.read_csv(ANNOTATIONS)
    X, y, groups = [], [], []
    for _, row in df.iterrows():
        image = cv2.imread(str(row.image_name))
        if image is None:
            print(f"WARNING: cannot read {row.image_name}; skipped")
            continue
        _, boxes = segment_coins(image)
        match = next((b for b in boxes if True), None)
        # Annotation rows are ordered by coin_id; detected components are ordered spatially.
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        idx = int(row.coin_id) - 1
        if idx < 0 or idx >= len(boxes):
            print(f"WARNING: no detected component for {row.image_name}, coin_id={row.coin_id}")
            continue
        X.append(describe_coin(image, boxes[idx]))
        y.append(str(row.coin_type))
        groups.append(str(row.image_name))
    return X, y, groups

def main():
    X, y, groups = load_rows()
    if len(set(y)) < 2 or len(X) < 4:
        raise SystemExit("Need at least 4 successfully detected annotated coins and 2 coin types.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    clf = build_model()
    clf.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
    pred = clf.predict([X[i] for i in test_idx])
    baseline = DummyClassifier(strategy="most_frequent").fit([X[i] for i in train_idx], [y[i] for i in train_idx])
    baseline_pred = baseline.predict([X[i] for i in test_idx])
    print("K-NN accuracy:", round(accuracy_score([y[i] for i in test_idx], pred), 4))
    print("Majority baseline accuracy:", round(accuracy_score([y[i] for i in test_idx], baseline_pred), 4))
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)
    print("Saved model:", MODEL_PATH)

if __name__ == "__main__":
    main()
