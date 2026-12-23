import pandas as pd
import cv2
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from config import ANNOTATIONS, MODEL_PATH
from features import segment_coins, describe_coin

def main():
    df = pd.read_csv(ANNOTATIONS)
    model = joblib.load(MODEL_PATH)
    X, y = [], []
    for _, row in df.iterrows():
        image = cv2.imread(str(row.image_name))
        if image is None: continue
        _, boxes = segment_coins(image)
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        idx = int(row.coin_id) - 1
        if 0 <= idx < len(boxes):
            X.append(describe_coin(image, boxes[idx]))
            y.append(str(row.coin_type))
    if not X: raise SystemExit("No annotated coins could be evaluated.")
    pred = model.predict(X)
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv("evaluation_metrics.csv")
    labels = sorted(set(y) | set(pred))
    pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels).to_csv("confusion_matrix.csv")
    print("Saved evaluation_metrics.csv and confusion_matrix.csv")
    print(classification_report(y, pred, zero_division=0))

if __name__ == "__main__":
    main()
