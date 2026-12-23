import argparse
import cv2
import joblib
import pandas as pd
from config import MODEL_PATH
from features import segment_coins, describe_coin

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None: raise SystemExit("Could not read image.")
    model = joblib.load(MODEL_PATH)
    mask, boxes = segment_coins(image)
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    rows, total = [], 0
    for i, box in enumerate(boxes, 1):
        label = str(model.predict([describe_coin(image, box)])[0])
        x,y,w,h,_ = box
        cv2.rectangle(image, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(image, label, (x,y-8), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,0,255), 2)
        rows.append({"coin_number":i, "predicted_type":label})
    pd.DataFrame(rows).to_csv("predictions.csv", index=False)
    cv2.imwrite("annotated_prediction.jpg", image)
    print("Detected coin count:", len(boxes))
    print("Class predictions saved to predictions.csv")
    print("Note: set a verified type-to-IQD mapping before reporting total value.")

if __name__ == "__main__":
    main()
