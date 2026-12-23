from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "annotations.csv"
MODEL_PATH = ROOT / "coin_model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.25
MIN_CONTOUR_AREA = 500
