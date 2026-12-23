import pandas as pd
from pathlib import Path

Path("annotations_template.csv").write_text(
    "image_name,coin_id,coin_type,value_iqd\n", encoding="utf-8"
)
print("Created annotations_template.csv. Add one row per coin.")
