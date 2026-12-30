import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import os

CLASS_NAMES_PATH = os.getenv("PLANT_CLASS_NAMES_PATH", str(Path(__file__).with_name("class_names.json")))
epochs = 10
cur_path="E:/P2/Python/Plant_Dataset"
directory = Path(cur_path+"/Train")
db_path = Path(cur_path + "/mlflow.db").resolve().as_uri()

def load_class_names(path_str: str) -> list[str]:
  path = Path(path_str)
  if path.exists():
    with path.open("r", encoding="utf-8") as f:
      names = json.load(f)
    if isinstance(names, list) and len(names) > 0:
      return [str(x) for x in names]
  raise RuntimeError(
      f"Class names file not found or empty at '{path_str}'. "
      "Create class_names.json with your ordered class labels."
  )

def load_feedback_records(feedback_path: Path, class_to_idx, base_dir: Path):
    samples = []
    print(f"Loading feedback records from {feedback_path}")

    if not feedback_path.exists():
        print("Feedback file does not exist yet; returning empty list.")
        return samples

    with feedback_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rec = json.loads(line)
                
            except json.JSONDecodeError as e:
                print(f"Skipping malformed JSON on line {line_num}: {e}")
                continue

            label_name = (rec.get("corrected_class") or "").strip()
            img_raw = rec.get("image_path") or ""
            if label_name not in class_to_idx or not img_raw:
                continue

            img_path = Path(img_raw)
            if not img_path.is_absolute():
                candidate = base_dir / img_path
                img_path = candidate if candidate.exists() else Path.cwd() / img_path

            if img_path.exists():
                samples.append((img_path, class_to_idx.index(label_name)))

    return samples
    


feedback_samples = load_feedback_records(
    feedback_path=Path("E:/P2/Python/Plant_Dataset/review/pending_feedback.jsonl"),
    class_to_idx=load_class_names(CLASS_NAMES_PATH),
    base_dir=Path("E:/P2/Python/Plant_Dataset/data")
)
print(feedback_samples)

# g=load_class_names(CLASS_NAMES_PATH)
# print(g)

