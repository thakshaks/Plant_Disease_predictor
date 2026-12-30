import csv
import json
import mimetypes
from pathlib import Path
import time
import uuid 
import requests

# --- Configuration ---
API_URL = "http://localhost:8000/predict"
INPUT_DIR = Path("E:/P2/Python/Plant_Dataset/Validation")
OUTPUT_CSV = Path("prediction_results_api.csv")
PENDING_FEEDBACK_FILE = Path(
    "E:/P2/Python/Plant_Dataset/review/pending_feedback2.jsonl"
)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}
RECURSIVE = True
TIMEOUT_SEC = 30
DELAY_BETWEEN_REQUESTS = 0.0


def collect_images(
    root_dir: Path, extensions: set[str], recursive: bool
) -> list[Path]:
  if not root_dir.exists():
    raise FileNotFoundError(f"Input directory not found: {root_dir}")

  iterator = root_dir.rglob("*") if recursive else root_dir.glob("*")
  image_paths = [
      p for p in iterator if p.is_file() and p.suffix.lower() in extensions
  ]
  return sorted(image_paths)


def append_pending_feedback(
    feedback_file: Path,
    image_path: Path,
    predicted_class: str,
    actual_class: str,
    confidence,
) -> None:
  feedback_file.parent.mkdir(parents=True, exist_ok=True)
  record = {
      "id": str(uuid.uuid4()),
      "image_path": str(image_path.resolve()),
      "predicted_class": predicted_class,
      "corrected_class": actual_class,  # True folder label acts as ground truth
      "confidence": confidence,
      "status": "pending_admin_review",
  }
  with feedback_file.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")


def send_image(
    session: requests.Session,
    image_path: Path,
    api_url: str,
    feedback_file: Path,
) -> dict:
  mime_type, _ = mimetypes.guess_type(image_path.name)
  if not mime_type or not mime_type.startswith("image/"):
    mime_type = "application/octet-stream"

  folder_label = image_path.parent.name

  try:
    with image_path.open("rb") as f:
      resp = session.post(
          api_url,
          files={"file": (image_path.name, f, mime_type)},
          timeout=TIMEOUT_SEC,
      )
    resp.raise_for_status()
    data = resp.json()

    predicted_class = data.get("predicted_class", "")
    confidence = data.get("confidence", "")
    is_correct = (predicted_class == folder_label) and bool(predicted_class)

    if not is_correct:
      append_pending_feedback(
          feedback_file=feedback_file,
          image_path=image_path,
          predicted_class=predicted_class,
          actual_class=folder_label,
          confidence=confidence,
      )

    return {
        "image_path": str(image_path),
        "folder_label": folder_label,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "is_correct": is_correct,
        "status": "ok",
        "error": "",
    }
  except requests.RequestException as exc:
    return {
        "image_path": str(image_path),
        "folder_label": folder_label,
        "predicted_class": "",
        "confidence": "",
        "is_correct": False,
        "status": "error",
        "error": str(exc),
    }


def main() -> None:
  images = collect_images(INPUT_DIR, VALID_EXTENSIONS, RECURSIVE)
  total = len(images)
  print(f"Found {total} images in {INPUT_DIR}")

  if total == 0:
    return

  fieldnames = [
      "image_path",
      "folder_label",
      "predicted_class",
      "confidence",
      "is_correct",
      "status",
      "error",
  ]

  mismatch_count = 0

  with (
      requests.Session() as session,
      OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csvfile,
  ):
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for idx, img_path in enumerate(images, start=1):
      row = send_image(session, img_path, API_URL, PENDING_FEEDBACK_FILE)
      writer.writerow(row)

      if row["status"] == "ok" and not row["is_correct"]:
        mismatch_count += 1

      if idx % 50 == 0 or idx == total:
        print(
            f"Processed {idx}/{total} | Mismatches logged: {mismatch_count}"
            f" -> {img_path.name} [{row['status']}]"
        )

      if DELAY_BETWEEN_REQUESTS > 0:
        time.sleep(DELAY_BETWEEN_REQUESTS)

  print(f"Done. CSV saved to {OUTPUT_CSV.resolve()}")
  print(f"Incorrect predictions appended to {PENDING_FEEDBACK_FILE.resolve()}")


if __name__ == "__main__":
  main()