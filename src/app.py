from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from llm_call import call_llm
from fastapi import APIRouter
from pydantic import BaseModel
import uuid

router = APIRouter()

# Configure paths and model input size via environment variables or defaults
MODEL_PATH = os.getenv("PLANT_MODEL_PATH", "E:/P2/Python/Plant_Dataset/model.keras")
CLASS_NAMES_PATH = os.getenv("PLANT_CLASS_NAMES_PATH", str(Path(__file__).with_name("class_names.json")))
IMG_HEIGHT = int(os.getenv("PLANT_IMG_HEIGHT", "224"))
IMG_WIDTH = int(os.getenv("PLANT_IMG_WIDTH", "224"))
TOP_K = int(os.getenv("PLANT_TOP_K", "3"))
BASE_DIR = Path(__file__).resolve().parent.parent

REVIEW_DIR = BASE_DIR / "review"
REVIEW_IMAGES_DIR = REVIEW_DIR / "images"
REVIEW_QUEUE_FILE = REVIEW_DIR / "pending_feedback.jsonl"

state: dict = {}
disease_info_cache: dict[str, str] = {}

class DiseaseInfoRequest(BaseModel):
  disease_name: str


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


def preprocess_image(image_bytes: bytes) -> np.ndarray:
  try:
    image = Image.open(io.BytesIO(image_bytes))
    # Respect EXIF orientation from phone/camera gallery photos
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) 
    return np.expand_dims(arr, axis=0)  # Shape: (1, H, W, 3)
  except Exception as exc:
    raise HTTPException(
        status_code=400, detail=f"Invalid image file: {exc}"
    ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
  state["model"] = tf.keras.models.load_model(MODEL_PATH)
  state["class_names"] = load_class_names(CLASS_NAMES_PATH)
  yield
  state.clear()


app = FastAPI(title="Plant Disease Diagnostic API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
  return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
  return {
      "status": "ok",
      "model_loaded": "model" in state,
      "num_classes": len(state.get("class_names", [])),
      "input_size": [IMG_HEIGHT, IMG_WIDTH],
  }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
  if file.content_type and not file.content_type.startswith("image/"):
    raise HTTPException(
        status_code=400, detail="Please upload a valid image file."
    )

  contents = await file.read()
  if not contents:
    raise HTTPException(status_code=400, detail="Uploaded file is empty.")

  batch = preprocess_image(contents)
  model = state["model"]
  class_names = state["class_names"]

  probs = model(batch, training=False).numpy()[0]
  if len(probs) != len(class_names):
    raise HTTPException(
        status_code=500,
        detail=(
            f"Model output size ({len(probs)}) does not match "
            f"class_names length ({len(class_names)})."
        ),
    )

  k = min(TOP_K, len(probs))
  top_indices = np.argsort(probs)[::-1][:k]
  top_predictions = [
      {
          "class_name": class_names[int(idx)],
          "class_index": int(idx),
          "confidence": round(float(probs[int(idx)]), 4),
      }
      for idx in top_indices
  ]

  best = top_predictions[0]
  
  return {
      "predicted_class": best["class_name"],
      "confidence": best["confidence"],
      "top_predictions": top_predictions,
  }

@app.post("/disease-info")
def disease_info(req: DiseaseInfoRequest):
  name = req.disease_name.strip()
  if not name:
    return {"description": "No disease name provided."}

  if name in disease_info_cache:
    return {"description": disease_info_cache[name]}

  prompt = (
      f"Give a concise, helpful overview of the plant condition '{name}': "
      f"visible leaf symptoms, common causes, and basic preventive/cultural care."
  
  )
  # Call your LLM client here and return its text response
  llm_text = call_llm(prompt)
  print(f"\nLLM response for '{req.disease_name}': {llm_text}")
  disease_info_cache[name] = llm_text
  return {"description": llm_text}

@app.post("/feedback")
async def submit_feedback(
    file: UploadFile = File(...),
    predicted_class: str = Form(""),
    confidence: str = Form(""),
    corrected_class: str = Form(...),
):
  if not corrected_class.strip():
      raise HTTPException(
          status_code=400, detail="corrected_class is required."
    )

  REVIEW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
  REVIEW_DIR.mkdir(parents=True, exist_ok=True)

  ext = Path(file.filename or "leaf.jpg").suffix or ".jpg"
  sample_id = str(uuid.uuid4())
  saved_image_path = REVIEW_IMAGES_DIR / f"{sample_id}{ext}"

  content = await file.read()
  saved_image_path.write_bytes(content)

  record = {
      "id": sample_id,
      "image_path": str(saved_image_path),
      "predicted_class": predicted_class,
      "confidence": confidence,
      "corrected_class": corrected_class.strip(),
      "status": "pending_admin_review",
  }

  with REVIEW_QUEUE_FILE.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")

  return {
      "message": (
          f'Saved feedback as "{corrected_class.strip()}" for admin review.'
      ),
      "id": sample_id,
  }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)