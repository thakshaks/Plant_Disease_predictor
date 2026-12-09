from google import genai
import os
import time
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

def call_llm(prompt: str) -> str:
  for attempt in range(4):
    try:
      chunks: list[str] = []
      stream = client.interactions.create(
          model="gemini-3.5-flash-lite",
          input=prompt,
          stream=True,
      )
      for event in stream:
        if event.event_type == "error":
          raise RuntimeError(event.error)
        if event.event_type == "step.delta" and event.delta.type == "text":
          text = event.delta.text
          chunks.append(text)
          print(text, end="", flush=True)

      full_text = "".join(chunks).strip()
      if full_text:
        return full_text
      raise RuntimeError("Empty response received from LLM stream.")
    except Exception as e:
      print(f"\nAttempt {attempt+1} failed: {e}")
      if attempt < 3:
        time.sleep(2**attempt)

  return "Description temporarily unavailable."