import easyocr
import ssl
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

# SSL fix (dev only)
ssl._create_default_https_context = ssl._create_unverified_context

app = FastAPI()

# Allow frontend (HTML) to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OCR ONCE
reader = easyocr.Reader(['en'], gpu=False)

def box_to_rect(box):
    x = [int(p[0]) for p in box]
    y = [int(p[1]) for p in box]
    return {
        "x": min(x),
        "y": min(y),
        "width": max(x) - min(x),
        "height": max(y) - min(y),
    }

@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img_np = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    results = reader.readtext(img)

    details = []
    for box, text, conf in results:
        details.append({
            "text": text,
            "confidence": round(float(conf), 2),
            **box_to_rect(box)
        })

    return {
        "full_text": " ".join(d["text"] for d in details),
        "details": details
    }
