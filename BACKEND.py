from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
from PIL import Image
import io
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

app = FastAPI()

model = MobileNetV2(weights="imagenet")

FRUIT_VEG_KEYWORDS = [
    "apple","banana","orange","lemon","mango","strawberry",
    "pineapple","grape","carrot","broccoli","cucumber",
    "tomato","potato","onion","pepper","lettuce"
]

NON_FOOD_KEYWORDS = [
    "book","notebook","laptop","keyboard","mouse",
    "cellular telephone","mobile phone","pen","pencil",
    "remote","wallet","shoe","chair"
]

def prepare_image(img):
    img = img.resize((224,224))
    img = np.array(img)
    img = preprocess_input(img)
    return np.expand_dims(img, axis=0)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    img = prepare_image(image)
    preds = model.predict(img)
    decoded = decode_predictions(preds, top=5)[0]

    labels = [label.lower() for (_, label, _) in decoded]

    status = "UNKNOWN"
    detected = labels[0]

    for label in labels:
        for word in FRUIT_VEG_KEYWORDS:
            if word in label:
                status = "FOOD"
                detected = label
        for word in NON_FOOD_KEYWORDS:
            if word in label:
                status = "NON_FOOD"
                detected = label

    if status != "FOOD":
        return {
            "status": status,
            "label": detected
        }

    img_np = np.array(image)
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    brightness = np.mean(hsv[:,:,2])
    saturation = np.mean(hsv[:,:,1])

    if brightness > 100 and saturation > 60:
        quality = "Fresh"
        confidence = 0.85
    else:
        quality = "Rotten"
        confidence = 0.80

    return {
        "status": "FOOD",
        "label": detected,
        "quality": quality,
        "confidence": confidence
    }
