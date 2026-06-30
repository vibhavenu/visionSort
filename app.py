from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import shutil
from pymongo import MongoClient
from datetime import datetime

client = MongoClient(
    "mongodb+srv://visionsort:vision%40123@visionsort.maezbeh.mongodb.net/?retryWrites=true&w=majority&appName=VisionSort"
)

db = client["VisionSortDB"]
collection = db["Predictions"]

app = Flask(__name__,
            template_folder="../frontend/templates",
            static_folder="../frontend/static")

# Load the trained model
model = YOLO("../runs/detect/visionsort/weights/best.pt")

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "../frontend/static/outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No Image Uploaded"

    image = request.files["image"]

    image_path = os.path.join(UPLOAD_FOLDER, image.filename)
    image.save(image_path)

    results = model.predict(
        source=image_path,
        save=True,
        conf=0.25
    )

    latest_folder = results[0].save_dir

    predicted_image = os.path.join(
        latest_folder,
        os.path.basename(image_path)
    )

    output_image = os.path.join(
        OUTPUT_FOLDER,
        os.path.basename(image_path)
    )

    shutil.copy(predicted_image, output_image)

    labels = []

    for box in results[0].boxes:

        cls = int(box.cls[0])

        confidence = float(box.conf[0])

        labels.append({
            "class": model.names[cls],
            "confidence": round(confidence * 100, 2)
        })
    prediction = {
        "image_name": image.filename,
        "detections": labels,
        "timestamp": datetime.now()
    }

    collection.insert_one(prediction)
    return render_template(
        "index.html",
        output_image=os.path.basename(output_image),
        labels=labels
    )


if __name__ == "__main__":
    app.run(debug=True)