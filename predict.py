from ultralytics import YOLO

# Load your trained model
model = YOLO("C:/Users/vibes/Desktop/VisionSort/runs/detect/visionsort/weights/best.pt")

# Predict on one image
results = model.predict(
    source="C:/Users/vibes/Desktop/VisionSort/dataset/test/images/0a0a1694-AluCan422_jpg.rf.39d2bcc1ba5405d0f78c2cbab54ade74.jpg",
    conf=0.25,
    save=True
)

print("Prediction Completed!")