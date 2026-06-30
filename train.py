from ultralytics import YOLO

# Load pretrained YOLOv8 Nano model
model = YOLO("runs/detect/visionsort/weights/last.pt")

# Train the model
model.train(resume=True)