from ultralytics import YOLO

model = YOLO("runs/detect/visionsort/weights/best.pt")

metrics = model.val(data="dataset/data.yaml")

print(metrics.results_dict)