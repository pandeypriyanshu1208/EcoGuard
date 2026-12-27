from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model("uploads/WhatsApp Image 2026-08-18 at 12.48.46.jpeg")

for result in results:
    print(result.names)
    print(result.boxes)