from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
import os
from database.database import initialize_database, get_connection
app = Flask(__name__)
initialize_database()

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# YOLO model
MODEL_PATH = r"runs\detect\train-3\weights\best.pt"
model = YOLO(MODEL_PATH)


# Waste management recommendations
WASTE_INFO = {
    "PAPER": {
        "category": "Recyclable Waste",
        "action": "Send paper waste for recycling.",
        "icon": "📄"
    },
    "CARDBOARD": {
        "category": "Recyclable Waste",
        "action": "Flatten and send cardboard for recycling.",
        "icon": "📦"
    },
    "PLASTIC": {
        "category": "Recyclable Waste",
        "action": "Clean the plastic and send it to a recycling facility.",
        "icon": "🥤"
    },
    "GLASS": {
        "category": "Recyclable Waste",
        "action": "Separate glass carefully and send it for recycling.",
        "icon": "🍾"
    },
    "METAL": {
        "category": "Recyclable Waste",
        "action": "Separate metal waste and send it to a metal recycling facility.",
        "icon": "🔩"
    },
    "BIODEGRADABLE": {
        "category": "Organic Waste",
        "action": "Send biodegradable waste for composting or organic waste processing.",
        "icon": "🌱"
    }
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


@app.route("/upload", methods=["POST"])
def upload():
    image = request.files.get("garbage_image")

    if not image or image.filename == "":
        return "No image selected."

    # Save uploaded image
    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        image.filename
    )

    image.save(image_path)

    # Run YOLO detection
    results = model(image_path)

    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id].upper()

            # Bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            box_width = x2 - x1
            box_height = y2 - y1
            box_area = box_width * box_height

            # Original image dimensions
            image_height, image_width = result.orig_shape

            image_area = image_width * image_height

            # How much of the image is covered by the detection
            box_ratio = box_area / image_area

            detections.append({
                "class": class_name,
                "confidence": round(confidence * 100, 2),
                "box_ratio": box_ratio
            })

    # Create annotated image
    annotated_filename = "detected_" + image.filename
    annotated_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        annotated_filename
    )

    results[0].save(filename=annotated_path)

    # No detection
    if not detections:
        return render_template(
            "result.html",
            detected=False,
            image_path=annotated_filename
        )

    # Highest-confidence detection
    best_detection = max(
        detections,
        key=lambda x: x["confidence"]
    )

    waste_type = best_detection["class"]
    confidence = best_detection["confidence"]
    box_ratio = best_detection["box_ratio"]

    # Reliability checks
    MIN_CONFIDENCE = 70
    MAX_BOX_RATIO = 0.85

    unreliable_detection = (
        confidence < MIN_CONFIDENCE
        or box_ratio > MAX_BOX_RATIO
    )

    # Reject suspicious detection
    if unreliable_detection:
        return render_template(
            "result.html",
            detected=False,
            image_path=annotated_filename
        )

    # Get waste information
    waste_info = WASTE_INFO.get(
        waste_type,
        {
            "category": "Unknown",
            "action": "Please dispose of this waste responsibly.",
            "icon": "♻️"
        }
    )
            # Save successful detection to EcoGuard history
    connection = get_connection()

    connection.execute(
        """
        INSERT INTO detection_history
        (image_name, waste_type, confidence, category, action)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            image.filename,
            waste_type,
            confidence,
            waste_info["category"],
            waste_info["action"]
        )
    )

    connection.commit()
    connection.close()

    return render_template(
        "result.html",
        detected=True,
        image_path=annotated_filename,
        waste_type=waste_type,
        confidence=confidence,
        category=waste_info["category"],
        action=waste_info["action"],
        icon=waste_info["icon"]
    )


if __name__ == "__main__":
    app.run(debug=True)