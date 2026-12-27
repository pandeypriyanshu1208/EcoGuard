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
CLASSIFIER_PATH = r"runs\classify\runs\classify\ecoguard_classifier\weights\best.pt"
classifier = YOLO(CLASSIFIER_PATH)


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

    image_path = os.path.join(app.config["UPLOAD_FOLDER"], image.filename)
    image.save(image_path)

    # =========================
    # 1. YOLO DETECTOR
    # =========================
    results = model(image_path)

    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id].upper()

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            box_width = x2 - x1
            box_height = y2 - y1
            box_area = box_width * box_height

            image_height, image_width = result.orig_shape
            image_area = image_width * image_height

            box_ratio = box_area / image_area

            detections.append({
                "class": class_name,
                "confidence": round(confidence * 100, 2),
                "box_ratio": box_ratio
            })

    # Save YOLO annotated image
    annotated_filename = "detected_" + image.filename
    annotated_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        annotated_filename
    )

    results[0].save(filename=annotated_path)

    # =========================
    # 2. CHECK YOLO RESULT
    # =========================
    MIN_CONFIDENCE = 70
    MAX_BOX_RATIO = 0.85

    if detections:
        best_detection = max(
            detections,
            key=lambda x: x["confidence"]
        )

        waste_type = best_detection["class"]
        confidence = best_detection["confidence"]
        box_ratio = best_detection["box_ratio"]

        reliable = (
            confidence >= MIN_CONFIDENCE
            and box_ratio <= MAX_BOX_RATIO
        )

        if reliable:

            waste_info = WASTE_INFO.get(
                waste_type,
                {
                    "category": "Unknown",
                    "action": "Please dispose of this waste responsibly.",
                    "icon": "♻️"
                }
            )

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
                identified_by="YOLO Detector",
                image_path=annotated_filename,
                waste_type=waste_type,
                confidence=confidence,
                category=waste_info["category"],
                action=waste_info["action"],
                icon=waste_info["icon"]
            )

    # =========================
    # 3. CLASSIFIER FALLBACK
    # =========================
    classification_results = classifier(image_path)

    probs = classification_results[0].probs

    classifier_confidence = float(probs.top1conf)
    classifier_class_id = int(probs.top1)

    classifier_class = classifier.names[classifier_class_id].upper()

    classifier_confidence_percent = round(
        classifier_confidence * 100,
        2
    )

    CLASSIFIER_MIN_CONFIDENCE = 70

    if classifier_confidence_percent >= CLASSIFIER_MIN_CONFIDENCE:

        waste_info = WASTE_INFO.get(
            classifier_class,
            {
                "category": "Unknown",
                "action": "Please dispose of this waste responsibly.",
                "icon": "♻️"
            }
        )

        connection = get_connection()

        connection.execute(
            """
            INSERT INTO detection_history
            (image_name, waste_type, confidence, category, action)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                image.filename,
                classifier_class,
                classifier_confidence_percent,
                waste_info["category"],
                waste_info["action"]
            )
        )

        connection.commit()
        connection.close()

        return render_template(
            "result.html",
            detected=True,
            identified_by="AI Classifier",
            image_path=image.filename,
            waste_type=classifier_class,
            confidence=classifier_confidence_percent,
            category=waste_info["category"],
            action=waste_info["action"],
            icon=waste_info["icon"]
        )
    # =========================
    # 4. NOTHING RELIABLE
    # =========================
    return render_template(
        "result.html",
        detected=False,
        image_path=annotated_filename,
        message_title="No Reliable Waste Identification",
        message_text=(
            "EcoGuard could not confidently identify the waste in this image. "
            "Try a clearer image with the waste object visible and well-lit."
        )
    )


if __name__ == "__main__":
    app.run(debug=True)
   