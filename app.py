import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, jsonify, send_file

app = Flask(__name__)

camera = cv2.VideoCapture(0)

mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.7)

latest_result = {}

def predict_attributes(face_img):
    age = np.random.choice(["18-25", "26-35", "36-45", "46+"])
    gender = np.random.choice(["Male", "Female"])
    mood = np.random.choice(["Happy", "Neutral", "Sad", "Surprised"])
    return age, gender, mood

def generate_frames():
    global latest_result

    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb)

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                face = frame[y:y+bh, x:x+bw]

                age, gender, mood = predict_attributes(face)
                latest_result = {
                    "age": age,
                    "gender": gender,
                    "mood": mood
                }

                cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{gender}, {age}, {mood}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_result')
def get_result():
    return jsonify(latest_result)

@app.route('/download')
def download():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    y = 60

    for key, value in latest_result.items():
        cv2.putText(
            img,
            f"{key.upper()}: {value}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        y += 60

    path = "static/output/result.png"
    cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
