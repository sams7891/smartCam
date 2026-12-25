
import cv2
from flask import Flask, Response, render_template
from recognition.detector import FaceDetector

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static",
    static_url_path="/static"
)

# Camera configuration
camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not camera.isOpened():
    raise RuntimeError("Camera unavailable")

camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 15)

print("Width:", camera.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("FPS:", camera.get(cv2.CAP_PROP_FPS))
print("OpenCV threads:", cv2.getNumThreads())

face_detector = FaceDetector()


def generate_frames():
    frame_count = 0

    while True:
        success, frame = camera.read()

        if not success:
            print("Camera capture failed", flush=True)
            break

        frame_count += 1

        # Face detection
        faces = face_detector.detect(frame)
        frame = face_detector.draw(frame, faces)

        if frame_count % 15 == 0:
            print(
                f"Frames: {frame_count} | Faces: {len(faces)}",
                flush=True
            )

        # Encode frame
        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000)
    finally:
        camera.release()
