
import cv2
from flask import Flask, Response

app = Flask(__name__)

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not camera.isOpened():
    raise RuntimeError("Camera unavailable")

camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 30)


def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            break

        success, buffer = cv2.imencode(
            ".jpg", frame,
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
    return """
    <html>
        <head>
            <title>SmartCam</title>
            <meta name="viewport"
                  content="width=device-width, initial-scale=1">
        </head>
        <body style="margin:0;background:#111;display:grid;
                     place-items:center;height:100vh;">
            <img src="/video"
                 style="max-width:100%;max-height:100vh;">
        </body>
    </html>
    """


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
