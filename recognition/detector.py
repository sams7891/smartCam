
import cv2
from pathlib import Path


class FaceDetector:
    def __init__(self, confidence=0.8, input_size=320):
        self.input_size = input_size

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "yunet.onnx"
        )

        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (input_size, input_size),
            confidence,
            0.3,
            5000
        )

    def detect(self, frame):
        height, width = frame.shape[:2]

        # Reduce detection resolution
        scale = self.input_size / max(width, height)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(
            frame,
            (new_width, new_height)
        )

        self.detector.setInputSize(
            (new_width, new_height)
        )

        _, faces = self.detector.detect(resized)

        if faces is None:
            return []

        # Restore original coordinates
        scale_x = width / new_width
        scale_y = height / new_height

        faces[:, 0:14:2] *= scale_x
        faces[:, 1:14:2] *= scale_y

        return faces

    def draw(self, frame, faces):
        for face in faces:
            x, y, w, h = map(int, face[:4])
            confidence = face[-1]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Face {confidence:.0%}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame
