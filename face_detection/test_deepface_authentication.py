"""Interactive identity check, also used by the original CLI."""
import cv2
from face_detection.verification import FaceVerifier, draw_faces


def run_deepface_authentication(student_id=None):
    student_id = student_id or input("Student ID: ").strip()
    verifier = FaceVerifier(student_id)
    cap = cv2.VideoCapture(0)
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            result = verifier.verify_frame(frame)
            draw_faces(frame, result["boxes"], guide=not result["verified"], verified=result["verified"])
            cv2.putText(frame, result["status"], (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.imshow("YuNet + SFace - Q to exit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_deepface_authentication()
