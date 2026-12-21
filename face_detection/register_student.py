import re

import cv2

from face_detection.verification import FaceLocator, draw_faces, framing_hint, quality_hint

from face_detection.student_manager import (
    create_base_folders,
    create_student_folder,
    register_student_info,
    get_student_profile_path,
    student_exists
)


def register_student():
    create_base_folders()

    print("===== Student Registration =====")

    student_id = input("Enter student ID, example STU001: ").strip()
    full_name = input("Enter full name: ").strip()
    class_name = input("Enter class name, example class_01: ").strip()

    if not student_id or not full_name or not class_name:
        print("Error: student ID, full name, and class name are required.")
        return

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", student_id):
        print("Use a dashboard-compatible student ID (1-40 letters, digits, _ or -).")
        return
    if not re.fullmatch(r"[\w -]+", class_name):
        print("Use letters, numbers, spaces, _ or - in the class name.")
        return

    if student_exists(student_id):
        print(f"Error: Student with ID {student_id} already exists.")
        return

    locator = FaceLocator()
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("Camera could not be opened.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("Press s to save a clear, centered photo or q to cancel.")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read camera frame.")
                return
            h, w = frame.shape[:2]
            faces = locator.locate(frame)
            hint = "Keep exactly one face in view"
            if len(faces) == 1:
                hint = framing_hint(faces[0], w, h)
                if not hint:
                    x, y, fw, fh = map(int, faces[0][:4])
                    hint = quality_hint(cv2.resize(frame[y:y+fh, x:x+fw], (112, 112)))
            preview = frame.copy()
            boxes = [(x/w, y/h, (x+fw)/w, (y+fh)/h) for x,y,fw,fh,*_ in faces]
            draw_faces(preview, boxes, guide=True, verified=not hint)
            cv2.putText(preview, hint or "Ready - S to save, Q to cancel", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 230, 255), 2, cv2.LINE_AA)
            cv2.imshow("Register Student", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord("s") and not hint:
                ok, photo = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise IOError("Could not encode profile photo")
                # Apply the same aligned quality checks to the actual JPEG used later.
                from face_detection.verification import FaceVerifier
                try:
                    FaceVerifier(reference=cv2.imdecode(photo, cv2.IMREAD_COLOR))
                except ValueError as error:
                    print(error)
                    continue
                create_student_folder(class_name, student_id)
                path = get_student_profile_path(class_name, student_id)
                photo.tofile(path)
                register_student_info(student_id, full_name, class_name, path)
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    register_student()
