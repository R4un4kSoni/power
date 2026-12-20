import cv2
import mediapipe as mp
import time

mpHand = mp.solution.hands
hands = mp.Hands.Hands()

def open_camera():
    for index in (0, 1, 2):
        camera = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if camera.isOpened():
            return camera, index
        camera.release()
    return None, None


camera, camera_index = open_camera()
if camera is None:
    raise SystemExit(
        "No accessible camera found. Check that OBS Virtual Camera is running."
    )

print(f"Using camera {camera_index}. Press q to quit.")

try:
    while True:
        success, image = camera.read()
        imgRGB = cv2.cvtColor(image , cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)
        if not success:
            print("Camera stopped providing frames.")
            break

        cv2.imshow("Camera", image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()