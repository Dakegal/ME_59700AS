import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory
import os

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[y, x]
        print(f"HSV at ({x},{y}): H={h}, S={s}, V={v}")

video_path = "/home/kkolani/Downloads/lab4_video.avi"
cap = cv2.VideoCapture(video_path)  # or video file
fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(3000 / fps)

cv2.namedWindow("Feed")
cv2.setMouseCallback("Feed", mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Feed", frame)
    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
