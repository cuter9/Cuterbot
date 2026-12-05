import os
import cv2
import sys
os.environ["JETBOT_DEFAULT_CAMERA"] = "zmq_camera"
WINDOW_NAME = 'Zqm_Camera_Test'
# from jetbot import Camera, bgr8_to_jpeg

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)

from jetbot.camera import Camera

cap = Camera()

def bgr8_to_jpeg(value, quality=75):
    return bytes(cv2.imencode('.jpg', value)[1])

def execute(change):
    image = change['new']
    if image is None or getattr(image, 'size', 0) == 0:
        return
    print(type(image), getattr(image, "dtype", None), getattr(image, "shape", None))
    cv2.imshow(WINDOW_NAME, cv2.resize(image, (int(cap.width_display), int(cap.height_display)),
                                                    interpolation=cv2.INTER_LINEAR))
    cv2.waitKey(0)

cap.observe(execute, names='value')
cap.stop()