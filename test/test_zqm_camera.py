import os
import cv2
import sys
os.environ["JETBOT_DEFAULT_CAMERA"] = "zmq_camera"
WINDOW_NAME = 'Zqm_Camera_Test'
# from jetbot import Camera, bgr8_to_jpeg
os.environ["DISPLAY"] = "localhost:10.0"
# os.environ["XAUTHORITY"] = "/home/cuterbot/.Xauthority"
# pycharm setting OPENBLAS_CORETYPE=ARMV8;PYDEVD_USE_CYTHON=NO;PYDEVD_USE_FRAME_EVAL=NO;QT_API=none;DISPALY=localhost:10.0
# pycharm setting OPENBLAS_CORETYPE=ARMV8; works well
sys.path.append('/home/cuterbot/Cuterbot/jetbot')
from camera import Camera

cap = Camera()

def bgr8_to_jpeg(value, quality=75):
    return bytes(cv2.imencode('.jpg', value)[1])

def execute(change):
    image = change['new']
    if image is None or getattr(image, 'size', 0) == 0:
        return
    print(type(image), getattr(image, "dtype", None), getattr(image, "shape", None))
    cv2.imshow(WINDOW_NAME, cv2.resize(image, (int(640), int(640)), interpolation=cv2.INTER_LINEAR))
    # bgr8_to_jpeg() 通常是給 Jupyter Notebook 的 ipywidgets.Image（例如 NVIDIA JetBot 的範例）或 網頁串流 顯示用的，不能直接丟給本機視窗的 cv2.imshow()
    # cv2.imshow(WINDOW_NAME, bgr8_to_jpeg(cv2.resize(image, (int(640), int(640)), interpolation=cv2.INTER_LINEAR)))

    key = cv2.waitKey(1) & 0xFF  # 取低 8 位元，跨平台相容性較佳
    if key == ord("q") or key == 27:  # 27 是 Esc
        cap.stop()
        cv2.destroyAllWindows()

cap.observe(execute, names='value')
# cap.stop()