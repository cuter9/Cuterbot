import os

DEFAULT_CAMERA = os.environ.get('JETBOT_DEFAULT_CAMERA', 'opencv_gst_camera')
# print(DEFAULT_CAMERA)
if DEFAULT_CAMERA == 'zmq_camera':
    from .zmq_camera import ZmqCamera
    Camera = ZmqCamera
    print("ZQM camera service is used for image capture service subscription")
else:
    from .opencv_gst_camera import OpenCvGstCamera
    Camera = OpenCvGstCamera
    print("Opencv gst camera is used for image capture service")
