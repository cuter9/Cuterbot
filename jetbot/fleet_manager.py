from jetbot import Camera
from jetbot import Robot
from jetbot import bgr8_to_jpeg
from jetbot import RoadCruiser
from jetbot import ObjectFollower
from jetbot.object_follower import object_center_detection

# from jetbot.utils import get_cls_dict_yolo, get_cls_dict_ssd
from traitlets import Float, Bool, Any, observe, dlink, Bytes
# from jetbot.utils import CapImage, DisplayImage

import cv2
import numpy as np
import time

def norm(vec):
    """Computes the length of the 2D vector"""
    return np.sqrt(vec[0] ** 2 + vec[1] ** 2)


class Fleeter(ObjectFollower, RoadCruiser):
    # model parameters
    # inheritance of the model parameters from ObjectFollower and RoadCruiser
    fm_display_image = Any()
    conf_th = Float(default_value=0.5).tag(config=True)

    speed_fm = Float(default_value=0.10).tag(config=True)
    speed_gain_fm = Float(default_value=0.01).tag(config=True)
    speed_dev_fm = Float(default_value=0.5).tag(config=True)
    turn_gain_fm = Float(default_value=0.3).tag(config=True)
    steering_bias_fm = Float(default_value=0.0).tag(config=True)
    target_view_fm = Float(default_value=0.6).tag(config=True)
    mean_view_fm = Float(default_value=0).tag(config=True)
    e_view_fm = Float(default_value=0).tag(config=True)

    def __init__(self, init_sensor_fm=False):

        # causing the  re-instantiation error of camera and robot motor,
        # which should be avoided when design the parent classes
        ObjectFollower.__init__(self, init_sensor_of=False)
        RoadCruiser.__init__(self, init_sensor_rc=False)

        self.robot = None

        # self.is_display_fm_image = False
        self.init_sensor_fm = init_sensor_fm
        if init_sensor_fm:
            self.robot = Robot.instance()
            self.capturer = Camera()
            self.cap_width = self.capturer.capture_width
            self.cap_height = self.capturer.capture_height

            self.rc_cap_image = np.empty((self.cap_height, self.cap_width, 3))
            self.of_cap_image = np.empty((self.cap_height, self.cap_width, 3))

            self.fm_display_image = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()

        # self.ob_detect_duration_max = 10
        self.of_external_control = True
        self.speed_of = self.speed_rc
        dlink((self, 'speed_of'), (self, 'speed_fm'))
        dlink((self, 'speed_gain_fm'), (self, 'speed_gain_of'))
        dlink((self, 'speed_dev_fm'), (self, 'speed_dev_of'))
        dlink((self, 'turn_gain_fm'), (self, 'turn_gain_of'))
        dlink((self, 'steering_bias_fm'), (self, 'steering_bias_of'))
        dlink((self, 'target_view_fm'), (self, 'target_view_of'))

        dlink((self, 'mean_view_of'), (self, 'mean_view_fm'))
        dlink((self, 'e_view_of'), (self, 'e_view_fm'))

        self.execution_time_fm = []
        # self.fps = []

    def no_target_control_fm(self):
        self.rc_control()
        self.speed_of = self.speed_rc  # set fleet mge speed to road cruising speed (self.speed)

    def execute_fm(self, change):
        self.of_cap_image = change['new']
        self.rc_cap_image = self.of_cap_image.copy()
        self.run_objects_detection()
        # print(f"objects_is_detected: {self.objects_is_detected}")
        # the motor control only activated if objects_is_detected is True
        # if closest object is not detected and followed, do road cruising
        self.of_control(self.no_target_control_fm)
        self.mark_objects()
        self.fm_display_image = bgr8_to_jpeg(self.of_cap_image)

        # print(f"enable_rc_exec: {self.enable_rc_exec}; enable_of_exec: {self.enable_of_exec}")

    def execute_fm_1(self, change):
        self.of_cap_image = change['new']
        self.rc_cap_image = self.of_cap_image.copy()
        self.run_objects_detection()
        # print(f"objects_is_detected: {self.objects_is_detected}")
        # the motor control only activated if objects_is_detected is True
        # if closest object is not detected and followed, do road cruising
        if not self.target_is_detected:
            # hand motor control over to road cruiser
            self.rc_control()
            self.speed_of = self.speed_rc  # set fleet mge speed to road cruising speed (self.speed)
        else:
            self.of_control()

        self.mark_objects()
        self.fm_display_image = bgr8_to_jpeg(self.of_cap_image)

        # print(f"enable_rc_exec: {self.enable_rc_exec}; enable_of_exec: {self.enable_of_exec}")


    def start_fm(self):
        self.capturer.unobserve_all()
        print("Start running RC and OF for FM")

        self.start_rc()
        self.start_of()

        self.capturer.observe(self.execute_fm, names='value')

    def stop_fm(self):
        print("start stopping fleet management!")
        self.capturer.unobserve_all()

        self.robot.stop()
        time.sleep(1.0)
        self.stop_rc()
        self.stop_of()
        self.capturer.stop()

        # self.capturer.unobserve_all()
        # time.sleep(1.0)


