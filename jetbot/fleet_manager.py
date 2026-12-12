from jetbot import Camera
from jetbot import Robot
from jetbot import bgr8_to_jpeg
from jetbot import RoadCruiser
from jetbot import ObjectFollower
from jetbot.object_follower import object_center_detection

# from jetbot.utils import get_cls_dict_yolo, get_cls_dict_ssd
from traitlets import Float, Bool, Any, observe, dlink, lock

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

        if init_sensor_fm:
            self.robot = Robot.instance()
            self.fm_capturer = Camera()
            self.fm_cap_width = self.fm_capturer.capture_width
            self.fm_cap_height = self.fm_capturer.capture_height
            self.fm_display_image = np.empty(shape=(self.fm_cap_height, self.fm_cap_width, 3),
                                             dtype=np.uint8).tobytes()
            self.fm_cap_image = np.empty((self.fm_cap_height, self.fm_cap_width, 3))

            self.of_cap_width = self.fm_cap_width
            self.of_cap_height = self.fm_cap_height
            self.of_display_image = fm_display_image
            self.of_cap_image = fm_cap_image

            self.rc_cap_width = self.fm_cap_width
            self.rc_cap_height = self.fm_cap_height
            self.rc_display_image = fm_display_image
            self.rc_cap_image = fm_cap_image

        # self.default_speed = self.speed_fm
        # self.ob_detect_duration_max = 10

        self.speed_of = self.speed_rc
        dlink((self, 'speed_of'), (self, 'speed_fm'))
        dlink((self, 'speed_gain_fm'), (self, 'speed_gain_of'))
        dlink((self, 'speed_dev_fm'), (self, 'speed_dev_of'))
        dlink((self, 'turn_gain_fm'), (self, 'turn_gain_of'))
        dlink((self, 'steering_bias_fm'), (self, 'steering_bias_of'))
        dlink((self, 'target_view_fm'), (self, 'target_view_of'))

        dlink((self, 'of_display_image'), (self, 'fm_display_image'))
        dlink((self, 'mean_view_of'), (self, 'mean_view_fm'))
        dlink((self, 'e_view_of'), (self, 'e_view_fm'))

        self.enable_fm_exec = True
        self.execution_time_fm = []
        # self.fps = []

    @observe('next_of_external_control')
    def execute_fm(self, change):
        if not self.enable_fm_exec:
            return

        # if closest object is not detected and followed, do road cruising
        if not self.target_is_detected:
            self.enable_rc_exec = True
            self.speed_of = self.speed_rc  # set fleet mge speed to road cruising speed (self.speed)
        else:
            self.enable_rc_exec =False

    def start_fm(self):
        # self.of_capturer.unobserve_all()
        # self.rc_capturer.unobserve_all()
        self.fm_capturer.unobserve_all()

        print("Start running RC and OF for FM")
        self.enable_rc_exec = False
        self.enable_of_exec = False

        self.start_rc()
        time.sleep(2.0)
        self.start_of()
        self.enable_of_exec = True

        self.fm_capturer.observe(self.execute_of, names='value')
        self.fm_capturer.observe(self.execute_rc, names='value')

    def stop_fm(self):
        from jetbot.utils import plot_exec_time
        print("start stopping fleet management!")

        self.stop_rc()
        self.stop_of()
        # self.capturer.unobserve_all()
        time.sleep(1.0)
        self.robot.stop()

