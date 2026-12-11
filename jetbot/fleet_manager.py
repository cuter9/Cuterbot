from jetbot import Camera
from jetbot import Robot
from jetbot import bgr8_to_jpeg
from jetbot import RoadCruiser
from jetbot import ObjectFollower
from jetbot.object_follower import object_center_detection

# from jetbot.utils import get_cls_dict_yolo, get_cls_dict_ssd
from traitlets import Float, Bool, Any, observe

import cv2
import numpy as np
# import traitlets

import time

'''
def object_center_detection(det):
    """Computes the center x, y coordinates of the object"""
    # print(self.matching_detections)
    bbox = det['bbox']
    center_x = (bbox[0] + bbox[2]) / 2.0 - 0.5
    center_y = (bbox[1] + bbox[3]) / 2.0 - 0.5
    object_center = (center_x, center_y)
    return object_center
'''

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
    # mean_view = Float(default_value=0).tag(config=True)
    # e_view = Float(default_value=0).tag(config=True)

    # blocked = Float(default_value=0).tag(config=True)
    is_detected = Bool(default_value=False).tag(config=True)

    def __init__(self, init_sensor_fm=False):

        # causing the  re-instantiation error of camera and robot motor,
        # which should be avoided when design the parent classes
        ObjectFollower.__init__(self, init_sensor_of=False)
        RoadCruiser.__init__(self, init_sensor_rc=False)

        # self.detections = None
        # self.matching_detections = None
        # self.object_center = None
        # self.closest_object = None
        # self.is_detecting = True
        # self.is_detected = False
        # self.is_loaded = False

        self.robot = None
        # self.capturer = None
        # self.fm_capturer = Camera()
        # self.fm_cap_width = self.fm_capturer.width
        # self.fm_cap_height = self.fm_capturer.height
        # self.fm_display_image = np.empty(shape=(self.fm_cap_height, self.fm_cap_width, 3), dtype=np.uint8).tobytes()
        # self.fm_display_image = self.of_display_image
        # self.fm_cap_image = np.empty((self.fm_cap_height, self.fm_cap_width, 3))

        if init_sensor_fm:
            self.robot = Robot.instance()
            # self.capturer = Camera()
            # self.img_width = self.capturer.width
            # self.img_height = self.capturer.height
            # self.width_display = self.capturer.width_display
            # self.height_display = self.capturer.height_display
            # self.fm_display_image = np.empty(shape=(self.height_display, self.width_display, 3), dtype=np.uint8).tobytes()
            # self.current_image = np.empty((self.img_height, self.img_width, 3))

        # self.default_speed = self.speed_fm
        # self.ob_detect_duration_max = 10

        self.speed_fm = self.speed_rc
        traitlets.dlink((self, 'speed_fm'), (self, 'speed_of'))
        traitlets.dlink((self, 'speed_gain_fm'), (self, 'speed_gain_of'))
        traitlets.dlink((self, 'speed_dev_fm'), (self, 'speed_dev_of'))
        traitlets.dlink((self, 'turn_gain_fm'), (self, 'turn_gain_of'))
        traitlets.dlink((self, 'steering_bias_fm'), (self, 'steering_bias_of'))
        traitlets.dlink((self, 'target_view_fm'), (self, 'target_view_of'))
        traitlets.dlink((self, 'of_display_image'), (self, 'fm_display_image'))

        self.enable_fm_exec = True
        self.execution_time_fm = []
        # self.fps = []

    @observe('next_of_external_control')
    def execute_fm(self, change):
        if not self.enable_fm_exec:
            return

        # if closest object is not detected and followed, do road cruising
        if not self.target_is_detected:
            self.speed_fm = self.speed_rc  # set fleet mge speed to road cruising speed (self.speed)
            self.enable_rc_exec = True
        else:
            self.enable_rc_exec =False

        # self.fm_display_image = self.of_display_image

    def start_fm(self):
        # self.load_object_detector()  # load object detector function in object follower module
        # self.load_road_cruiser()  # load_road_cruiser function in road_cruiser_trt module
        # self.capturer.unobserve_all()
        # self.unobserve_all()
        self.of_capturer.unobserve_all()
        self.rc_capturer.unobserve_all()

        print("Start running RC and OF for FM")
        self.start_of()
        self.start_rc()
        # enable the object follower and disable the road cruise first
        self.enable_rc_exec = False
        # set of_external_control = True will bypass the default internal control of object follower
        self.of_external_control = True
        # self.next_of_external_control.observe(self.execute_fm, names='value')

    def stop_fm(self):
        from jetbot.utils import plot_exec_time
        print("start stopping!")

        self.stop_rc()
        self.stop_of()
        # self.capturer.unobserve_all()
        time.sleep(1.0)
        self.robot.stop()
        # self.capturer.stop()
        # self.capturer.stop()

        # self.road_cruiser.stop_cruising(change)
        # plot execution time of road cruiser model processing
        cruiser_model_name = "road cruiser model"
        cruiser_model_str = self.cruiser_model.split("/")[-1].split('.')[0]
        plot_exec_time(self.execution_time_rc[1:], cruiser_model_name, cruiser_model_str)

        # plot execution time of fleet controller model processing
        follower_model_name = "fleet controller model"
        follower_model_str = self.follower_model.split("/")[-1].split(".")[0]
        plot_exec_time(self.execution_time_fm[1:], follower_model_name, follower_model_str)
        # plot_exec_time(self.execution_time[1:], self.fps[1:], model_name, self.follower_model.split(".")[0])
        # plt.show()
