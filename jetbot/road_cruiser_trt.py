import time

import torch

import PIL.Image
import cv2

import numpy as np

import traitlets
from traitlets import HasTraits, Unicode, Float, Bytes
from torch2trt import TRTModule

from jetbot import Camera, bgr8_to_jpeg
from jetbot import Robot

from jetbot.utils.model_selection import ClassifierPreprocessV1
from jetbot.utils import CapImage, DisplayImage

class RoadCruiserTRT(HasTraits):
    cruiser_model = Unicode(default_value='').tag(config=True)
    type_cruiser_model = Unicode(default_value='').tag(config=True)
    cruiser_model_preprocess = Unicode(default_value='').tag(config=True)
    speed_rc = Float(default_value=0).tag(config=True)
    speed_gain_rc = Float(default_value=0.15).tag(config=True)
    steering_gain_rc = Float(default_value=0.08).tag(config=True)
    steering_dgain_rc = Float(default_value=1.5).tag(config=True)
    steering_bias_rc = Float(default_value=0.0).tag(config=True)
    steering_rc = Float(default_value=0.0).tag(config=True)
    x_slider = Float(default_value=0).tag(config=True)
    y_slider = Float(default_value=0).tag(config=True)
    rc_display_image = Bytes(default_value=b"").tag(config=True)

    def __init__(self, init_sensor_rc=False):
        super().__init__()

        self.trt_model_rc = TRTModule()
        self.preprocess = None

        self.robot = None

        self.is_display_rc_image = False
        self.init_sensor_rc = init_sensor_rc
        if init_sensor_rc:
            self.robot = Robot.instance()
            self.capturer = Camera()
            self.cap_width = self.capturer.capture_width
            self.cap_height = self.capturer.capture_height
            # self.rc_display_image = np.empty(shape=(self.rc_cap_height, self.rc_cap_width, 3),
            #                                  dtype=np.uint8).tobytes()
            # self.rc_cap_image = np.empty((self.rc_cap_height, self.rc_cap_width, 3))
            # self.cap_image = CapImage()
            # self.display_image = DisplayImage()
            self.rc_cap_image = np.empty((self.cap_height, self.cap_width, 3))
            # self.cap_image.value = np.empty((self.cap_height, self.cap_width, 3))
            # self.display_image.value = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()
            self.rc_display_image = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()
            self.is_display_rc_image = True

        self.angle = 0.0
        self.angle_last = 0.0
        self.execution_time = []
        self.x_slider = 0
        self.y_slider = 0
        self.speed_rc = self.speed_gain_rc

        self.device = torch.device('cuda')
        self.execution_time_rc = []
        self.enable_rc_exec = True

    # ---- Creating the Pre-Processing Function
    # 1. Convert from HWC layout to CHW layout
    # 2. Normalize using same parameters as we did during training (our camera provides values in [0, 255] range and training loaded images in [0, 1] range so we need to scale by 255.0
    # 3. Transfer the data from CPU memory to GPU memory
    # 4. Add a batch dimension
    def load_road_cruiser(self):

        print('path of cruiser model: %s' % self.cruiser_model)

        if "workspace" in self.cruiser_model:
            self.trt_model_rc.load_state_dict(torch.load(self.cruiser_model))
            # load preprocess for loaded cruiser model
            # use weights_only=True, ref: https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models
            model_config = torch.load(self.cruiser_model_preprocess)
            self.preprocess = ClassifierPreprocessV1(model_config)

        else:
            self.trt_model_rc.load_state_dict(torch.load('best_steering_model_xy_trt_' + self.cruiser_model + '.pth'))

        print("engine is built from pytorch model!")

    def preprocess_rc(self, image):
        image = PIL.Image.fromarray(image)
        image = self.preprocess(image, is_training=False).to(self.device).half()
        return image[None, ...]


    def rc_control(self):
        start_time = time.time()
        xy = self.trt_model_rc(self.preprocess_rc(self.rc_cap_image)).detach().float().cpu().numpy().flatten()
        # xy = self.trt_model_rc(self.preprocess_rc(self.cap_image.value)).detach().float().cpu().numpy().flatten()
        end_time = time.time()
        # self.execution_time.append(end_time - start_time + self.camera.cap_time)
        self.execution_time_rc.append(end_time - start_time)

        x = xy[0]           #  the range of x: -1(left) ~ +1(right)
        # y = (0.5 - xy[1]) / 2.0   # This is suitable for the image window without referring to central line
        y = (1 - xy[1])     # the range of y: 2(up) ~ 0(down) , This is suitable for the y data around 0, i.e. the central line is at the middle of image

        self.x_slider = x.item()
        self.y_slider = y.item()

        self.speed_rc = self.speed_gain_rc

        # angle = np.sqrt(xy)*np.arctan2(x, y)
        angle_1 = np.arctan2(x, y)                          # -0.5*pi ~ 0.5*pi
        self.angle = 0.5 * np.pi * np.tanh(0.5 * angle_1)   # -0.5*pi*0.22 ~ 0.5*pi*0.22
        pid = self.angle * self.steering_gain_rc + (self.angle - self.angle_last) * self.steering_dgain_rc
        self.angle_last = self.angle

        self.steering_rc = pid + self.steering_bias_rc

        self.robot.left_motor.value = max(min(self.speed_gain_rc + self.steering_rc, 1.0), 0.0)
        self.robot.right_motor.value = max(min(self.speed_gain_rc - self.steering_rc, 1.0), 0.0)


    def execute_rc(self, change):
        if not self.enable_rc_exec:
            return

        self.rc_cap_image = change['new']
        # self.cap_image.value = change['new']

        self.rc_control()

        # self.fps.append(1/(end_time - start_time))
        if self.is_display_rc_image:
            # self.display_image.value = bgr8_to_jpeg(self.cap_image.value)
            # self.display_image.value = bgr8_to_jpeg(self.rc_cap_image)
            self.rc_display_image = bgr8_to_jpeg(self.rc_cap_image)


    # We accomplish that with the observe function.
    def start_rc(self):
        self.load_road_cruiser()
        print("start running road cruiser!")

        if self.init_sensor_rc:
            self.capturer.unobserve_all()
            self.capturer.observe(self.execute_rc, names='value')

        # self.enable_rc_exec = True

    def stop_rc(self):
        from jetbot.utils import plot_exec_time
        print("start stopping road cruiser!")

        if self.init_sensor_rc:
            self.capturer.unobserve_all()
            time.sleep(1.0)
            self.robot.stop()
            self.capturer.stop()

        # plot execution time of road cruiser model processing
        model_name = 'road cruiser model'
        cruiser_model_name = self.cruiser_model.split("/")[-1].split('.')[0]
        plot_exec_time(self.execution_time_rc[1:], model_name, cruiser_model_name)
        # plt.show()
