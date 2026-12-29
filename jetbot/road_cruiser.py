import time

import torch

import PIL.Image
import cv2

import numpy as np
import torchvision

from traitlets import HasTraits, Float, Unicode, Bytes, Dict, Int, List, default
import traitlets

from jetbot import Camera, bgr8_to_jpeg
from jetbot import Robot
from jetbot.utils.model_selection import load_model, ClassifierPreprocessV1
from jetbot.utils.utils import PowerRecord


class RoadCruiser(HasTraits):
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
    use_gpu = Unicode(default_value='gpu').tag(config=True)
    rc_display_image = Bytes(default_value=b"").tag(config=True)
    execution_time_rc = Dict(key_trait=Unicode(), value_trait=List(),
                             default_value={"model": [], "controller": []}).tag(config=True)
    power_consumption_rc = Dict(key_trait=Unicode(), value_trait=Dict(key_trait=Unicode(),
                                                                      value_trait=List(Float()),
                                                                      ),).tag(config=True)

    @default("power_consumption_rc")
    def _default_power_consumption_rc(self):
        # Runs fresh for every new PowerMonitor() instance
        return {
            "System": {"time": [], "avg_power": [], "max_power": []},
            "CPU": {"time": [], "avg_power": [], "max_power": []},
            "GPU": {"time": [], "avg_power": [], "max_power": []},
        }

    def __init__(self, init_sensor_rc=False, **kwargs):
        super().__init__(**kwargs)

        self.cruiser_model_type_pth = None
        self.cruiser_model_pth = None
        self.preprocess = None
        self.cruiser_model_preprocess_pth = None

        self.init_sensor_rc = init_sensor_rc
        if init_sensor_rc:
            self.robot = Robot.instance()
            self.capturer = Camera()
            self.cap_width = self.capturer.capture_width
            self.cap_height = self.capturer.capture_height

            self.rc_cap_image = np.empty((self.cap_height, self.cap_width, 3))
            self.rc_display_image = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()

        self.angle = 0.0
        self.angle_last = 0.0
        self.x_slider = 0
        self.y_slider = 0

        self.enable_rc_exec = True
        #　self.execution_time_rc = []
        self.observe(self.select_gpu, names=['use_gpu'])
        self.device = None
        self.rc_is_loaded = True

        self.pwr_record = PowerRecord()


    def load_road_cruiser(self):
        pth_model_name = self.cruiser_model.split('/')[-1].split('.')[0].split('_', 4)[-1].split('-')[0]
        print('pytorch model name: %s' % pth_model_name)
        self.cruiser_model_pth, self.cruiser_model_type_pth, self.cruiser_model_preprocess_pth = load_model(
            pth_model_name=pth_model_name,
            pretrained=False)
        if self.cruiser_model_pth is None:
            self.rc_is_loaded = False
            print(
                f"{pth_model_name} is not available in the current torchvision version {torchvision.__version__}")
            return

        print('path of cruiser model: %s' % self.cruiser_model)
        print('use %s for inference.' % self.use_gpu)

        self.cruiser_model_pth.load_state_dict(torch.load(self.cruiser_model))
        self.cruiser_model_preprocess_pth = torch.load(self.cruiser_model_preprocess)

        model_config = self.cruiser_model_preprocess_pth
        self.preprocess = ClassifierPreprocessV1(model_config)

        if self.use_gpu == 'gpu':
            print("torch cuda version : ", torch.version.cuda)
            print("cuda is available for pytorch: ", torch.cuda.is_available())
            self.device = torch.device('cuda')
            self.cruiser_model_pth.to(self.device)
            self.cruiser_model_pth.eval().half()

        elif self.use_gpu == 'cpu':
            self.device = torch.device('cpu')
            self.cruiser_model_pth.to(self.device)
            self.cruiser_model_pth.eval()

    def select_gpu(self, change):
        self.use_gpu = change['new']

    # ---- Creating the Pre-Processing Function
    # 1. Convert from HWC layout to CHW layout
    # 2. Normalize using same parameters as we did during training (our camera provides values in [0, 255] range and training loaded images in [0, 1] range so we need to scale by 255.0
    # 3. Transfer the data from CPU memory to GPU memory
    # 4. Add a batch dimension

    def preprocess_rc(self, image):
        # tv = int(torchvision.__version__.split(".")[1])  # torchvision version
        image = PIL.Image.fromarray(image)
        # "v1" for torchvision transform v1
        if self.use_gpu == 'gpu':
            image = self.preprocess(image, is_training=False).to(self.device).half()
        elif self.use_gpu == 'cpu':
            image = self.preprocess(image, is_training=False).to(self.device)

        return image[None, ...]


    def rc_control(self):

        start_time = time.time()
        self.pwr_record.start()
        xy = self.cruiser_model_pth(self.preprocess_rc(self.rc_cap_image)).detach().float().cpu().numpy().flatten()
        # xy = self.cruiser_model_pth(self.preprocess_rc(self.cap_image.value)).detach().float().cpu().numpy().flatten()
        end_time = time.time()
        self.execution_time_rc["model"].append(end_time - start_time)
        self.pwr_record.stop()
        self.pwr_record.power_stats()
        self.power_consumption_rc["System"]["time"].append(end_time)
        self.power_consumption_rc["System"]["avg_power"].append(float(self.pwr_record.avg_power)) # convert np.float64 type data to float for list
        self.power_consumption_rc["System"]["max_power"].append(float(self.pwr_record.max_power))

        start_time = time.time()
        x = xy[0]           #  the range of x: -1(left) ~ +1(right)
        # y = (0.5 - xy[1]) / 2.0  # This is suitable for the image window without referring to the central line
        y = (1 - xy[1])     # range of y : 2(up) ~ 0(down). This is suitable for the y data around 0, i.e. the central line is at the middle of image

        self.x_slider = x.item()
        self.y_slider = y.item()

        self.speed_rc = self.speed_gain_rc

        # angle = np.sqrt(xy)*np.arctan2(x, y)
        angle_1 = np.arctan2(x, y)                              # -0.5*pi ~ 0.5*pi
        self.angle = 0.5 * np.pi * np.tanh(0.5 * angle_1)       # -0.5*pi*0.22 ~ 0.5*pi*0.22
        pid = self.angle * self.steering_gain_rc + (self.angle - self.angle_last) * self.steering_dgain_rc
        self.angle_last = self.angle

        self.steering_rc = pid + self.steering_bias_rc

        # the speed limit is set by alpha value of Motor Class in robot.py to 0.8
        self.robot.left_motor.value = max(min(self.speed_gain_rc + self.steering_rc, 1.0), 0.0)
        self.robot.right_motor.value = max(min(self.speed_gain_rc - self.steering_rc, 1.0), 0.0)
        # end_time = time.time()
        self.execution_time_rc["controller"].append(time.time() - start_time)


    def execute_rc(self, change):
        # global angle, angle_last
        self.rc_cap_image = change['new']

        self.rc_control()
        self.rc_display_image = bgr8_to_jpeg(self.rc_cap_image)


    # We accomplish that with the observe function.
    def start_rc(self):
        self.load_road_cruiser()

        if self.rc_is_loaded:
            print("start running road cruiser!")
            if self.init_sensor_rc:
                self.capturer.unobserve_all()
                self.capturer.observe(self.execute_rc, names='value')
        else:
            print("The model can not be loaded, start stopping!")
            self.stop_rc()

    def stop_rc(self):
        from jetbot.utils import plot_exec_time
        print("start stopping road cruiser!")
        self.capturer.unobserve_all()
        time.sleep(1.0)

        self.robot.stop()
        self.capturer.stop()

        # plot execution time of road cruiser model processing
        model_name = "road cruiser model"
        cruiser_model_str = self.cruiser_model.split("/")[-1].split('.')[0]
        # plot_exec_time(self.execution_time_rc[1:], model_name, cruiser_model_str)
        plot_exec_time(self.execution_time_rc["model"][1:] + self.execution_time_rc["controller"][1:], model_name,
                       "Overall System")
        plot_exec_time(self.execution_time_rc["model"][1:], model_name,
                       cruiser_model_str)
        plot_exec_time(self.execution_time_rc["controller"][1:], model_name,
                       "Controller")
        plot_exec_time(self.power_consumption_rc["System"]["avg_power"][1:], model_name,
                       "Average Power Consumption")
        plot_exec_time(self.power_consumption_rc["System"]["max_power"][1:], model_name,
                       "Maximum Power Consumption")
