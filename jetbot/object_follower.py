#!/usr/bin/env python
# coding: utf-8

# # Object Following - Live Demo
# 
# In this notebook we'll show how you can follow an object with JetBot!  We'll use a pre-trained neural network
# that was trained on the [COCO dataset](http://cocodataset.org) to detect 90 different common objects.  These include
# 
# * Person (index 0)
# * Cup (index 47)
# 
# and many others (you can check [this file](https://github.com/tensorflow/models/blob/master/research/object_detection/data/mscoco_complete_label_map.pbtxt) for a full list of class indices).  The model is sourced from the [TensorFlow object detection API](https://github.com/tensorflow/models/tree/master/research/object_detection),
# which provides utilities for training object detectors for custom tasks also!  Once the model is trained, we optimize it using NVIDIA TensorRT on the Jetson Nano.
# 
# This makes the network very fast, capable of real-time execution on Jetson Nano!  We won't run through all of the training and optimization steps in this notebook though.
# 
# Anyways, let's get started.  First, we'll want to import the ``ObjectDetector`` class which takes our pre-trained SSD engine.

# ### Compute detections on single camera image

# In[ ]:

# from queue import Empty
import torch
import torch.nn.functional as F

import torchvision

import cv2
import numpy as np
import traitlets

from jetbot import Camera
from jetbot import Robot
from jetbot import bgr8_to_jpeg
from jetbot.utils import get_cls_dict_yolo, get_cls_dict_ssd
import time
from jetbot import ObjectDetector

from jetbot.utils import CapImage, DisplayImage

# model = ObjectDetector('ssd_mobilenet_v2_coco_onnx.engine')
# model = ObjectDetector_YOLO('yolov4-288.engine')


# class ObjectFollower(traitlets.HasTraits):
def norm(vec):
    """Computes the length of the 2D vector"""
    return np.sqrt(vec[0] ** 2 + vec[1] ** 2)


def object_center_detection(det):
    """Computes the center x, y coordinates of the object"""
    # print(self.matching_detections)
    bbox = det['bbox']
    # print(f"object _detection box: {bbox}")
    center_x = (bbox[0] + bbox[2]) / 2.0 - 0.5
    center_y = (bbox[1] + bbox[3]) / 2.0 - 0.5
    object_center = (center_x, center_y)
    return object_center


class ObjectFollower(ObjectDetector):
    follower_model = traitlets.Unicode(default_value='').tag(config=True)
    type_follower_model = traitlets.Unicode(default_value='').tag(config=True)
    conf_th = traitlets.Float(default_value=0.5).tag(config=True)
    of_display_image = traitlets.Bytes(default_value=b"").tag(config=True)
    label = traitlets.Integer(default_value=1).tag(config=True)
    label_text = traitlets.Unicode(default_value='').tag(config=True)
    speed_of = traitlets.Float(default_value=0).tag(config=True)
    speed_gain_of = traitlets.Float(default_value=0.15).tag(config=True)
    speed_dev_of = traitlets.Float(default_value=0.5).tag(config=True)
    turn_gain_of = traitlets.Float(default_value=0.3).tag(config=True)
    steering_bias_of = traitlets.Float(default_value=0.0).tag(config=True)
    target_view_of = traitlets.Float(default_value=0.6).tag(config=True)
    mean_view_of = traitlets.Float(default_value=0).tag(config=True)
    e_view_of = traitlets.Float(default_value=0).tag(config=True)
    search_speed_of = traitlets.Float(default_value=0.2).tag(config=True)
    target_is_detected = traitlets.Bool(default_value=False).tag(config=True)
    objects_is_detected = traitlets.Bool(default_value=False).tag(config=True)
    # next_of_control = traitlets.Bool(default_value=False).tag(config=True)
    # next_of_external_control = traitlets.Bool(default_value=False).tag(config=True)
    blocked_prob = traitlets.Float(default_value=0.0).tag(config=True)

    def __init__(self, init_sensor_of=False):

        super().__init__()
        self.target_is_detected = False
        self.objects_is_detected = False
        self.detections = None
        self.matching_detections = None
        self.object_center = None
        self.closest_object = None
        self.speed_of = 0.0

        self.robot = None

        self.is_display_of_image = False
        self.init_sensor_of = init_sensor_of
        if init_sensor_of:
            self.robot = Robot.instance()
            self.capturer = Camera()
            self.cap_width = self.capturer.capture_width
            self.cap_height = self.capturer.capture_height
            # self.of_display_image = np.empty(shape=(self.of_cap_height, self.of_cap_width, 3), dtype=np.uint8).tobytes()
            # self.of_cap_image = np.empty((self.of_cap_height, self.of_cap_width, 3))
            # self.cap_image = CapImage()
            # self.display_image = DisplayImage()
            self.of_cap_image = np.empty((self.cap_height, self.cap_width, 3))
            # self.cap_image.value = np.empty((self.cap_height, self.cap_width, 3))
            self.of_display_image = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()
            # self.display_image.value = np.empty(shape=(self.cap_height, self.cap_width, 3), dtype=np.uint8).tobytes()
            self.is_display_of_image = True

        self.ob_detect_duration_max = 10
        self.ob_detect_count = 0

        self.target_view_of = 0.5
        self.mean_view_of = 0
        self.mean_view_prev_of = 0
        self.e_view_of = 0
        self.e_view_prev_of = 0

        self.execution_time_of = []
        self.enable_of_exec = True
        self.of_external_control = False
        # self.next_of_external_control = False

    def load_object_detector(self):

        # self.object_detector = None
        self.engine_path = self.follower_model  # set the engine_path in object detection module
        self.type_model_od = self.type_follower_model  # set the type_model in object detection module

        # avoider_model='../collision_avoidance/best_model.pth'
        # self.obstacle_detector = Avoider(model_params=self.avoider_model)

        # load object detection engine function in object detection module
        print('path of object detector model: %s' % self.follower_model)
        self.load_od_engine()

    def run_objects_detection(self):
        start_time = time.time()
        # self.detections = self.execute_od(self.cap_image.value) # function in object detection for executing trt engine
        self.detections = self.execute_od(self.of_cap_image) # function in object detection for executing trt engine
        end_time = time.time()
        self.execution_time_of.append(end_time - start_time)

        self.matching_detections = [d for d in self.detections[0] if d['label'] == int(self.label)]
        if int(self.label) >= 0:
            if self.type_follower_model == "SSD" or self.type_follower_model == "SSD_FPN":
                self.label_text = get_cls_dict_ssd('coco')[int(self.label)]
            elif self.type_follower_model == "YOLO" or self.type_follower_model == "YOLO_v7":
                self.label_text = get_cls_dict_yolo('coco')[int(self.label)]
        else:
            self.label_text = " Not defined !"
        # print(int(self.label), "\n", self.matching_detections)

        if len(self.matching_detections) > 0:
             self.objects_is_detected = True
             self.closest_object_detection()

        else:
            # to prevent the temporarily lost of the target detection for ob_detect_count times
            if self.ob_detect_count <= 0:
                # self.robot.forward(float(self.speed_gain_of))
                self.robot.left(self.search_speed_of)
                self.mean_view_of = 0.0
                self.mean_view_prev_of = 0.0
                self.objects_is_detected = False
                self.target_is_detected = False
            else:
                self.ob_detect_count -= 1

        # toggle the next_of_control to fire the observer next_of_control and its handler def _next_of_control(self, change)
        # self.next_of_control = not self.next_of_control
        # print(f'next_of_control: {self.next_of_control}')
        # self._next_of_control()

    def closest_object_detection(self):
        """Finds the detection closest to the image center"""
        self.closest_object = None
        for det in self.matching_detections:
            # if (norm(object_center_detection(det)) < norm(object_center_detection(self.closest_object)) or self.closest_object) is None:
            #    self.closest_object = det
            if self.closest_object is None:
                 self.closest_object = det
            elif norm(object_center_detection(det)) < norm(object_center_detection(self.closest_object)):
                self.closest_object = det

            # if self.closest_object is not None:
            # print(self.closest_object['bbox'])
            self.target_is_detected = True
            self.ob_detect_count = self.ob_detect_duration_max
            assert self.closest_object is not None, "The closest object is not found!"

    # @traitlets.observe('next_of_control')
    # def _next_of_control(self, change):
    def of_control(self):

        # print(f"next_of_control_change:{change}")
        if self.objects_is_detected:
            bbox = self.closest_object['bbox']
            # self.ob_detect_count = self.ob_detect_duration_max
            self.mean_view_of = 0.4 * (bbox[2] - bbox[0]) + 0.6 * self.mean_view_prev_of
            self.e_view_of = self.target_view_of - self.mean_view_of
            if np.abs(self.e_view_of / self.target_view_of) > 0.1:
                self.speed_of = self.speed_of + self.speed_gain_of * self.e_view_of + self.speed_dev_of * (
                        self.e_view_of - self.e_view_prev_of)
            self.mean_view_prev_of = self.mean_view_of
            self.e_view_prev_of = self.e_view_of

            # otherwise steer towards target
            # move robot forward and steer proportional target's x-distance from center
            center = object_center_detection(self.closest_object)
            # print(f"center: {center}; target box (x_r, y_t, x_l, y_b):{self.closest_object['bbox']}")
            self.robot.set_motors(
                max(min(float(self.speed_of + self.turn_gain_of * center[0] + self.steering_bias_of), 1.0), -1.0),
                max(min(float(self.speed_of - self.turn_gain_of * center[0] + self.steering_bias_of), 1.0), -1.0)
            )

        else:
            if not self.of_external_control:
                # reset speed_of to 0.0 for next start following control
                self.speed_of = 0.0
                self.robot.set_motors(self.search_speed_of, -self.search_speed_of)  # turn around to find an object
            # else:
                # self.next_of_external_control = not self.next_of_external_control

    def mark_objects(self):

        for det in self.detections[0]:
            bbox = det['bbox']
            cv2.rectangle(self.of_cap_image, (int(self.cap_width * bbox[0]), int(self.cap_height * bbox[1])),
                          (int(self.cap_width * bbox[2]), int(self.cap_height * bbox[3])), (255, 0, 0), 2)
        if self.objects_is_detected:
            bbox = self.closest_object['bbox']
            cv2.rectangle(self.of_cap_image, (int(self.cap_width * bbox[0]), int(self.cap_height * bbox[1])),
                          (int(self.cap_width * bbox[2]), int(self.cap_height * bbox[3])), (0, 255, 0), 5)

    def start_of(self):
        # self.unobserve_all()
        self.load_object_detector()
        # self.enable_of_exec = True
        print("start running object follower!")

        if self.init_sensor_of:
            self.capturer.unobserve_all()
            self.capturer.observe(self.execute_of, names='value')


    def execute_of(self, change):
        # print(f"enable_of_exec: {self.enable_of_exec}")
        if not self.enable_of_exec:
            return

        self.of_cap_image = change['new']
        # self.cap_image.value = change['new']

        # print(image)

        # compute all detected objects
        self.run_objects_detection()
        self.of_control()

        # if self.of_external_control:
        #    self.next_of_external_control = not self.next_of_external_control

        # print(self.detections)

        if self.is_display_of_image:
            self.mark_objects()
            # the objects and target boxes will be added to self.of_cap_image after run_objects_detection
            # self.display_image.value = bgr8_to_jpeg(self.cap_image.value)
            # self.display_image.value = bgr8_to_jpeg(self.of_cap_image)
            self.of_display_image = bgr8_to_jpeg(self.of_cap_image)

        # print("ok!")


    def stop_of(self):
        from jetbot.utils import plot_exec_time
        print("stop running object follower!")
        self.enable_of_exec = False

        if self.init_sensor_of:
            self.capturer.unobserve_all()
            time.sleep(1.0)
            self.robot.stop()
            self.capturer.stop()

        # plot execution time of object follower model processing
        model_name = "object follower model"
        model_name_str = self.follower_model.split('/')[-1].split('.')[0]
        plot_exec_time(self.execution_time_of[1:], model_name, model_name_str)
        # plot_exec_time(self.execution_time[1:], self.fps[1:], model_name, self.follower_model.split('.')[0])
        # plt.show()


class Avoider(traitlets.HasTraits):

    prob_blocked = traitlets.Float(default_value=0).tag(config=True)
    is_blocked = traitlets.Bool(default_value=False).tag(config=True)
    next_av_control = traitlets.Bool(default_value=False).tag(config=True)
    search_speed_av = traitlets.Float(default_value=0.2).tag(config=True)
    forward_speed_av = traitlets.Float(default_value=0.2).tag(config=True)

    def __init__(self, model_params='../collision_avoidance/best_model.pth'):
        self.model_params = model_params
        self.collision_model = torchvision.models.alexnet(pretrained=False)
        self.collision_model.classifier[6] = torch.nn.Linear(self.collision_model.classifier[6].in_features, 2)
        self.collision_model.load_state_dict(torch.load(self.model_params))
        # collision_model.load_state_dict(torch.load('../collision_avoidance/best_model.pth'))
        self.device = torch.device('cuda')
        self.collision_model = self.collision_model.to(self.device)
        # self.prob_blocked = 0

        self.av_capturer = Camera()
        self.av_cap_width = self.av_capturer.capture_width
        self.av_cap_height = self.av_capturer.capture_height
        self.av_display_image = np.empty(shape=(self.av_cap_height, self.av_cap_width, 3),
                                     dtype=np.uint8).tobytes()
        self.av_cap_image = np.empty((self.av_cap_height, self.av_cap_width, 3))

        self.enable_av_exec = True

    def detect(self, image):
        collision_output = self.collision_model(self.preprocess(image)).detach().cpu()
        self.prob_blocked = float(F.softmax(collision_output.flatten(), dim=0)[0])
        # blocked_widget.value = prob_blocked
        if self.prob_blocked > 0.5:
            self.is_blocked = True
        else:
           self.is_blocked = False

        self.next_av_control = not self.next_av_control

    def preprocess(self, camera_value):
        # global device
        mean = 255.0 * np.array([0.485, 0.456, 0.406])
        stdev = 255.0 * np.array([0.229, 0.224, 0.225])
        normalize = torchvision.transforms.Normalize(mean, stdev)
        x = camera_value
        x = cv2.resize(x, (224, 224))
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        x = x.transpose((2, 0, 1))
        x = torch.from_numpy(x).float()
        x = normalize(x)
        x = x.to(self.device)
        x = x[None, ...]
        return x

    @traitlets.observe('next_av_control')
    def _next_av_control(self, change):
        # ** execute collision model to determine if blocked
        if self.is_blocked:
            self.robot.set_motors(self.search_speed_av, -self.search_speed_av)
        else:
            self.robot.forward(self.forward_speed_av)
        return

    def start_av(self):
        self.unobserve_all()
        self.av_capturer.unobserve_all()
        self.enable_av_exec = True

        print("start running Avoider!")
        self.av_capturer.observe(self.execute_av, names='value')

    def execute_av(self, change):
        self.av_cap_image = change['new']
        # print(image)
        self.detect(self.av_cap_image)

        self.av_display_image = bgr8_to_jpeg(self.av_cap_image)

