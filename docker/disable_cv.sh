#!/bin/bash

# shellcheck disable=SC2164
cd "$HOME"/Cuterbot/docker
source configure.sh

JETBOT_CAMERA=${1:-opencv_gst_camera}  # default to opencv

if [ "$JETBOT_CAMERA" = "zmq_camera" ]; then
  docker stop jetbot_camera
  docker rm jetbot_camera
fi

docker stop jetbot_jupyter
docker rm jetbot_jupyter

docker stop jetbot_display
docker rm jetbot_display
