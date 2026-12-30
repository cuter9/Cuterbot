#!/bin/bash

# shellcheck disable=SC2164
cd "$HOME"/Cuterbot/docker

source configure.sh

JUPYTER_WORKSPACE=${1:-$HOME}  # default to $HOME
JETBOT_CAMERA=${2:-zmq_camera}  # default to zmq_camera

# shellcheck disable=SC2188
> /var/log/cuterbot/display.log

if [ "$JETBOT_CAMERA" = "zmq_camera" ]; then
	./camera/enable.sh
fi

./display/enable.sh $JETBOT_CAMERA
./jupyter/enable.sh $JUPYTER_WORKSPACE $JETBOT_CAMERA

cd "$HOME"