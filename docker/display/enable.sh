JETBOT_CAMERA=${1:-opencv_gst_camera}

sudo docker run -it -d \
    --restart always \
    --runtime nvidia \
    --network host \
    --privileged \
    --name=jetbot_display \
    --env JETBOT_DEFAULT_CAMERA="$JETBOT_CAMERA" \
    --env DISPLAY="$DISPLAY" \
    --device /dev/video* \
	  --volume /tmp/argus_socket:/tmp/argus_socket \
    -v /sys/bus/i2c/drivers:/sys/bus/i2c/drivers \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME"/.Xauthority:/root/.Xauthority \
    "$JETBOT_DOCKER_REMOTE"/jetbot:display-"$JETBOT_VERSION"-"$L4T_VERSION"

sudo systemctl restart jtop.service