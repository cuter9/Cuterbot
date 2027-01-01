JETBOT_CAMERA=${1:-opencv_gst_camera}

# app_shared_sockets --> /var/lib/docker/volumes/app_shared_sockets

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
    -v /sys/bus/i2c/drivers:/sys/bus/i2c/drivers \
    -v app_shared_sockets:/sockets \
    -v /var/log/cuterbot:/var/log/cuterbot \
    --env APP_HOST=unix:///sockets/app.sock \
    "$JETBOT_DOCKER_REMOTE"/jetbot:display-"$JETBOT_VERSION"-"$L4T_VERSION"

sudo systemctl restart jtop.service