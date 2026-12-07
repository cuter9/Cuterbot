sudo docker run -it -d \
    --restart always \
    --runtime nvidia \
    --network host \
    --privileged \
    --name=jetbot_display \
    --env DISPLAY="$DISPLAY" \
    -v /sys/bus/i2c/drivers:/sys/bus/i2c/drivers \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME"/.Xauthority:/root/.Xauthority \
    "$JETBOT_DOCKER_REMOTE"/jetbot:display-"$JETBOT_VERSION"-"$L4T_VERSION"

    # -v /run/jtop.sock:/run/jtop.sock \
    # --env POWER_STATES_DIR="/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0" \
sudo systemctl restart jtop.service