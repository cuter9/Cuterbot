# ARG BASE_IMAGE=jetbot-base:jp44
ARG BASE_IMAGE=${BASE_IMAGE}
FROM ${BASE_IMAGE}
# ENV POWER_STATES_DIR=/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0
CMD python3 -m jetbot.apps.stats
