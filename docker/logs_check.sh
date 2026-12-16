#!/bin/bash

echo -e "\n\e[48;5;172m Checking jetbot_jupyter docker ! \e[0m"
docker logs jetbot_jupyter

echo -e "\n\e[48;5;172m Checking jetbot_display docker ! \e[0m"
docker logs jetbot_display

echo -e "\n\e[48;5;172m Checking jetbot_camera docker ! \e[0m"
docker logs jetbot_camera