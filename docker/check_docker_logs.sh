#!/bin/bash

echo -e "\n\e[48;5;172m Checking jetbot_jupyter docker ! \e[0m"
docker logs jetbot_jupyter | tail -n 25

echo -e "\n\e[48;5;172m Checking jetbot_display docker ! \e[0m"
docker logs jetbot_display | tail -n 25

echo -e "\n\e[48;5;172m Checking jetbot_camera docker ! \e[0m"
docker logs jetbot_camera | tail -n 25