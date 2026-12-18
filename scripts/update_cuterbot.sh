#!/bin/bash

# shellcheck disable=SC2164
cd /home/cuterbot/Cuterbot

# sudo git pull origin v2.30
# sudo git reset --hard origin/v2.30
sudo git fetch origin v2.30.1
sudo git reset --hard origin/v2.30.1

# shellcheck disable=SC1065
sleep 5
# shellcheck disable=SC1072
sudo chmod +x "/home/cuterbot/Cuterbot/scripts/update_cuterbot.sh"
sleep 5
# shellcheck disable=SC2046
sudo chown $(whoami) "/home/cuterbot/Cuterbot/scripts/fix_files.sh"
sudo chmod +x  "$HOME"/Cuterbot/scripts/fix_files.sh
# shellcheck disable=SC1001
sudo "/home/cuterbot/Cuterbot/scripts/fix_files.sh"
# shellcheck disable=SC2164
cd "$HOME"

