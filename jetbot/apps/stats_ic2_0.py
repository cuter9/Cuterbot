# Copyright (c) 2017 Adafruit Industries
# Author: Tony DiCola & James DeVito
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
import time

# For Jetson Hardware
from jetbot.utils.utils import get_ip_address, get_power_states

#
# use ian3221 power monitor i2c device to get the jetson nano power status, the modules are ian3221.py and ian3221_jetbot.py in /jetbot/apps, 
# to list and check all the states provided by ina3221x in jetson nano
# sudo ls /sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0/

import subprocess

# For scanning I2C bus and SparkFun Hardware
import qwiic
import smbus

# For Adafruit Hardware
import Adafruit_SSD1306
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from jetbot.utils.utils import PowerStatsManager

# Scan for devices on I2C bus
# addresses = qwiic.scan()

# Initialize Bus 0 driver once and reuse it
# i2c_bus0 = qwiic_i2c.getI2CDriver(iBus=0)
# i2c_bus0 = qwiic_i2c.LinuxI2C(iBus=0)
# addresses = i2c_bus0.scan()
# print(f"i2c bus: {i2c_bus0}; addresses: {addresses}")


# Scan for devices on I2C bus 0
bus = smbus.SMBus(0)
addresses = []
for addr in range(0x03, 0x78):
    try:
        bus.read_byte(addr)
        addresses.append(addr)
    except OSError:
        pass
# print(f"smbus: {bus}; addresses_smbus: {addresses}")
bus.close()

power_in = list(get_power_states())
def get_power_in(change):
    global power_in
    power_in = change["new"]

# power states operation
pwr_record = PowerStatsManager()
pwr_record.observe(get_power_in,"power_in")
pwr_record.start()


# pwr_record.power_stats()
# pwr_record.power_consumption["System"]["avg_power"].append(pwr_record.avg_power) # convert np.float64 type data to float for list
# pwr_record.power_consumption["System"]["max_power"].append(pwr_record.max_power)

"""
Since 61 (0x3d) is also in [3, 4, ..., 119], 
make sure your script doesn't accidentally try to initialize disp2 (QwiicMicroOled) at address 61 after disp1 (60). 
You can replace that loop with a clean i2cdetect parse so addresses only contains the real devices ([60, 65, 96, 112]):
"""
"""
# Cleanly scan Bus 0 using i2cdetect -y -r 0
out = subprocess.check_output(['i2cdetect', '-y', '-r', '0']).decode()
addresses = []
for line in out.splitlines()[1:]:
    for token in line.split()[1:]:
        if token != '--':
            addresses.append(int(token, 16))
"""


# Initialize Display-----------------------------------------------------------
# Try to connect to the OLED display module via I2C.

# 128x32 display (default)---------------------------------------------
if 60 in addresses:
    print('address 60 SSD1306_128_32 is detected')
    disp1 = Adafruit_SSD1306.SSD1306_128_32(rst=None, i2c_bus=0, gpio=1)  # setting gpio to 1 is hack to avoid platform detection

    try:
        # Initialize Display
        disp1.begin()

        # Clear display.
        disp1.clear()
        disp1.display()

        # Create blank image for drawing.
        # Make sure to create image with mode '1' for 1-bit color.
        width = disp1.width
        height = disp1.height
        image = Image.new('1', (width, height))

        # Get drawing object to draw on image.
        draw = ImageDraw.Draw(image)

        # Draw a black filled box to clear the image.
        draw.rectangle((0, 0, width, height), outline=0, fill=0)

        # Draw some shapes.
        # First define some constants to allow easy resizing of shapes.
        padding = -2
        top = padding
        bottom = height - padding
        # Move left to right keeping track of the current x position for drawing shapes.
        x = 0

        # Load default font.
        # font = ImageFont.load_default()
        font = ImageFont.truetype("DejaVuSansMono.ttf", 9)

        # Draw a black filled box to clear the image.
        draw.rectangle((0, 0, width, height), outline=0, fill=0)
    except OSError as err:
        print("OS error: {0}".format(err))
        time.sleep(5)
# 48 x 64 display------------------------------------------------------
elif 61 in addresses:
    print('address 61 QwiicMicroOled is detected')
    disp2 = qwiic.QwiicMicroOled()
    # disp2 = qwiic.QwiicMicroOled(i2c_driver=i2c_bus0)
    try:
        # Initialize Display
        disp2.begin()

        # Display Flame (set to buffer in begin function)
        disp2.display()
        time.sleep(5)  # Pause 5 sec

        # Clear Display
        disp2.clear(disp2.PAGE)
        disp2.clear(disp2.ALL)

        # Set Font
        disp2.set_font_type(0)
        # Could replace line spacing with disp2.getFontHeight, but doesn't scale properly

        # Screen Width
        import qwiic_micro_oled

        LCDWIDTH = qwiic_micro_oled._LCDWIDTH
    except OSError as err:
        print("OS error: {0}".format(err))
        time.sleep(5)
print("no device is detected ")

while True:
    # Check Eth0, Wlan0, and Wlan1 Connections---------------------------------
    a = 0  # Indexing of Connections

    # Checks for Ethernet Connection
    try:
        eth = get_ip_address('eth0')
        if eth is not None:
            a = a + 1
    except Exception as e:
        print(e)

    # Checks for WiFi Connection on wlan0
    try:
        wlan0 = get_ip_address('wlan0')
        if wlan0 is not None:
            a = a + 2
    except Exception as e:
        print(e)

    # Checks for WiFi Connection on wlan1
    try:
        wlan1 = get_ip_address('wlan1')
        if wlan1 is not None:
            a = a + 4
    except Exception as e:
        print(e)

    # Check Resource Usage-----------------------------------------------------
    # Shell scripts for system monitoring from here : https://unix.stackexchange.com/questions/119126/command-to-display-memory-usage-disk-$

    # CPU Load
    cmd = "top -bn1 | grep load | awk '{printf \"%.1f%%\", $(NF-2)}'"
    CPU = subprocess.check_output(cmd, shell=True)

    # Memory Use
    cmd = "free -m | awk 'NR==2{printf \"%.1f%%\", $3*100/$2}'"
    Mem_percent = subprocess.check_output(cmd, shell=True)
    cmd = "free -m | awk 'NR==2{printf \"%.2f/%.1f\", $3/1024,$2/1024}'"
    MemUsage = subprocess.check_output(cmd, shell=True)

    # Disk Storage
    cmd = "df -h | awk '$NF==\"/\"{printf \"%s\", $5}'"
    Disk_percent = subprocess.check_output(cmd, shell=True)
    cmd = "df -h | awk '$NF==\"/\"{printf \"%d/%d\", $3,$2}'"
    DiskUsage = subprocess.check_output(cmd, shell=True)

    # Power Status
    # IN_CURR, IN_VOLT, IN_PWR = get_power_states()
    # IN_CURR  = pwr_record.system_in.loc[-1]["current"]
    # IN_VOLT = pwr_record.system_in.loc[-1]["voltage"]
    #　IN_PWR = pwr_record.system_in.loc[-1]["power"]
    IN_CURR  = power_in[1]
    IN_VOLT = power_in[2]
    IN_PWR = power_in[3]

    try:
        # 128x32 display (default)-------------------------------------------------
        if 60 in addresses:
            # IP address
            if a == 1:
                draw.text((x, top), "eth0: " + str(eth), font=font, fill=255)
                draw.text((x, top + 8), "Vin: %.2fV" % IN_VOLT + " Pin:%.2fW" % IN_PWR, font=font, fill=255)
            elif a == 2:
                draw.text((x, top), "Vin: %.2fV" % IN_VOLT + " Pin: %.2fW" % IN_PWR, font=font, fill=255)
                draw.text((x, top + 8), "wlan0: " + str(wlan0), font=font, fill=255)
            elif a == 3:
                draw.text((x, top), "eth0: " + str(eth), font=font, fill=255)
                draw.text((x, top + 8), "wlan0: " + str(wlan0), font=font, fill=255)
            elif a == 4:
                draw.text((x, top), "Vin: %.2fV" % IN_VOLT + " Pin: %.2fW" % IN_PWR, font=font, fill=255)
                draw.text((x, top + 8), "wlan1: " + str(wlan1), font=font, fill=255)
            elif a == 5:
                draw.text((x, top), "eth0: " + str(eth), font=font, fill=255)
                draw.text((x, top + 8), "wlan1: " + str(wlan1), font=font, fill=255)
            else:
                draw.text((x, top), "No Connection!", font=font, fill=255)

            # Resource Usage
            draw.text((x, top + 16), "Mem: " + str(MemUsage.decode('utf-8')) + "GB", font=font, fill=255)
            draw.text((x, top + 25), "Disk: " + str(DiskUsage.decode('utf-8')) + "GB", font=font, fill=255)

            # Display image.
            disp1.image(image)
            disp1.display()
            time.sleep(2)

            # Draw a black filled box to clear the image.
            draw.rectangle((0, 0, width, height), outline=0, fill=0)
        #			time.sleep(5) # Pause 5 sec

        # 48 x 64 display----------------------------------------------------------
        elif 61 in addresses:
            # Text Spacing (places text on right edge of display)----------------------
            b = 0
            c = 0

            if eth != None:
                #Check String Length
                if len(eth) > 10:
                    # Find '.' to loop numerals
                    while b != -1:
                        x1 = LCDWIDTH - disp2._font.width * (len(eth) - b)
                        i = b + 1
                        b = eth.find('.', i)

            if wlan0 != None:
                #Check String Length
                if len(wlan0) > 10:
                    # Find '.' to loop numerals
                    while c != -1:
                        x2 = LCDWIDTH - disp2._font.width * (len(wlan0) - c)
                        j = c + 1
                        c = wlan0.find('.', j)

            if wlan1 != None:
                #Check String Length
                if len(wlan1) > 10:
                    # Find '.' to loop numerals
                    while c != -1:
                        x2 = LCDWIDTH - disp2._font.width * (len(wlan1) - c)
                        j = c + 1
                        c = wlan1.find('.', j)

            x3 = LCDWIDTH - (disp2._font.width + 1) * (len(str(CPU.decode('utf-8'))))
            x4 = LCDWIDTH - (disp2._font.width + 1) * (len(str(Mem_percent.decode('utf-8'))))
            x5 = LCDWIDTH - (disp2._font.width + 1) * (len(str(Disk_percent.decode('utf-8'))))
            x6 = LCDWIDTH - (disp2._font.width + 1) * (len(str(MemUsage.decode('utf-8')) + "GB"))
            x7 = LCDWIDTH - (disp2._font.width + 1) * (len(str(DiskUsage.decode('utf-8')) + "GB"))

            # Displays IP Address (if available)---------------------------------------

            # Clear Display
            disp2.clear(disp2.PAGE)
            disp2.clear(disp2.ALL)

            #Set Cursor at Origin
            disp2.set_cursor(0, 0)

            # Prints IP Address on OLED Display
            if a == 1:
                disp2.print("eth0:")
                disp2.set_cursor(0, 8)
                if b != 0:
                    disp2.print(str(eth[0:i]))
                    disp2.set_cursor(x1, 16)
                    disp2.print(str(eth[i::]))
                else:
                    disp2.print(str(eth))

            elif a == 2:
                disp2.print("wlan0: ")
                disp2.set_cursor(0, 8)
                if c != 0:
                    disp2.print(str(wlan0[0:j]))
                    disp2.set_cursor(x2, 16)
                    disp2.print(str(wlan0[j::]))
                else:
                    disp2.print(str(wlan0))

            elif a == 3:
                disp2.print("eth0:")
                disp2.set_cursor(0, 8)
                if b != 0:
                    disp2.print(str(eth[0:i]))
                    disp2.set_cursor(x1, 16)
                    disp2.print(str(eth[i::]))
                else:
                    disp2.print(str(eth))

                disp2.set_cursor(0, 24)
                disp2.print("wlan0: ")
                disp2.set_cursor(0, 32)
                if c != 0:
                    disp2.print(str(wlan0[0:j]))
                    disp2.set_cursor(x2, 40)
                    disp2.print(str(wlan0[j::]))
                else:
                    disp2.print(str(wlan0))

            elif a == 4:
                disp2.print("wlan1: ")
                disp2.set_cursor(0, 8)
                if c != 0:
                    disp2.print(str(wlan1[0:j]))
                    disp2.set_cursor(x2, 16)
                    disp2.print(str(wlan1[j::]))
                else:
                    disp2.print(str(wlan1))

            elif a == 5:
                disp2.print("eth0:")
                disp2.set_cursor(0, 8)
                if b != 0:
                    disp2.print(str(eth[0:i]))
                    disp2.set_cursor(x1, 16)
                    disp2.print(str(eth[i::]))
                else:
                    disp2.print(str(eth))

                disp2.set_cursor(0, 24)
                disp2.print("wlan1: ")
                disp2.set_cursor(0, 32)
                if c != 0:
                    disp2.print(str(wlan1[0:j]))
                    disp2.set_cursor(x2, 40)
                    disp2.print(str(wlan1[j::]))
                else:
                    disp2.print(str(wlan1))

            else:
                disp2.print("No Connection!")

            disp2.display()
            time.sleep(10)  # Pause 10 sec

            # Displays Resource Usage-------------------------------------------
            # ------------------------------------------------------------------

            # Percentage--------------------------------------------------------
            # Clear Display
            disp2.clear(disp2.PAGE)
            disp2.clear(disp2.ALL)

            #Set Cursor at Origin
            disp2.set_cursor(0, 0)

            # Prints Percentage Use on OLED Display
            disp2.set_cursor(0, 0)  # Set Cursor at Origin
            disp2.print("CPU:")
            disp2.set_cursor(0, 10)
            disp2.print("Mem:")
            disp2.set_cursor(0, 20)
            disp2.print("Disk:")

            disp2.set_cursor(x3, 0)
            disp2.print(str(CPU.decode('utf-8')))
            disp2.set_cursor(x4, 10)
            disp2.print(str(Mem_percent.decode('utf-8')))
            disp2.set_cursor(x5, 20)
            disp2.print(str(Disk_percent.decode('utf-8')))

            disp2.display()
            time.sleep(7.5)  # Pause 7.5 sec

            # Size--------------------------------------------------------------
            # Clear Display
            disp2.clear(disp2.PAGE)
            disp2.clear(disp2.ALL)

            #Set Cursor at Origin
            disp2.set_cursor(0, 0)

            # Prints Capacity Use on OLED Display
            disp2.set_cursor(0, 0)  # Set Cursor at Origin
            disp2.print("Mem:")
            disp2.set_cursor(x6, 10)
            disp2.print(str(MemUsage.decode('utf-8')) + "GB")
            disp2.set_cursor(0, 20)
            disp2.print("Disk:")
            disp2.set_cursor(x7, 30)
            disp2.print(str(DiskUsage.decode('utf-8')) + "GB")

            disp2.display()
            time.sleep(7.5)  # Pause 7.5 sec
        else:
            break


    except OSError as err:
        print("OS error: {0}".format(err))
        time.sleep(5)
        break

    except:
        break
