import subprocess
import threading
import time

import numpy as np
import pandas as pd
import pkg_resources
import platform
import os

from traitlets import HasTraits, Dict, Unicode, List, Float, default, observe


def notebooks_dir():
    return pkg_resources.resource_filename('jetbot', 'notebooks')


def platform_notebooks_dir():
    if 'aarch64' in platform.machine():
        return os.path.join(notebooks_dir(), 'robot')
    else:
        return os.path.join(notebooks_dir(), 'host')
    

def platform_model_str():
    with open('/proc/device-tree/model', 'r') as f:
        return str(f.read()[:-1])


def platform_is_nano():
    return 'jetson-nano' in platform_model_str()


def get_ip_address(interface):
    state = get_network_interface_state(interface)
    if state == 'down' or state is None:
        return None

    cmd = "ifconfig %s | grep -Eo 'inet (addr:)?([0-9]*\.){3}[0-9]*' | grep -Eo '([0-9]*\.){3}[0-9]*' | grep -v '127.0.0.1'" % interface
    return subprocess.check_output(cmd, shell=True).decode('ascii')[:-1]


def get_network_interface_state(interface):
    if not os.path.exists('/sys/class/net/%s/operstate' % interface):
        #print("%s file does NOT exist" % interface)
        return None

    try:
        status = subprocess.check_output('cat /sys/class/net/%s/operstate' % interface, shell=True).decode('ascii')[:-1]
    except Exception as err:
        print("Exception: {0}".format(err))
        return None
    else:
        return status

    # Power Status
    # ref. https://docs.nvidia.com/jetson/archives/l4t-archived/l4t-3276/index.html#page/Tegra%20Linux%20Driver%20Package%20Development%20Guide/power_management_nano.html#wwpID0E0BF0HA
    # to list and check all the states provided by ina3221x in jetson nano
    # sudo ls /sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0/
def get_power_states():
    pwr_states_path='/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0/'
    if not os.path.exists(pwr_states_path):
        print(f"{pwr_states_path} path of power states does NOT exist" )
        return None
    try:
        cmd = f"cat {pwr_states_path}/in_current0_input"
        in_curr = float(subprocess.check_output(cmd, shell=True)) / 1000

        cmd = f"cat {pwr_states_path}/in_voltage0_input"
        in_volt = float(subprocess.check_output(cmd, shell=True)) / 1000

        cmd = f"cat {pwr_states_path}/in_power0_input"
        in_pwr = float(subprocess.check_output(cmd, shell=True)) / 1000

    except Exception as err:
        print("Exception: {0}".format(err))
        return None
    else:
        return in_curr, in_volt, in_pwr

COLS = ["time", "current", "voltage", "power"]
class PowerRecord(HasTraits):
    power_in = List(trait=Float(), default_value=[]).tag(config=True)
    power_consumption = Dict(
        key_trait=Unicode(), value_trait=Dict(
            key_trait=Unicode(),
            value_trait=List(Float()),
        ),).tag(config=True)

    @default("power_consumption")
    def _default_power_consumption(self):
        # Runs fresh for every new PowerMonitor() instance
        return {
            "System": {"time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
            "CPU": {"time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
            "GPU": {"time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_in = pd.DataFrame(columns=COLS).astype(float)
        self.cpu = pd.DataFrame(columns=COLS).astype(float)
        self.gpu = pd.DataFrame(columns=COLS).astype(float)
        self._running = False
        self._thread = None
        self.avg_power = None
        self.max_power = None
        self.max_current = None
        self.min_volt = None

    def __del__(self):
        self.stop()

    def _run(self):
        while self._running:
            self.power_in = list(get_power_states())
            # print(self.power_in)
            time.sleep(0.1)
            # self.power_in.insert(0, time.time())
            # self.system_in.loc[len(self.system_in)] = pwr_in

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run)
        self._thread.start()
        print("Subscription thread for power record is started ")

    @observe("power_in")
    def update_power_db(self, change):
        _power_in = change['new']
        _power_in.insert(0, time.time())
        self.system_in.loc[len(self.system_in)] = _power_in
        # print(self.system_in)

    @staticmethod
    def clear_record(self):
        self.system_in = pd.DataFrame(columns=COLS).astype(float)

    def stop(self):
        if not self._running:
            return
        self._running = False
        self._thread.join()
        # self.clear_record(self)
        print("Subscription thread for power record is stopped")

    def power_stats(self):
        # Calculate quick stats
        self.power_consumption["System"]["time"].append(time.time())
        self.power_consumption["System"]["avg_power"].append(float(self.system_in["power"].mean())) # convert np.float64 type data to float for list
        self.power_consumption["System"]["max_power"].append(float(self.system_in["power"].max()))
        self.power_consumption["System"]["max_current"].append(float(self.system_in["current"].max()))
        self.power_consumption["System"]["min_voltage"].append(float(self.system_in["voltage"].min()))
