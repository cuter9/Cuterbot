import numpy as np
import matplotlib

# matplotlib.use("TkAgg")
# matplotlib.use("Qt5Agg")
# import matplotlib.pyplot as plt

import sys
# For PyQt5, replace the PyQt6 import above with:
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

font = {'fontweight': 'normal', 'fontsize': 12}
font_title = {'fontweight': 'medium', 'fontsize': 18}

class MplCanvas(FigureCanvas):
    """A custom QWidget that holds a Matplotlib Figure."""

    def __init__(self, parent=None, width=36, height=9, dpi=100, subplot=None):
        # Create a Figure object directly (avoid using pyplot's global state)
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        if subplot is None:
            self.axes = self.fig.subplots(1, 1)
        else:
            self.axes = self.fig.subplots(1, subplot)
        super().__init__(self.fig)


class PlotPerf(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Performance Plot")

        width = 25
        height = 9
        dpi = 100
        # 1. Instantiate the Matplotlib canvas widget
        self.canvas = MplCanvas(self, width=width, height=height, dpi=dpi)

        self.setCentralWidget(self.canvas)

        # 3. Arrange widgets in a layout
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # %height of font_size in canvas  = font_size/height * dpi
        ratio_font = 0.02    # percent
        self.font_size = int(height * ratio_font * 72)
        # self.font_size = font_size


    def plot_exec_time(self, execution_time, model_name, model_str):
        # os.environ['DISPLAY'] = ':10.0'
        # self.canvas.axes[0].cla()
        ax = self.canvas.axes[0]
        ax.cla()
        try:
            execute_time = np.array(execution_time)
            mean_execute_time = np.mean(execute_time)
            max_execute_time = np.amax(execute_time)
            min_execute_time = np.amin(execute_time)

        except ValueError as err:
            print(f"The execution time of {model_name} is invalid or empty, and will not continue to plot. \n"
                  f"    error: {err}")

        else:
        # fps = np.array(fps)
            mean_fps = 1 / mean_execute_time
            max_fps = 1 / min_execute_time
            min_fps = 1 / max_execute_time

            print(
                "The execution time statistics of %s  ----- \n     Mean execution time of : %.4f sec.\n     Max execution time : %.4f sec.\n     Min execution time of : %.4f sec. " \
                % (model_name, float(mean_execute_time), float(max_execute_time), float(min_execute_time)))

            nbin = 150
            sbin = (max_execute_time * 1.2 - min_execute_time * 0.8) / nbin
            ax.hist(execute_time, bins=(np.arange(min_execute_time * 0.8, max_execute_time * 1.2, sbin)).tolist())
            # ax.hist(execute_time, bins=(0.003 * np.array(list(range(151)))).tolist())
            ax.set_xlabel('processing time, sec.', fontsize=self.font_size)
            ax.set_ylabel('No. of processes', fontsize=self.font_size)
            ax.set_title('Histogram of processing time of  ' + model_name + "\n" + model_str,
                         fontsize=self.font_size, fontweight='normal')
            props = dict(boxstyle='round', facecolor='wheat')
            text_str = " mean execution time : %.4f sec. (%.1f FPS)\n max execution time : %.4f sec. (%.1f FPS)\n min execution time : %.4f sec. (%.1f FPS)" \
                       % (float(mean_execute_time), float(mean_fps), float(max_execute_time), float(min_fps),
                          float(min_execute_time), float(max_fps))
            ax.text(0.55, 0.85, text_str, transform=ax.transAxes, fontsize=max(8, self.font_size - 2),
                    verticalalignment='top', bbox=props)


            self.canvas.draw()
            self.canvas.flush_events()

