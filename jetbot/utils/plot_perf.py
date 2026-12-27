import numpy as np
import matplotlib

# matplotlib.use("TkAgg")
# matplotlib.use("Qt5Agg")
# import matplotlib.pyplot as plt

import sys
# import numpy as np
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QWidget,
    QPushButton,
)

# For PyQt5, replace the PyQt6 import above with:
# from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


font = {'fontweight': 'normal', 'fontsize': 12}
font_title = {'fontweight': 'medium', 'fontsize': 18}

class MplCanvas(FigureCanvas):
    """A custom QWidget that holds a Matplotlib Figure."""

    def __init__(self, parent=None, width=5, height=4, dpi=100, subplot=None):
        # Create a Figure object directly (avoid using pyplot's global state)
        if subplot is None:
            subplot = [111]
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        # fig_2, axh = plt.subplots(1, 2, figsize=(14, 6))
        self.axes = []
        for sp in subplot:
            self.axes.append(self.fig.add_subplot(sp))
        super().__init__(self.fig)


class PlotPerf(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Performance Plot")

        # 1. Instantiate the Matplotlib canvas widget
        self.canvas = MplCanvas(self, width=16, height=9, dpi=100, subplot=[111])
        self.setCentralWidget(self.canvas)

        # 2. Add a button to trigger plot updates
        # self.update_btn = QPushButton("Update Plot Data")
        # self.update_btn.clicked.connect(self.update_plot)

        # 3. Arrange widgets in a layout
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        # layout.addWidget(self.update_btn)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # Initial plot
        # self.x = np.linspace(0, 10, 100)
        # self.phase = 0
        # self.update_plot()

    def update_plot(self, x, y):
        """Clears the axes, plots new data, and refreshes the canvas."""
        # self.phase += 0.5
        # y = np.sin(self.x + self.phase)

        # Clear previous frame
        self.canvas.axes.cla()

        # Plot new data
        # self.canvas.axes.plot(self.x, y, color="tab:blue", linewidth=2)
        # self.canvas.axes.set_title(f"Sine Wave (Phase: {self.phase:.1f})")
        # self.canvas.axes.set_ylim(-1.2, 1.2)
        self.canvas.axes.grid(True)

        # Redraw the widget
        self.canvas.draw()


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

            # plt.close('all')
            # fig, ax = plt.subplots(figsize=(12, 6))

            nbin = 150
            sbin = (max_execute_time * 1.2 - min_execute_time * 0.8) / nbin
            ax.hist(execute_time, bins=(np.arange(min_execute_time * 0.8, max_execute_time * 1.2, sbin)).tolist())
            # ax.hist(execute_time, bins=(0.003 * np.array(list(range(151)))).tolist())
            ax.set_xlabel('processing time, sec.', fontdict=font)
            ax.set_ylabel('No. of processes', fontdict=font)
            ax.set_title('Histogram of processing time of  ' + model_name + "\n" + model_str, fontdict=font_title)
            props = dict(boxstyle='round', facecolor='wheat')
            text_str = " mean execution time : %.4f sec. (%.1f FPS)\n max execution time : %.4f sec. (%.1f FPS)\n min execution time : %.4f sec. (%.1f FPS)" \
                       % (float(mean_execute_time), float(mean_fps), float(max_execute_time), float(min_fps),
                          float(min_execute_time), float(max_fps))
            ax.text(0.55, 0.85, text_str, transform=ax.transAxes, fontsize=12, verticalalignment='top', bbox=props)


            self.canvas.draw()
            # fig.canvas.draw()
            # fig.canvas.flush_events()
            # plt.show()
