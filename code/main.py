#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
主程序入口 - 基于PyQt5和OpenGL的点云可视化工具
"""

import sys
import os
import logging
import warnings
import ctypes

# 抑制所有警告
warnings.filterwarnings("ignore")
# 设置环境变量抑制libpng相关警告
os.environ['VTK_SILENCE_WARNING'] = '1'

from PyQt5.QtWidgets import QApplication
from ui.main_window import CloudViewer

if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)
        window = CloudViewer()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        logging.error(f"启动时发生错误: {str(e)}")
        print(f"启动时发生错误: {str(e)}")