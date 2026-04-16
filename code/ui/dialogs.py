#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
对话框模块 - 包含点云处理相关的参数设置对话框
"""

import numpy as np
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
                            QDialogButtonBox, QDoubleSpinBox, QSpinBox, 
                            QLabel, QGroupBox, QPushButton)

class NoiseRemovalDialog(QDialog):
    """去噪参数设置对话框"""
    
    def __init__(self, parent=None):
        super(NoiseRemovalDialog, self).__init__(parent)
        self.setWindowTitle("去噪参数设置")
        self.resize(300, 150)
        
        layout = QVBoxLayout(self)
        
        # 参数设置组
        form_layout = QFormLayout()
        
        # 邻居数量设置
        self.nb_neighbors_spin = QSpinBox()
        self.nb_neighbors_spin.setRange(1, 100)
        self.nb_neighbors_spin.setValue(20)
        self.nb_neighbors_spin.setToolTip("用于计算平均距离的邻居数量")
        form_layout.addRow("邻居数量:", self.nb_neighbors_spin)
        
        # 标准差比率设置
        self.std_ratio_spin = QDoubleSpinBox()
        self.std_ratio_spin.setRange(0.1, 10.0)
        self.std_ratio_spin.setValue(2.0)
        self.std_ratio_spin.setSingleStep(0.1)
        self.std_ratio_spin.setToolTip("标准差乘数，用于判断点是否为异常值")
        form_layout.addRow("标准差比率:", self.std_ratio_spin)
        
        layout.addLayout(form_layout)
        
        # 按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
    
    def get_parameters(self):
        """获取设置的参数"""
        return {
            'nb_neighbors': self.nb_neighbors_spin.value(),
            'std_ratio': self.std_ratio_spin.value()
        }

class ROIExtractDialog(QDialog):
    """ROI区域提取对话框 - 通过输入XYZ范围提取感兴趣区域的点云"""
    
    def __init__(self, parent=None, point_cloud=None):
        super(ROIExtractDialog, self).__init__(parent)
        self.setWindowTitle("ROI区域提取")
        self.resize(450, 350)
        self.point_cloud = point_cloud
        
        layout = QVBoxLayout(self)
        
        # 如果有点云，显示当前范围信息
        if self.point_cloud is not None:
            points = np.asarray(self.point_cloud.points)
            info_group = QGroupBox('当前点云范围')
            info_layout = QFormLayout(info_group)
            
            x_min, y_min, z_min = np.min(points, axis=0)
            x_max, y_max, z_max = np.max(points, axis=0)
            
            info_layout.addRow("X范围:", QLabel(f"{x_min:.3f} ~ {x_max:.3f}"))
            info_layout.addRow("Y范围:", QLabel(f"{y_min:.3f} ~ {y_max:.3f}"))
            info_layout.addRow("Z范围:", QLabel(f"{z_min:.3f} ~ {z_max:.3f}"))
            info_layout.addRow("点数:", QLabel(f"{len(points)}"))
            
            layout.addWidget(info_group)
        
        # ROI范围设置组
        roi_group = QGroupBox('ROI范围设置')
        roi_layout = QFormLayout(roi_group)
        
        # X范围
        x_layout = QHBoxLayout()
        self.x_min_spin = QDoubleSpinBox()
        self.x_min_spin.setRange(-100000.0, 100000.0)
        self.x_min_spin.setDecimals(3)
        self.x_min_spin.setSingleStep(0.1)
        x_layout.addWidget(self.x_min_spin)
        x_layout.addWidget(QLabel("~"))
        self.x_max_spin = QDoubleSpinBox()
        self.x_max_spin.setRange(-100000.0, 100000.0)
        self.x_max_spin.setDecimals(3)
        self.x_max_spin.setSingleStep(0.1)
        x_layout.addWidget(self.x_max_spin)
        roi_layout.addRow("X范围:", x_layout)
        
        # Y范围
        y_layout = QHBoxLayout()
        self.y_min_spin = QDoubleSpinBox()
        self.y_min_spin.setRange(-100000.0, 100000.0)
        self.y_min_spin.setDecimals(3)
        self.y_min_spin.setSingleStep(0.1)
        y_layout.addWidget(self.y_min_spin)
        y_layout.addWidget(QLabel("~"))
        self.y_max_spin = QDoubleSpinBox()
        self.y_max_spin.setRange(-100000.0, 100000.0)
        self.y_max_spin.setDecimals(3)
        self.y_max_spin.setSingleStep(0.1)
        y_layout.addWidget(self.y_max_spin)
        roi_layout.addRow("Y范围:", y_layout)
        
        # Z范围
        z_layout = QHBoxLayout()
        self.z_min_spin = QDoubleSpinBox()
        self.z_min_spin.setRange(-100000.0, 100000.0)
        self.z_min_spin.setDecimals(3)
        self.z_min_spin.setSingleStep(0.1)
        z_layout.addWidget(self.z_min_spin)
        z_layout.addWidget(QLabel("~"))
        self.z_max_spin = QDoubleSpinBox()
        self.z_max_spin.setRange(-100000.0, 100000.0)
        self.z_max_spin.setDecimals(3)
        self.z_max_spin.setSingleStep(0.1)
        z_layout.addWidget(self.z_max_spin)
        roi_layout.addRow("Z范围:", z_layout)
        
        layout.addWidget(roi_group)
        
        # 如果提供了点云，使用点云范围初始化
        if self.point_cloud is not None:
            self._init_from_point_cloud()
        
        # 快捷按钮
        button_layout = QHBoxLayout()
        reset_btn = QPushButton("重置为原始范围")
        reset_btn.clicked.connect(self._init_from_point_cloud)
        button_layout.addWidget(reset_btn)
        layout.addLayout(button_layout)
        
        # 确定取消按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
    
    def _init_from_point_cloud(self):
        """从点云初始化范围值"""
        if self.point_cloud is None:
            return
        
        points = np.asarray(self.point_cloud.points)
        x_min, y_min, z_min = np.min(points, axis=0)
        x_max, y_max, z_max = np.max(points, axis=0)
        
        self.x_min_spin.setValue(x_min)
        self.x_max_spin.setValue(x_max)
        self.y_min_spin.setValue(y_min)
        self.y_max_spin.setValue(y_max)
        self.z_min_spin.setValue(z_min)
        self.z_max_spin.setValue(z_max)
    
    def get_parameters(self):
        """获取设置的ROI参数"""
        return {
            'x_min': self.x_min_spin.value(),
            'x_max': self.x_max_spin.value(),
            'y_min': self.y_min_spin.value(),
            'y_max': self.y_max_spin.value(),
            'z_min': self.z_min_spin.value(),
            'z_max': self.z_max_spin.value()
        }