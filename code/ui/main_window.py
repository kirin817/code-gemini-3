#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
主窗口模块 - 包含程序的主界面和业务逻辑
"""

import os
import sys
import copy
import json
import numpy as np
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout,
                            QDockWidget, QTreeWidget, QTreeWidgetItem, QAction, 
                            QFileDialog, QLabel, QGroupBox, QFormLayout, QSlider, 
                            QMessageBox, QMenu, QDialog, QDoubleSpinBox, QPushButton, QTextEdit)
from PyQt5.QtCore import Qt, QProcess
import open3d as o3d
from PyQt5.QtWidgets import QApplication

from ui.vtk_widget import VTKWidget
from ui.dialogs import NoiseRemovalDialog, ROIExtractDialog
from core.point_cloud import PointCloudProcessor

class CloudViewer(QMainWindow):
    """主窗口类"""
    
    def __init__(self):
        super(CloudViewer, self).__init__()
        
        # 程序数据
        self.point_clouds = {}  
        self.point_picking_enabled = False
        self.point_markers = {}  
        
        # 雷达采集配置
        self.last_lidar_exe_path = ""  
        self.lidar_capture_process = None
        self.calibration_config = self._load_calibration_config()
        
        # 初始化UI
        self.init_ui()
        self.connect_vtk_events()
        self._is_processing_pick = False
    
    def connect_vtk_events(self):
        """连接VTK事件处理"""
        if hasattr(self, 'vtk_widget'):
            self.vtk_widget.point_picked.connect(self.on_point_picked)
    
    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle('点云处理软件')
        self.resize(1200, 800)
        
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        
        main_layout = QVBoxLayout(self.main_widget)
        
        self.vtk_widget = VTKWidget(self)
        main_layout.addWidget(self.vtk_widget)
        
        self.create_menu_bar()
        self.create_property_dock()
        self.create_right_dock()
        
        self.statusBar().showMessage('就绪')
        self.point_picking_enabled = False
        self.vtk_widget.point_picked.connect(self.on_point_picked)
    
    def on_point_picked(self, coordinates):
        """处理基础点选事件记录"""
        if self._is_processing_pick:  
            return
        try:
            self._is_processing_pick = True  
            self.log_to_console(f"选中点: X={coordinates[0]:.4f}, Y={coordinates[1]:.4f}, Z={coordinates[2]:.4f}")
        finally:
            self._is_processing_pick = False  
    
    def log_to_console(self, message):
        """将消息记录到控制台"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.console_text.append(f"[{timestamp}] {message}")
    
    def create_menu_bar(self):
        """创建菜单栏"""
        # 文件菜单
        file_menu = self.menuBar().addMenu('文件')
        
        open_action = QAction('打开点云文件(可多选)', self)
        open_action.triggered.connect(self.open_point_cloud)
        file_menu.addAction(open_action)
        
        save_action = QAction('保存点云文件', self)
        save_action.triggered.connect(self.save_point_cloud)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        # 雷达采集菜单
        lidar_capture_action = QAction('Livox雷达采集', self)
        lidar_capture_action.triggered.connect(self.start_lidar_capture)
        file_menu.addAction(lidar_capture_action)

        calibration_action = QAction('标定', self)
        calibration_action.triggered.connect(self.open_calibration_dialog)
        file_menu.addAction(calibration_action)

        compensated_visualize_action = QAction('可视化(坐标补偿)', self)
        compensated_visualize_action.triggered.connect(self.visualize_with_calibration)
        file_menu.addAction(compensated_visualize_action)
        
        # 操作菜单
        operation_menu = self.menuBar().addMenu('点云处理')
        
        extract_roi_action = QAction('提取ROI区域', self)
        extract_roi_action.triggered.connect(self.extract_roi_region)
        operation_menu.addAction(extract_roi_action)

        remove_noise_action = QAction('去除噪声点', self)
        remove_noise_action.triggered.connect(self.remove_noise)
        operation_menu.addAction(remove_noise_action)
        
    def create_property_dock(self):
        """创建点云属性面板"""
        property_dock = QDockWidget('文件树', self)
        property_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        property_widget = QWidget()
        property_layout = QVBoxLayout(property_widget)
        
        # 点云列表
        self.cloud_tree = QTreeWidget()
        self.cloud_tree.setHeaderLabels(['显示', '点云'])
        self.cloud_tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.cloud_tree.itemSelectionChanged.connect(self.on_cloud_selection_changed)
        self.cloud_tree.itemChanged.connect(self.on_cloud_visibility_changed) 
        self.cloud_tree.setContextMenuPolicy(Qt.CustomContextMenu) 
        self.cloud_tree.customContextMenuRequested.connect(self.show_cloud_context_menu)
        property_layout.addWidget(self.cloud_tree)
        
        selection_label = QLabel("提示: 按住Ctrl键可选择多个点云，勾选框控制显示/隐藏")
        selection_label.setWordWrap(True)
        property_layout.addWidget(selection_label)
        
        # 点云属性组
        property_group = QGroupBox('属性')
        property_form = QFormLayout(property_group)
        self.points_label = QLabel('0')
        property_form.addRow('点数:', self.points_label)
        self.dimensions_label = QLabel('0 x 0 x 0')
        property_form.addRow('尺寸:', self.dimensions_label)
        property_layout.addWidget(property_group)
        
        # 点显示设置组
        display_group = QGroupBox('显示设置')
        display_form = QFormLayout(display_group)
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 10)
        self.point_size_slider.setValue(5)
        self.point_size_slider.valueChanged.connect(self.change_point_size)
        display_form.addRow('点大小:', self.point_size_slider)
        property_layout.addWidget(display_group)
        
        property_dock.setWidget(property_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, property_dock)
    
    def create_right_dock(self):
        """创建右侧信息面板"""
        self.right_dock = QDockWidget("控制台", self)
        self.right_dock.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.RightDockWidgetArea)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        self.console_text = QTextEdit()
        self.console_text.setReadOnly(True)
        self.console_text.setStyleSheet("background-color: #1e1e1e; color: #ffffff; font-family: Consolas, monospace;")
        right_layout.addWidget(self.console_text)
        
        self.right_dock.setWidget(right_widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.right_dock)
    
    def open_point_cloud(self):
        """打开点云文件"""
        try:
            file_dialog = QFileDialog()
            file_dialog.setFileMode(QFileDialog.ExistingFiles)
            file_dialog.setNameFilter("点云文件 (*.pcd *.ply *.xyz *.pts *.xyzn *.xyzrgb *.obj *.stl);;所有文件 (*.*)")
            
            if file_dialog.exec_():
                filenames = file_dialog.selectedFiles()
                if not filenames: return
                
                total_files = len(filenames)
                loaded_files = 0
                
                if total_files > 0:
                    self.vtk_widget.clear_all()
                
                for filename in filenames:
                    try:
                        _, file_ext = os.path.splitext(filename)
                        file_ext = file_ext.lower()
                        cloud = None
                        
                        if file_ext in ['.pcd', '.ply', '.xyz', '.pts', '.xyzn', '.xyzrgb']:
                            self.statusBar().showMessage(f'正在加载点云: {os.path.basename(filename)}')
                            cloud = PointCloudProcessor.load_point_cloud(filename)
                            if not cloud.has_colors():
                                cloud.paint_uniform_color(np.random.rand(3))
                
                        elif file_ext in ['.obj', '.stl']:
                            self.statusBar().showMessage(f'正在加载网格: {os.path.basename(filename)}')
                            mesh = o3d.io.read_triangle_mesh(filename)
                            if not mesh.has_vertex_colors():
                                mesh.paint_uniform_color(np.random.rand(3))
                            cloud = mesh
                        else:
                            self.log_to_console(f"不支持的文件类型: {file_ext}")
                            continue
                                
                        if cloud:
                            cloud_name = os.path.basename(filename).split('.')[0]
                            i = 1
                            original_name = cloud_name
                            while cloud_name in self.point_clouds:
                                cloud_name = f"{original_name}_{i}"
                                i += 1
                        
                            self.point_clouds[cloud_name] = cloud
                            self.add_cloud_to_tree(cloud_name)
                        
                        self.display_point_cloud(cloud_name)
                        loaded_files += 1
                        self.statusBar().showMessage(f'已加载 {loaded_files}/{total_files} 文件')
                        self.log_to_console(f"成功加载: {cloud_name}")
                        
                    except Exception as e:
                        self.log_to_console(f"加载失败: {os.path.basename(filename)}, 错误: {str(e)}")
                
                if loaded_files > 0:
                    success_message = f'成功加载 {loaded_files} 个文件'
                    self.statusBar().showMessage(success_message)
                    self.log_to_console(success_message)
                    self.vtk_widget.center_on_points()
                else:
                    self.statusBar().showMessage('未能加载任何文件')
                
        except Exception as e:
                self.statusBar().showMessage(f'加载过程中发生错误: {str(e)}')
                QMessageBox.critical(self, "错误", f"加载时发生错误: {str(e)}")
    
    def get_selected_point_clouds(self, count=1):
        selected_items = self.cloud_tree.selectedItems()
        if len(selected_items) != count:
            QMessageBox.warning(self, "警告", f"请选择{count}个点云")
            return []
        
        result = []
        for item in selected_items:
            cloud_name = item.text(1)
            if cloud_name not in self.point_clouds:
                QMessageBox.warning(self, "警告", f"找不到选定的点云: {cloud_name}")
                return []
            result.append((cloud_name, self.point_clouds[cloud_name]))
        return result
    
    def get_selected_point_cloud(self):
        result = self.get_selected_point_clouds(1)
        if not result:
            return None, None
        return result[0]

    def save_point_cloud(self):
        """保存点云或三角网格文件"""
        geometry_name, geometry = self.get_selected_point_cloud()
        if not geometry_name: return
        
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            file_filters = 'Mesh Files (*.ply);;OBJ Files (*.obj);;STL Files (*.stl);;All Files (*)'
            default_suffix = '.ply'
        else:
            file_filters = 'PCD Files (*.pcd);;PLY Files (*.ply);;XYZ Files (*.xyz);;All Files (*)'
            default_suffix = '.pcd'
        
        file_path, _ = QFileDialog.getSaveFileName(self, '保存文件', geometry_name, file_filters)
        if file_path:
            try:
                _, ext = os.path.splitext(file_path)
                if not ext: file_path += default_suffix
                PointCloudProcessor.save_point_cloud(file_path, geometry)
                self.statusBar().showMessage(f'已保存到 {file_path}')
                self.log_to_console(f"保存成功: {file_path}")
            except Exception as e:
                self.statusBar().showMessage(f'保存失败: {str(e)}')
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")
    
    def start_lidar_capture(self):
        """启动Livox雷达采集"""
        try:
            if self.lidar_capture_process is not None and self.lidar_capture_process.state() != QProcess.NotRunning:
                self.log_to_console("雷达采集程序正在运行中，请勿重复启动")
                return

            script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "core", "show_lidar.py"))
            if not os.path.exists(script_path):
                QMessageBox.critical(self, "错误", f"未找到雷达采集脚本:\n{script_path}")
                return

            self.lidar_capture_process = QProcess(self)
            self.lidar_capture_process.setWorkingDirectory(os.path.dirname(script_path))
            self.lidar_capture_process.setProgram(sys.executable)
            self.lidar_capture_process.setArguments(["-u", script_path])
            self.lidar_capture_process.finished.connect(self._on_lidar_capture_finished)
            self.lidar_capture_process.errorOccurred.connect(self._on_lidar_capture_error)

            self.lidar_capture_process.start()
            self.log_to_console(f"已启动雷达采集脚本: {script_path}")
            self.statusBar().showMessage('已启动雷达采集...')
        except Exception as e:
            QMessageBox.critical(self, "错误", f"雷达采集启动失败: {str(e)}")

    def _on_lidar_capture_finished(self, exit_code, exit_status):
        if exit_code == 0:
            self.statusBar().showMessage('雷达采集完成')
            self.log_to_console("雷达采集完成")
        else:
            self.statusBar().showMessage(f'雷达采集异常退出: {exit_code}')

    def _on_lidar_capture_error(self, error):
        self.log_to_console(f"雷达采集进程错误: {error}")

    def _get_calibration_file_path(self):
        """获取唯一的JSON配置文件路径"""
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "data"))
        os.makedirs(data_dir, exist_ok=True)
        return os.path.join(data_dir, "calibration_config.json")

    def _load_calibration_config(self):
        """仅从JSON文件加载标定配置"""
        default_config = {"dx": 0.0, "dy": 0.0, "dz": 0.0}
        json_path = self._get_calibration_file_path()
        try:
            if os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return {
                    "dx": float(data.get("dx", 0.0)), 
                    "dy": float(data.get("dy", 0.0)), 
                    "dz": float(data.get("dz", 0.0))
                }
        except Exception as e:
            self.log_to_console(f"加载配置文件失败: {str(e)}")
        return default_config

    def _save_calibration_config(self, dx, dy, dz):
        """仅将标定配置保存为JSON格式"""
        json_path = self._get_calibration_file_path()
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"dx": dx, "dy": dy, "dz": dz}, f, ensure_ascii=False, indent=2)
            self.calibration_config = {"dx": dx, "dy": dy, "dz": dz}
            return json_path
        except Exception as e:
            self.log_to_console(f"保存配置文件失败: {str(e)}")
            return None

    def open_calibration_dialog(self):
        config = self._load_calibration_config()
        dialog = QDialog(self)
        dialog.setWindowTitle("标定")
        dialog.setMinimumWidth(380)
        layout = QVBoxLayout(dialog)
        
        form_layout = QFormLayout()
        dx_spin = QDoubleSpinBox(); dx_spin.setRange(-100000.0, 100000.0); dx_spin.setDecimals(6); dx_spin.setValue(config["dx"])
        dy_spin = QDoubleSpinBox(); dy_spin.setRange(-100000.0, 100000.0); dy_spin.setDecimals(6); dy_spin.setValue(config["dy"])
        dz_spin = QDoubleSpinBox(); dz_spin.setRange(-100000.0, 100000.0); dz_spin.setDecimals(6); dz_spin.setValue(config["dz"])

        form_layout.addRow("ΔX", dx_spin); form_layout.addRow("ΔY", dy_spin); form_layout.addRow("ΔZ", dz_spin)
        layout.addLayout(form_layout)

        confirm_btn = QPushButton("确定")
        confirm_btn.clicked.connect(dialog.accept)
        layout.addWidget(confirm_btn)

        if dialog.exec_() == QDialog.Accepted:
            dx, dy, dz = float(dx_spin.value()), float(dy_spin.value()), float(dz_spin.value())
            self._save_calibration_config(dx, dy, dz)
            self.log_to_console(f"标定配置已更新: ΔX={dx}, ΔY={dy}, ΔZ={dz}")

    def visualize_with_calibration(self):
        """可视化(坐标补偿)"""
        json_path = self._get_calibration_file_path()
        if not os.path.exists(json_path):
            QMessageBox.warning(self, "警告", "未找到标定配置，请先点击“标定”并确定保存。")
            return

        calibration = self._load_calibration_config()
        input_files, _ = QFileDialog.getOpenFileNames(self, "选择待补偿点云文件", "", "点云文件 (*.pcd *.ply *.xyz);;所有文件 (*)")
        if not input_files: return

        output_dir = os.path.join(os.path.dirname(input_files[0]), "compensated_output")
        os.makedirs(output_dir, exist_ok=True)
        dx, dy, dz = calibration["dx"], calibration["dy"], calibration["dz"]
        
        for file_path in input_files:
            try:
                cloud = PointCloudProcessor.load_point_cloud(file_path)
                if not cloud or len(cloud.points) == 0: continue

                points = np.asarray(cloud.points).copy()
                points[:, 0] += dx; points[:, 1] += dy; points[:, 2] += dz
                cloud.points = o3d.utility.Vector3dVector(points)

                name, ext = os.path.splitext(os.path.basename(file_path))
                output_path = os.path.join(output_dir, f"{name}_compensated{ext}")
                PointCloudProcessor.save_point_cloud(output_path, cloud)

                unique_name = f"{name}_compensated"
                self.point_clouds[unique_name] = cloud
                self.add_cloud_to_tree(unique_name, category="补偿结果")
                self.display_point_cloud(unique_name)
            except Exception as e:
                self.log_to_console(f"补偿失败: {file_path}, 错误: {str(e)}")
        
        self.vtk_widget.center_on_points()
        self.log_to_console(f"可视化补偿完成。")
    
    def display_point_cloud(self, cloud_name):
        if cloud_name not in self.point_clouds: return
        cloud = self.point_clouds[cloud_name]
        points = np.asarray(cloud.points)
        
        if hasattr(cloud, 'colors') and len(cloud.colors) > 0:
            colors = np.asarray(cloud.colors)
        else:
            colors = np.tile(np.random.random(3), (len(points), 1))
        
        self.vtk_widget.add_point_cloud(points, colors, name=cloud_name)
        
        if cloud_name in self.point_markers and self.point_markers[cloud_name]:
            for point_coords, label in self.point_markers[cloud_name]:
                color = (1.0, 0.0, 0.0) if label.startswith('A') else (0.0, 0.0, 1.0)
                self.vtk_widget.add_labeled_point(point_coords, label, color)
    
    def update_property_panel(self, cloud_name):
        if cloud_name not in self.point_clouds: return
        data = self.point_clouds[cloud_name]
        
        if isinstance(data, o3d.geometry.TriangleMesh):
            self.points_label.setText(f'{len(np.asarray(data.vertices))} 顶点, {len(np.asarray(data.triangles))} 三角形')
        else:
            self.points_label.setText(f'{len(np.asarray(data.points))} 个点')
            
        min_bound = data.get_min_bound()
        max_bound = data.get_max_bound()
        dimensions = max_bound - min_bound
        self.dimensions_label.setText(f'{dimensions[0]:.2f} x {dimensions[1]:.2f} x {dimensions[2]:.2f}')
    
    def on_cloud_selection_changed(self):
        selected_items = self.cloud_tree.selectedItems()
        if len(selected_items) == 1:
            self.update_property_panel(selected_items[0].text(1))
    
    def on_cloud_visibility_changed(self, item, column):
        if column == 0:
            self.update_all_visible_point_clouds()
    
    def remove_noise(self):
        """去除噪声点"""
        cloud_name, point_cloud = self.get_selected_point_cloud()
        if not cloud_name: return
        
        dialog = NoiseRemovalDialog(self)
        if dialog.exec_() != NoiseRemovalDialog.Accepted: return
            
        params = dialog.get_parameters()
        try:
            self.statusBar().showMessage('正在处理...')
            filtered_cloud = PointCloudProcessor.remove_noise(point_cloud, params['nb_neighbors'], params['std_ratio'])
            new_name = f"{cloud_name}_filtered"
            self.point_clouds[new_name] = filtered_cloud
            self.add_cloud_to_tree(new_name)
            self.display_point_cloud(new_name)
            self.statusBar().showMessage(f'已去噪 ({len(filtered_cloud.points)} 个点)')
        except Exception as e:
            QMessageBox.critical(self, "错误", f"去噪处理失败: {str(e)}")
    
    def extract_roi_region(self):
        """提取ROI区域点云"""
        cloud_name, point_cloud = self.get_selected_point_cloud()
        if not cloud_name: return
        
        dialog = ROIExtractDialog(self, point_cloud)
        if dialog.exec_() != ROIExtractDialog.Accepted: return
            
        params = dialog.get_parameters()
        try:
            self.statusBar().showMessage('正在提取ROI区域...')
            roi_cloud = PointCloudProcessor.extract_roi(point_cloud, **params)
            if len(roi_cloud.points) == 0:
                QMessageBox.warning(self, "警告", "ROI区域内没有点，请检查范围设置")
                return
            new_name = f"{cloud_name}_roi"
            self.point_clouds[new_name] = roi_cloud
            self.add_cloud_to_tree(new_name)
            self.display_point_cloud(new_name)
            self.statusBar().showMessage(f'ROI提取完成 ({len(roi_cloud.points)} 个点)')
        except Exception as e:
            QMessageBox.critical(self, "错误", f"ROI提取处理失败: {str(e)}")

    def update_all_visible_point_clouds(self):
        if not hasattr(self, 'vtk_widget'): return
        self.vtk_widget.clear_all()
        
        visible_clouds = []
        root = self.cloud_tree.invisibleRootItem()
        for i in range(root.childCount()):
            category_item = root.child(i)
            if category_item.childCount() > 0:
                for j in range(category_item.childCount()):
                    cloud_item = category_item.child(j)
                    if cloud_item.checkState(0) == Qt.Checked:
                        visible_clouds.append(cloud_item.text(1))
            elif category_item.checkState(0) == Qt.Checked:
                visible_clouds.append(category_item.text(1))
        
        for cloud_name in visible_clouds:
            if cloud_name in self.point_clouds:
                self.vtk_widget.open3d_to_vtk(self.point_clouds[cloud_name], name=cloud_name)
        
        for cloud_name in self.point_markers.keys():
            if cloud_name not in visible_clouds: continue
            for point, label in self.point_markers[cloud_name]:
                color = (1.0, 0.0, 0.0) if label.startswith('A') else (0.0, 0.0, 1.0) if label.startswith('R') else (0.0, 1.0, 0.0)
                self.vtk_widget.add_labeled_point(point, label, color)
        
        self.vtk_widget.reset_view()
    
    def show_cloud_context_menu(self, position):
        selected_items = self.cloud_tree.selectedItems()
        if not selected_items: return
        context_menu = QMenu(self)
        delete_action = context_menu.addAction("删除")
        delete_action.triggered.connect(self.delete_selected_point_clouds)
        context_menu.exec_(self.cloud_tree.mapToGlobal(position))
    
    def delete_selected_point_clouds(self):
        selected_items = self.cloud_tree.selectedItems()
        if not selected_items: return
        if QMessageBox.question(self, "确认删除", f"确定要删除选中的 {len(selected_items)} 个项目吗?") == QMessageBox.Yes:
            for item in selected_items:
                cloud_name = item.text(1)
                if cloud_name in self.point_clouds:
                    del self.point_clouds[cloud_name]
                parent = item.parent()
                if parent: parent.removeChild(item)
                else: self.cloud_tree.takeTopLevelItem(self.cloud_tree.indexOfTopLevelItem(item))
            self.update_all_visible_point_clouds()
        
    def add_cloud_to_tree(self, cloud_name, category=""):
        category_item = None
        if category:
            for i in range(self.cloud_tree.topLevelItemCount()):
                item = self.cloud_tree.topLevelItem(i)
                if item.text(0) == category:
                    category_item = item
                    break
            if not category_item:
                category_item = QTreeWidgetItem(self.cloud_tree)
                category_item.setText(0, category)
                category_item.setFlags(category_item.flags() | Qt.ItemIsUserCheckable)
                category_item.setExpanded(True)
                self.cloud_tree.addTopLevelItem(category_item)
        
        cloud_item = QTreeWidgetItem()
        cloud_item.setText(1, cloud_name)
        cloud_item.setFlags(cloud_item.flags() | Qt.ItemIsUserCheckable)
        cloud_item.setCheckState(0, Qt.Checked)
        
        if category_item: category_item.addChild(cloud_item)
        else: self.cloud_tree.addTopLevelItem(cloud_item)
        return cloud_item

    def change_point_size(self, value=None):
        if value is not None and hasattr(self, 'vtk_widget'):
            self.vtk_widget.set_point_size(value)