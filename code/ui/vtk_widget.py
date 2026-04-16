#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VTK显示模块 - 基于VTK的三维网格渲染实现 (精简版)
"""

import numpy as np
from PyQt5.QtWidgets import QFrame, QVBoxLayout
from PyQt5.QtCore import pyqtSignal
import open3d as o3d
import vtk
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

try:
    import vtkmodules.all as vtk
except ImportError:
    raise ImportError("请安装VTK库: pip install vtk")

class VTKWidget(QFrame):
    """VTK可视化部件，用于三维显示点云和网格"""
    
    # 保持信号定义以兼容 main_window.py 的绑定，但不实际触发
    point_picked = pyqtSignal(list)
    
    def __init__(self, parent=None):
        super(VTKWidget, self).__init__(parent)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)
        
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.2, 0.2, 0.3)
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
        
        self.interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        
        self.point_cloud_actors = {}
        self.mesh_actors = []
        
        # 使用基础的相机交互模式
        self.interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.setup_camera()
        
        self.vtk_widget.Initialize()
        self.vtk_widget.Start()
    
    def setup_camera(self):
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(0, 0, 10)
        camera.SetFocalPoint(0, 0, 0)
        camera.SetViewUp(0, 1, 0)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCamera()
    
    def add_point_cloud(self, points, colors=None, name=None):
        if len(points) == 0:
            return
            
        if name and name in self.point_cloud_actors:
            self.renderer.RemoveActor(self.point_cloud_actors[name])
            del self.point_cloud_actors[name]
        
        vtk_points = vtk.vtkPoints()
        vtk_cells = vtk.vtkCellArray()
        
        for i, point in enumerate(points):
            vtk_points.InsertNextPoint(point[0], point[1], point[2])
            vtk_cells.InsertNextCell(1)
            vtk_cells.InsertCellPoint(i)
        
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(vtk_points)
        polydata.SetVerts(vtk_cells)
        
        if colors is not None:
            vtk_colors = vtk.vtkUnsignedCharArray()
            vtk_colors.SetNumberOfComponents(3)
            vtk_colors.SetName("Colors")
            for color in colors:
                vtk_colors.InsertNextTuple3(int(color[0]*255), int(color[1]*255), int(color[2]*255))
            polydata.GetPointData().SetScalars(vtk_colors)
        
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetPointSize(2)
        
        self.renderer.AddActor(actor)
        
        import uuid
        actual_name = name if name else str(uuid.uuid4())
        self.point_cloud_actors[actual_name] = actor
        
        self.vtk_widget.GetRenderWindow().Render()
        self.reset_view()

    def add_labeled_point(self, position, label, color=(1.0, 0.0, 0.0)):
        # 仅保留空方法以兼容 main_window.py 的调用逻辑，防止报错
        pass
    
    def clear_all(self):
        for actor in self.point_cloud_actors.values():
            self.renderer.RemoveActor(actor)
        self.point_cloud_actors = {}
        
        for actor in self.mesh_actors:
            self.renderer.RemoveActor(actor)
        self.mesh_actors = []
        
        self.vtk_widget.GetRenderWindow().Render()
    
    def reset_view(self):
        camera = self.renderer.GetActiveCamera()
        view_up = camera.GetViewUp()
        
        if self.point_cloud_actors or self.mesh_actors:
            self.center_on_points()
        else:
            self.renderer.ResetCamera()
            
        if abs(view_up[2]) > 0.999:
            camera.SetViewUp(0, 1, 0)
        else:
            camera.SetViewUp(view_up)
            
        camera.OrthogonalizeViewUp()
        self.vtk_widget.GetRenderWindow().Render()
    
    def center_on_points(self):
        if not self.point_cloud_actors and not self.mesh_actors:
            return
            
        bounds = [float('inf'), float('-inf'), float('inf'), float('-inf'), float('inf'), float('-inf')]
        
        for actor in self.point_cloud_actors.values():
            ab = actor.GetBounds()
            bounds = [min(bounds[0], ab[0]), max(bounds[1], ab[1]), min(bounds[2], ab[2]), max(bounds[3], ab[3]), min(bounds[4], ab[4]), max(bounds[5], ab[5])]
            
        for actor in self.mesh_actors:
            ab = actor.GetBounds()
            bounds = [min(bounds[0], ab[0]), max(bounds[1], ab[1]), min(bounds[2], ab[2]), max(bounds[3], ab[3]), min(bounds[4], ab[4]), max(bounds[5], ab[5])]
            
        if bounds[0] == float('inf'):
            self.renderer.ResetCamera()
            return
            
        center = [(bounds[1]+bounds[0])/2.0, (bounds[3]+bounds[2])/2.0, (bounds[5]+bounds[4])/2.0]
        size = max(abs(bounds[1]-bounds[0]), abs(bounds[3]-bounds[2]), abs(bounds[5]-bounds[4]))
        
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(center[0], center[1], center[2])
        distance = size * 2.0
        camera.SetPosition(center[0], center[1], center[2] + distance)
        camera.SetClippingRange(distance * 0.001, distance * 10.0)
        
        self.vtk_widget.GetRenderWindow().Render()
    
    def set_point_size(self, size):
        for actor in self.point_cloud_actors.values():
            actor.GetProperty().SetPointSize(size)
        self.vtk_widget.GetRenderWindow().Render()

    def add_mesh(self, vertices, triangles, vertex_colors=None, normals=None):
        points = vtk.vtkPoints()
        cells = vtk.vtkCellArray()
        
        for vertex in vertices:
            points.InsertNextPoint(vertex[0], vertex[1], vertex[2])
            
        for triangle in triangles:
            cell = vtk.vtkTriangle()
            cell.GetPointIds().SetId(0, int(triangle[0]))
            cell.GetPointIds().SetId(1, int(triangle[1]))
            cell.GetPointIds().SetId(2, int(triangle[2]))
            cells.InsertNextCell(cell)
            
        mesh = vtk.vtkPolyData()
        mesh.SetPoints(points)
        mesh.SetPolys(cells)
        
        if vertex_colors is not None:
            colors = vtk.vtkUnsignedCharArray()
            colors.SetNumberOfComponents(3)
            colors.SetName("Colors")
            for color in vertex_colors:
                colors.InsertNextTuple3(int(color[0]*255), int(color[1]*255), int(color[2]*255))
            mesh.GetPointData().SetScalars(colors)
            
        if normals is not None:
            vtk_normals = vtk.vtkFloatArray()
            vtk_normals.SetNumberOfComponents(3)
            vtk_normals.SetName("Normals")
            for normal in normals:
                vtk_normals.InsertNextTuple3(normal[0], normal[1], normal[2])
            mesh.GetPointData().SetNormals(vtk_normals)
        else:
            normal_generator = vtk.vtkPolyDataNormals()
            normal_generator.SetInputData(mesh)
            normal_generator.ComputePointNormalsOn()
            normal_generator.ComputeCellNormalsOff()
            normal_generator.Update()
            mesh = normal_generator.GetOutput()
            
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        
        if vertex_colors is not None:
            mapper.SetScalarModeToUsePointData()
            mapper.ScalarVisibilityOn()
            
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        
        prop = actor.GetProperty()
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.3)
        prop.SetDiffuse(0.7)
        prop.SetSpecular(0.5)
        prop.SetSpecularPower(20)
        prop.SetEdgeVisibility(True)
        prop.SetEdgeColor(0.0, 0.0, 0.0)
        
        self.renderer.AddActor(actor)
        self.mesh_actors.append(actor)
        self.renderer.ResetCamera()
        self.vtk_widget.GetRenderWindow().Render()
    
    def open3d_to_vtk(self, geometry, clear_previous=False, name=None):
        if clear_previous:
            self.clear_all()
            
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            vertices = np.asarray(geometry.vertices)
            triangles = np.asarray(geometry.triangles)
            vertex_colors = np.asarray(geometry.vertex_colors) if geometry.has_vertex_colors() else None
            vertex_normals = np.asarray(geometry.vertex_normals) if geometry.has_vertex_normals() else None
            self.add_mesh(vertices, triangles, vertex_colors, vertex_normals)
            
        elif isinstance(geometry, o3d.geometry.PointCloud):
            points = np.asarray(geometry.points)
            colors = np.asarray(geometry.colors) if geometry.has_colors() else None
            self.add_point_cloud(points, colors, name=name)
        else:
            raise TypeError("不支持的几何体类型")