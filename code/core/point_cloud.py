#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
点云数据处理模块 - 封装了Open3D的点云操作功能
"""

import numpy as np
import copy
import open3d as o3d
import os

class PointCloudProcessor:
    """点云数据处理类"""
    
    @staticmethod
    def load_point_cloud(file_path):
        """加载点云文件"""
        point_cloud = o3d.io.read_point_cloud(file_path)
        if point_cloud is None or len(point_cloud.points) == 0:
            return point_cloud
        if point_cloud.has_colors():
            return point_cloud
        if os.path.splitext(file_path)[1].lower() == ".pcd":
            pcd_intensity = PointCloudProcessor._read_intensity_from_pcd(file_path)
            if pcd_intensity is not None and len(pcd_intensity) == len(point_cloud.points):
                colors = PointCloudProcessor._intensity_to_colors(pcd_intensity)
                point_cloud.colors = o3d.utility.Vector3dVector(colors)
                return point_cloud
        intensity = PointCloudProcessor._read_intensity_with_tensor_io(file_path)
        if intensity is None:
            return point_cloud
        if len(intensity) != len(point_cloud.points):
            return point_cloud
        colors = PointCloudProcessor._intensity_to_colors(intensity)
        point_cloud.colors = o3d.utility.Vector3dVector(colors)
        return point_cloud

    @staticmethod
    def _read_intensity_with_tensor_io(file_path):
        try:
            tensor_pcd = o3d.t.io.read_point_cloud(file_path)
        except Exception:
            return None
        try:
            attribute_names = list(tensor_pcd.point)
        except Exception:
            return None
        candidates = [
            "intensity", "Intensity", "INTENSITY",
            "reflectivity", "Reflectivity", "REFLECTIVITY",
            "ref", "Ref", "REF",
            "scalar_intensity", "Scalar_Intensity", "scalar_Intensity"
        ]
        selected_name = None
        for name in candidates:
            if name in attribute_names:
                selected_name = name
                break
        if selected_name is None:
            return None
        try:
            intensity = tensor_pcd.point[selected_name].numpy()
        except Exception:
            return None
        intensity = np.asarray(intensity).reshape(-1)
        return intensity

    @staticmethod
    def _read_intensity_from_pcd(file_path):
        try:
            with open(file_path, "rb") as f:
                header_lines = []
                while True:
                    line_bytes = f.readline()
                    if not line_bytes:
                        return None
                    line = line_bytes.decode("ascii", errors="ignore").strip()
                    header_lines.append(line)
                    if line.upper().startswith("DATA"):
                        break
                raw_data = f.read()
        except Exception:
            return None
        header = {}
        for line in header_lines:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            header[key] = parts[1:]
        fields = header.get("FIELDS")
        sizes = [int(v) for v in header.get("SIZE", [])]
        types = header.get("TYPE", [])
        counts = [int(v) for v in header.get("COUNT", ["1"] * len(fields if fields else []))]
        points = int(header.get("POINTS", ["0"])[0])
        data_type = (header.get("DATA", [""])[0] if header.get("DATA") else "").lower()
        if not fields or not sizes or not types or points <= 0 or data_type != "binary":
            return None
        if not (len(fields) == len(sizes) == len(types) == len(counts)):
            return None
        intensity_idx = None
        for i, name in enumerate(fields):
            lower_name = name.lower()
            if lower_name in ("intensity", "reflectivity", "ref", "scalar_intensity"):
                intensity_idx = i
                break
        if intensity_idx is None:
            return None
        if counts[intensity_idx] != 1:
            return None
        format_map = {
            ("F", 4): "<f4",
            ("F", 8): "<f8",
            ("U", 1): "u1",
            ("U", 2): "<u2",
            ("U", 4): "<u4",
            ("I", 1): "i1",
            ("I", 2): "<i2",
            ("I", 4): "<i4"
        }
        dtype_fields = []
        for name, size, typ, count in zip(fields, sizes, types, counts):
            np_type = format_map.get((typ.upper(), size))
            if np_type is None:
                return None
            if count == 1:
                dtype_fields.append((name, np_type))
            else:
                dtype_fields.append((name, np_type, (count,)))
        dtype = np.dtype(dtype_fields)
        point_step = dtype.itemsize
        required_bytes = points * point_step
        if len(raw_data) < required_bytes:
            return None
        payload = raw_data[:required_bytes]
        try:
            arr = np.frombuffer(payload, dtype=dtype, count=points)
        except Exception:
            return None
        return np.asarray(arr[fields[intensity_idx]]).reshape(-1)

    @staticmethod
    def _intensity_to_colors(intensity):
        normalized = PointCloudProcessor._normalize_intensity(intensity)
        return PointCloudProcessor._jet_colormap(normalized)

    @staticmethod
    def _jet_colormap(values):
        values = np.asarray(values, dtype=np.float64)
        r = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
        return np.stack([r, g, b], axis=1)

    @staticmethod
    def _normalize_intensity(intensity):
        values = np.asarray(intensity, dtype=np.float64).copy()
        if values.size == 0:
            return values
        valid_mask = np.isfinite(values)
        if not np.any(valid_mask):
            return np.zeros_like(values)
        valid_values = values[valid_mask]
        min_val = np.min(valid_values)
        max_val = np.max(valid_values)
        if max_val - min_val < 1e-12:
            normalized = np.zeros_like(values)
            normalized[valid_mask] = 1.0
            normalized[~valid_mask] = 0.0
            return normalized
        normalized = np.zeros_like(values)
        normalized[valid_mask] = (values[valid_mask] - min_val) / (max_val - min_val)
        normalized[~valid_mask] = 0.0
        return normalized
    
    @staticmethod
    def save_point_cloud(filename, geometry):
        """保存点云或网格到文件"""
        _, ext = os.path.splitext(filename)
        ext = ext.lower()
        try:
            if isinstance(geometry, o3d.geometry.TriangleMesh):
                return o3d.io.write_triangle_mesh(filename, geometry)
            else:
                return o3d.io.write_point_cloud(filename, geometry)
        except Exception as e:
            raise ValueError(f"保存失败: {str(e)}")
    
    @staticmethod
    def remove_noise(point_cloud, nb_neighbors=20, std_ratio=2.0):
        """统计滤波去噪"""
        filtered_cloud, _ = point_cloud.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, 
            std_ratio=std_ratio
        )
        return filtered_cloud
    
    @staticmethod
    def extract_roi(point_cloud, x_min=None, x_max=None, y_min=None, y_max=None, z_min=None, z_max=None):
        """提取ROI区域的点云 - 根据XYZ范围裁剪点云"""
        points = np.asarray(point_cloud.points)
        mask = np.ones(len(points), dtype=bool)
        
        if x_min is not None: mask = np.logical_and(mask, points[:, 0] >= x_min)
        if x_max is not None: mask = np.logical_and(mask, points[:, 0] <= x_max)
        if y_min is not None: mask = np.logical_and(mask, points[:, 1] >= y_min)
        if y_max is not None: mask = np.logical_and(mask, points[:, 1] <= y_max)
        if z_min is not None: mask = np.logical_and(mask, points[:, 2] >= z_min)
        if z_max is not None: mask = np.logical_and(mask, points[:, 2] <= z_max)
        
        filtered_points = points[mask]
        roi_cloud = o3d.geometry.PointCloud()
        roi_cloud.points = o3d.utility.Vector3dVector(filtered_points)
        
        if point_cloud.has_colors():
            colors = np.asarray(point_cloud.colors)
            filtered_colors = colors[mask]
            roi_cloud.colors = o3d.utility.Vector3dVector(filtered_colors)
            
        if point_cloud.has_normals():
            normals = np.asarray(point_cloud.normals)
            filtered_normals = normals[mask]
            roi_cloud.normals = o3d.utility.Vector3dVector(filtered_normals)
            
        return roi_cloud