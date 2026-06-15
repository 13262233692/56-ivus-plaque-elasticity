"""
Plotly 极坐标弹性云图可视化模块

在 Plotly 的二维极坐标盘内动态重构出平滑的多层血管壁弹性系数云图。
支持交互式操作，包括缩放、旋转、悬停信息显示等。

同时提供展开式视图（Unrolled View）和极坐标视图（Polar View）两种显示方式。
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Tuple, List
from dataclasses import dataclass
from scipy.interpolate import griddata


@dataclass
class VisualizationConfig:
    """
    可视化配置

    Attributes:
        title: 图表标题
        color_scale_strain: 应变色标名称
        color_scale_elasticity: 弹性色标名称
        color_scale_ivus: IVUS 图像色标
        min_radius: 最小半径 (mm)
        max_radius: 最大半径 (mm)
        show_layers: 是否显示分层边界
        show_colorbar: 是否显示色标
        background_color: 背景颜色
        paper_bgcolor: 画布背景颜色
    """

    title: str = "IVUS 血管壁弹性分布图"
    color_scale_strain: str = "RdBu_r"
    color_scale_elasticity: str = "Viridis"
    color_scale_ivus: str = "gray"
    min_radius: float = 0.0
    max_radius: float = 5.0
    show_layers: bool = True
    show_colorbar: bool = True
    background_color: str = "white"
    paper_bgcolor: str = "white"
    strain_range: Tuple[float, float] = (-0.02, 0.02)
    elasticity_range: Tuple[float, float] = (0, 500)
    polar_resolution: int = 500


class PolarElasticityVisualizer:
    """
    极坐标弹性云图可视化器

    使用 Plotly 构建交互式极坐标图和展开式视图，
    展示血管壁的弹性/应变分布。
    """

    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()

    def _polar_to_cartesian(
        self,
        data: np.ndarray,
        depths: np.ndarray,
        num_lines: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        将极坐标数据转换为笛卡尔坐标网格（NaN 安全）

        Args:
            data: 极坐标数据 [num_lines, num_depths]
            depths: 深度数组 [num_depths] (mm)
            num_lines: 扫描线数量

        Returns:
            tuple: (X 网格, Y 网格, Z 值网格)
        """
        safe_data = data.copy()
        nan_mask = ~np.isfinite(safe_data)
        safe_data[nan_mask] = 0.0

        theta = np.linspace(0, 2 * np.pi, num_lines, endpoint=False)
        r = depths

        theta_grid, r_grid = np.meshgrid(theta, r, indexing="ij")

        x = r_grid * np.cos(theta_grid)
        y = r_grid * np.sin(theta_grid)

        res = self.config.polar_resolution
        max_r = self.config.max_radius
        xi = np.linspace(-max_r, max_r, res)
        yi = np.linspace(-max_r, max_r, res)
        XI, YI = np.meshgrid(xi, yi)

        RI = np.sqrt(XI**2 + YI**2)
        mask = RI <= max_r

        points = np.column_stack([x.ravel(), y.ravel()])
        values = safe_data.ravel()

        nan_points = nan_mask.ravel()
        valid_points = ~nan_points

        if np.sum(valid_points) < 3:
            Z = np.full((res, res), np.nan)
            Z[~mask] = np.nan
            return XI, YI, Z

        zi = griddata(
            points[valid_points],
            values[valid_points],
            (XI, YI),
            method="linear",
            fill_value=np.nan,
        )

        zi[~mask] = np.nan

        return XI, YI, zi

    def create_strain_polar_chart(
        self,
        strain_result,
        layer_data: Optional[dict] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        创建应变分布极坐标图（圆形视图）

        Args:
            strain_result: 应变计算结果 (StrainResult)
            layer_data: 血管分层数据
            title: 图表标题

        Returns:
            go.Figure: Plotly 图表对象
        """
        num_lines = strain_result.num_lines
        depths = strain_result.depth_centers
        strain = strain_result.strain

        X, Y, Z = self._polar_to_cartesian(strain, depths, num_lines)

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=Z,
                x=X[0, :],
                y=Y[:, 0],
                colorscale=self.config.color_scale_strain,
                zmin=self.config.strain_range[0],
                zmax=self.config.strain_range[1],
                colorbar=dict(
                    title=dict(text="应变 (ε)", side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>应变: %{z:.4f}<extra></extra>",
                name="应变分布",
            )
        )

        fig = self._apply_polar_cartesian_layout(
            fig,
            title or self.config.title + " - 应变分布 (极坐标)",
        )

        if layer_data is not None and self.config.show_layers:
            fig = self._add_layer_boundaries_polar(fig, layer_data)

        return fig

    def create_strain_unrolled_chart(
        self,
        strain_result,
        layer_data: Optional[dict] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        创建应变分布展开式视图（矩形视图）

        Args:
            strain_result: 应变计算结果
            layer_data: 血管分层数据
            title: 图表标题

        Returns:
            go.Figure: Plotly 图表对象
        """
        num_lines = strain_result.num_lines
        depths = strain_result.depth_centers
        strain = strain_result.strain

        theta_deg = np.linspace(0, 360, num_lines, endpoint=False)

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=strain.T,
                x=theta_deg,
                y=depths,
                colorscale=self.config.color_scale_strain,
                zmin=self.config.strain_range[0],
                zmax=self.config.strain_range[1],
                colorbar=dict(
                    title=dict(text="应变 (ε)", side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="角度: %{x:.1f}°<br>深度: %{y:.2f} mm<br>应变: %{z:.4f}<extra></extra>",
                name="应变分布",
            )
        )

        fig = self._apply_unrolled_layout(
            fig,
            title or self.config.title + " - 应变分布 (展开图)",
        )

        if layer_data is not None and self.config.show_layers:
            fig = self._add_layer_boundaries_unrolled(fig, layer_data, theta_deg)

        return fig

    def create_elasticity_polar_chart(
        self,
        elasticity_map: np.ndarray,
        depths: np.ndarray,
        num_lines: int,
        layer_data: Optional[dict] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        创建弹性系数分布极坐标图

        Args:
            elasticity_map: 弹性系数图 [num_lines, num_depths]
            depths: 深度数组 [num_depths] (mm)
            num_lines: 扫描线数量
            layer_data: 血管分层数据
            title: 图表标题

        Returns:
            go.Figure: Plotly 图表对象
        """
        X, Y, Z = self._polar_to_cartesian(elasticity_map, depths, num_lines)

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=Z,
                x=X[0, :],
                y=Y[:, 0],
                colorscale=self.config.color_scale_elasticity,
                zmin=self.config.elasticity_range[0],
                zmax=self.config.elasticity_range[1],
                colorbar=dict(
                    title=dict(text="弹性系数 (kPa)", side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>弹性: %{z:.1f} kPa<extra></extra>",
                name="弹性分布",
            )
        )

        fig = self._apply_polar_cartesian_layout(
            fig,
            title or self.config.title + " - 弹性分布 (极坐标)",
        )

        if layer_data is not None and self.config.show_layers:
            fig = self._add_layer_boundaries_polar(fig, layer_data)

        return fig

    def create_elasticity_unrolled_chart(
        self,
        elasticity_map: np.ndarray,
        depths: np.ndarray,
        num_lines: int,
        layer_data: Optional[dict] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        创建弹性系数分布展开式视图

        Args:
            elasticity_map: 弹性系数图 [num_lines, num_depths]
            depths: 深度数组 [num_depths] (mm)
            num_lines: 扫描线数量
            layer_data: 血管分层数据
            title: 图表标题

        Returns:
            go.Figure: Plotly 图表对象
        """
        theta_deg = np.linspace(0, 360, num_lines, endpoint=False)

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=elasticity_map.T,
                x=theta_deg,
                y=depths,
                colorscale=self.config.color_scale_elasticity,
                zmin=self.config.elasticity_range[0],
                zmax=self.config.elasticity_range[1],
                colorbar=dict(
                    title=dict(text="弹性系数 (kPa)", side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="角度: %{x:.1f}°<br>深度: %{y:.2f} mm<br>弹性: %{z:.1f} kPa<extra></extra>",
                name="弹性分布",
            )
        )

        fig = self._apply_unrolled_layout(
            fig,
            title or self.config.title + " - 弹性分布 (展开图)",
        )

        if layer_data is not None and self.config.show_layers:
            fig = self._add_layer_boundaries_unrolled(fig, layer_data, theta_deg)

        return fig

    def create_envelope_polar_chart(
        self,
        envelope: np.ndarray,
        sampling_freq: float,
        title: Optional[str] = None,
        log_compression: bool = True,
        dynamic_range: float = 60.0,
    ) -> go.Figure:
        """
        创建 IVUS 图像极坐标图

        Args:
            envelope: 包络数据 [num_lines, num_samples]
            sampling_freq: 采样频率 (Hz)
            title: 图表标题
            log_compression: 是否使用对数压缩
            dynamic_range: 动态范围 (dB)

        Returns:
            go.Figure: Plotly 图表对象
        """
        num_lines, num_samples = envelope.shape
        speed_of_sound = 1540.0
        depths = np.arange(num_samples) * speed_of_sound * 1000 / (2 * sampling_freq)

        if log_compression:
            display_data = 20 * np.log10(
                np.maximum(np.abs(envelope), 1e-10) / np.max(np.abs(envelope))
            )
            zmin = -dynamic_range
            zmax = 0
            colorscale = self.config.color_scale_ivus
            colorbar_title = "强度 (dB)"
        else:
            display_data = envelope
            zmin = None
            zmax = None
            colorscale = self.config.color_scale_ivus
            colorbar_title = "幅值"

        X, Y, Z = self._polar_to_cartesian(display_data, depths, num_lines)

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=Z,
                x=X[0, :],
                y=Y[:, 0],
                colorscale=colorscale,
                zmin=zmin,
                zmax=zmax,
                colorbar=dict(
                    title=dict(text=colorbar_title, side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>强度: %{z:.1f}<extra></extra>",
                name="IVUS 图像",
            )
        )

        fig = self._apply_polar_cartesian_layout(
            fig,
            title or "IVUS 血管横截面图像 (极坐标)",
        )

        return fig

    def create_envelope_unrolled_chart(
        self,
        envelope: np.ndarray,
        sampling_freq: float,
        title: Optional[str] = None,
        log_compression: bool = True,
        dynamic_range: float = 60.0,
    ) -> go.Figure:
        """
        创建 IVUS 图像展开式视图

        Args:
            envelope: 包络数据 [num_lines, num_samples]
            sampling_freq: 采样频率 (Hz)
            title: 图表标题
            log_compression: 是否使用对数压缩
            dynamic_range: 动态范围 (dB)

        Returns:
            go.Figure: Plotly 图表对象
        """
        num_lines, num_samples = envelope.shape
        speed_of_sound = 1540.0
        depths = np.arange(num_samples) * speed_of_sound * 1000 / (2 * sampling_freq)
        theta_deg = np.linspace(0, 360, num_lines, endpoint=False)

        if log_compression:
            display_data = 20 * np.log10(
                np.maximum(np.abs(envelope), 1e-10) / np.max(np.abs(envelope))
            )
            zmin = -dynamic_range
            zmax = 0
            colorscale = self.config.color_scale_ivus
            colorbar_title = "强度 (dB)"
        else:
            display_data = envelope
            zmin = None
            zmax = None
            colorscale = self.config.color_scale_ivus
            colorbar_title = "幅值"

        fig = go.Figure()

        fig.add_trace(
            go.Heatmap(
                z=display_data.T,
                x=theta_deg,
                y=depths,
                colorscale=colorscale,
                zmin=zmin,
                zmax=zmax,
                colorbar=dict(
                    title=dict(text=colorbar_title, side="right"),
                    thickness=15,
                )
                if self.config.show_colorbar
                else None,
                hovertemplate="角度: %{x:.1f}°<br>深度: %{y:.2f} mm<br>强度: %{z:.1f}<extra></extra>",
                name="IVUS 图像",
            )
        )

        fig = self._apply_unrolled_layout(
            fig,
            title or "IVUS 血管横截面图像 (展开图)",
        )

        return fig

    def create_multi_panel_figure(
        self,
        strain_result,
        envelope: np.ndarray,
        sampling_freq: float,
        elasticity_map: Optional[np.ndarray] = None,
        layer_data: Optional[dict] = None,
        view_type: str = "polar",
    ) -> go.Figure:
        """
        创建多面板综合显示图

        Args:
            strain_result: 应变计算结果
            envelope: 包络数据
            sampling_freq: 采样频率
            elasticity_map: 弹性系数图
            layer_data: 分层数据
            view_type: 视图类型 ('polar' 或 'unrolled')

        Returns:
            go.Figure: 多面板 Plotly 图表
        """
        num_cols = 3 if elasticity_map is not None else 2

        subplot_titles = ["IVUS 图像", "应变分布"]
        if elasticity_map is not None:
            subplot_titles.append("弹性分布")

        fig = make_subplots(
            rows=1,
            cols=num_cols,
            subplot_titles=tuple(subplot_titles),
            horizontal_spacing=0.1,
        )

        if view_type == "polar":
            ivus_fig = self.create_envelope_polar_chart(envelope, sampling_freq)
            strain_fig = self.create_strain_polar_chart(strain_result, layer_data)
            if elasticity_map is not None:
                elastic_fig = self.create_elasticity_polar_chart(
                    elasticity_map,
                    strain_result.depth_centers,
                    strain_result.num_lines,
                    layer_data,
                )
        else:
            ivus_fig = self.create_envelope_unrolled_chart(envelope, sampling_freq)
            strain_fig = self.create_strain_unrolled_chart(strain_result, layer_data)
            if elasticity_map is not None:
                elastic_fig = self.create_elasticity_unrolled_chart(
                    elasticity_map,
                    strain_result.depth_centers,
                    strain_result.num_lines,
                    layer_data,
                )

        for trace in ivus_fig.data:
            fig.add_trace(trace, row=1, col=1)

        for trace in strain_fig.data:
            fig.add_trace(trace, row=1, col=2)

        if elasticity_map is not None:
            for trace in elastic_fig.data:
                fig.add_trace(trace, row=1, col=3)

        max_r = self.config.max_radius
        if view_type == "polar":
            for col in range(1, num_cols + 1):
                fig.update_xaxes(
                    range=[-max_r, max_r],
                    scaleanchor="y",
                    scaleratio=1,
                    row=1,
                    col=col,
                    showgrid=False,
                    zeroline=False,
                )
                fig.update_yaxes(
                    range=[-max_r, max_r],
                    row=1,
                    col=col,
                    showgrid=False,
                    zeroline=False,
                )
        else:
            for col in range(1, num_cols + 1):
                fig.update_xaxes(
                    title_text="角度 (°)",
                    range=[0, 360],
                    row=1,
                    col=col,
                )
                fig.update_yaxes(
                    title_text="深度 (mm)",
                    range=[self.config.min_radius, self.config.max_radius],
                    row=1,
                    col=col,
                )

        fig.update_layout(
            title=self.config.title,
            height=500,
            showlegend=False,
            paper_bgcolor=self.config.paper_bgcolor,
            plot_bgcolor=self.config.background_color,
        )

        return fig

    def create_strain_time_series(
        self,
        strain_results: list,
        angles_of_interest: Optional[List[float]] = None,
        depth_of_interest: Optional[float] = None,
    ) -> go.Figure:
        """
        创建应变时间序列图

        Args:
            strain_results: 多帧应变结果列表
            angles_of_interest: 感兴趣的角度列表 (度)
            depth_of_interest: 感兴趣的深度 (mm)

        Returns:
            go.Figure: 时间序列图表
        """
        if not strain_results:
            return go.Figure()

        fig = go.Figure()

        time_points = []
        current_time = 0.0
        for sr in strain_results:
            time_points.append(current_time)
            current_time += sr.time_diff

        if angles_of_interest is not None:
            for angle in angles_of_interest:
                strain_values = []
                for sr in strain_results:
                    line_idx = int(angle / 360 * sr.num_lines) % sr.num_lines
                    if depth_of_interest is not None:
                        depth_idx = np.argmin(
                            np.abs(sr.depth_centers - depth_of_interest)
                        )
                        strain_values.append(sr.strain[line_idx, depth_idx])
                    else:
                        strain_values.append(np.mean(sr.strain[line_idx, :]))

                fig.add_trace(
                    go.Scatter(
                        x=time_points,
                        y=strain_values,
                        mode="lines+markers",
                        name=f"角度 {angle}°",
                        hovertemplate="时间: %{x:.3f} s<br>应变: %{y:.4f}<extra></extra>",
                    )
                )
        else:
            mean_strain = [np.mean(sr.strain) for sr in strain_results]
            fig.add_trace(
                go.Scatter(
                    x=time_points,
                    y=mean_strain,
                    mode="lines+markers",
                    name="平均应变",
                    line=dict(color="blue", width=2),
                    hovertemplate="时间: %{x:.3f} s<br>平均应变: %{y:.4f}<extra></extra>",
                )
            )

        fig.update_layout(
            title="应变随时间变化",
            xaxis_title="时间 (s)",
            yaxis_title="应变 (ε)",
            hovermode="x unified",
            paper_bgcolor=self.config.paper_bgcolor,
            plot_bgcolor=self.config.background_color,
        )

        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="lightgray")
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="lightgray")

        return fig

    def _apply_polar_cartesian_layout(
        self,
        fig: go.Figure,
        title: str,
    ) -> go.Figure:
        """
        应用极坐标笛卡尔布局

        Args:
            fig: Plotly 图表对象
            title: 标题

        Returns:
            go.Figure: 更新后的图表
        """
        max_r = self.config.max_radius

        fig.update_layout(
            title=title,
            xaxis=dict(
                title="X (mm)",
                range=[-max_r, max_r],
                scaleanchor="y",
                scaleratio=1,
                showgrid=True,
                gridcolor="lightgray",
                zerolinecolor="gray",
            ),
            yaxis=dict(
                title="Y (mm)",
                range=[-max_r, max_r],
                showgrid=True,
                gridcolor="lightgray",
                zerolinecolor="gray",
            ),
            paper_bgcolor=self.config.paper_bgcolor,
            plot_bgcolor=self.config.background_color,
            showlegend=False,
            margin=dict(l=40, r=40, t=60, b=40),
            width=600,
            height=600,
        )

        shapes = []
        for r in [1, 2, 3, 4, 5]:
            if r <= max_r:
                shapes.append(
                    dict(
                        type="circle",
                        xref="x",
                        yref="y",
                        x0=-r,
                        y0=-r,
                        x1=r,
                        y1=r,
                        line=dict(color="lightgray", width=1),
                    )
                )

        for angle in [0, 45, 90, 135, 180, 225, 270, 315]:
            rad = np.deg2rad(angle)
            x_end = max_r * np.cos(rad)
            y_end = max_r * np.sin(rad)
            shapes.append(
                dict(
                    type="line",
                    xref="x",
                    yref="y",
                    x0=0,
                    y0=0,
                    x1=x_end,
                    y1=y_end,
                    line=dict(color="lightgray", width=1),
                )
            )

        fig.update_layout(shapes=shapes)

        return fig

    def _apply_unrolled_layout(
        self,
        fig: go.Figure,
        title: str,
    ) -> go.Figure:
        """
        应用展开式视图布局

        Args:
            fig: Plotly 图表对象
            title: 标题

        Returns:
            go.Figure: 更新后的图表
        """
        fig.update_layout(
            title=title,
            xaxis=dict(
                title="角度 (°)",
                range=[0, 360],
                showgrid=True,
                gridcolor="lightgray",
            ),
            yaxis=dict(
                title="深度 (mm)",
                range=[self.config.min_radius, self.config.max_radius],
                showgrid=True,
                gridcolor="lightgray",
            ),
            paper_bgcolor=self.config.paper_bgcolor,
            plot_bgcolor=self.config.background_color,
            showlegend=False,
            margin=dict(l=60, r=40, t=60, b=50),
            width=800,
            height=500,
        )

        return fig

    def _add_layer_boundaries_polar(
        self,
        fig: go.Figure,
        layer_data: dict,
    ) -> go.Figure:
        """
        添加分层边界线到极坐标图

        Args:
            fig: Plotly 图表对象
            layer_data: 分层数据

        Returns:
            go.Figure: 更新后的图表
        """
        num_lines = len(layer_data.get("intima_boundary", []))
        if num_lines == 0:
            return fig

        theta = np.linspace(0, 2 * np.pi, num_lines, endpoint=False)

        layers = [
            ("内膜边界", layer_data.get("intima_boundary"), "red"),
            ("中膜边界", layer_data.get("media_boundary"), "orange"),
            ("外膜边界", layer_data.get("adventitia_boundary"), "green"),
        ]

        for name, boundary, color in layers:
            if boundary is not None and len(boundary) == num_lines:
                x = boundary * np.cos(theta)
                y = boundary * np.sin(theta)

                closed_x = np.append(x, x[0])
                closed_y = np.append(y, y[0])

                fig.add_trace(
                    go.Scatter(
                        x=closed_x,
                        y=closed_y,
                        mode="lines",
                        name=name,
                        line=dict(color=color, width=2),
                        hovertemplate=f"{name}<br>深度: %{{text}} mm<extra></extra>",
                        text=[f"{r:.2f}" for r in boundary],
                    )
                )

        return fig

    def _add_layer_boundaries_unrolled(
        self,
        fig: go.Figure,
        layer_data: dict,
        theta_deg: np.ndarray,
    ) -> go.Figure:
        """
        添加分层边界线到展开式视图

        Args:
            fig: Plotly 图表对象
            layer_data: 分层数据
            theta_deg: 角度数组 (度)

        Returns:
            go.Figure: 更新后的图表
        """
        layers = [
            ("内膜边界", layer_data.get("intima_boundary"), "red"),
            ("中膜边界", layer_data.get("media_boundary"), "orange"),
            ("外膜边界", layer_data.get("adventitia_boundary"), "green"),
        ]

        for name, boundary, color in layers:
            if boundary is not None and len(boundary) == len(theta_deg):
                fig.add_trace(
                    go.Scatter(
                        x=theta_deg,
                        y=boundary,
                        mode="lines",
                        name=name,
                        line=dict(color=color, width=2),
                        hovertemplate=f"{name}<br>角度: %{{x:.1f}}°<br>深度: %{{y:.2f}} mm<extra></extra>",
                    )
                )

        return fig

    @staticmethod
    def save_figure(fig: go.Figure, filepath: str, format: str = "html"):
        """
        保存图表

        Args:
            fig: Plotly 图表对象
            filepath: 文件路径
            format: 格式 ('html', 'png', 'svg', 'pdf')
        """
        if format == "html":
            fig.write_html(filepath)
        elif format in ("png", "svg", "pdf"):
            try:
                fig.write_image(filepath, format=format)
            except Exception as e:
                print(f"保存静态图片失败（可能缺少 kaleido 库）: {e}")
                print("已自动降级为 HTML 格式保存")
                fig.write_html(filepath + ".html")
        else:
            raise ValueError(f"不支持的格式: {format}")
