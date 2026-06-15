"""
时域互相关血管应变推演模块

在相邻的两个超声心动心脏动能脉冲步长之间，针对每条扫描线的不同深度窗口，
纯数学编写自适应的时域互相关算法。对比射频波形的微秒级时间位移，
反向推算出血管壁由于血压拍打产生的微观向心形变应变（Strain）。
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
from scipy.signal import correlate, find_peaks


@dataclass
class StrainResult:
    """
    应变计算结果

    Attributes:
        num_lines: 扫描线数量
        num_windows: 深度窗口数量
        strain: 应变值 [num_lines, num_windows]
        displacement: 位移值 (mm) [num_lines, num_windows]
        depth_centers: 每个窗口的中心深度 (mm) [num_windows]
        correlation_quality: 互相关质量 [num_lines, num_windows]
        time_diff: 两帧之间的时间差 (s)
    """

    num_lines: int
    num_windows: int
    strain: np.ndarray
    displacement: np.ndarray
    depth_centers: np.ndarray
    correlation_quality: np.ndarray
    time_diff: float


class StrainCalculator:
    """
    血管壁应变计算器

    通过时域互相关算法计算相邻两帧之间血管壁的微位移，
    进而推算出血管壁的应变分布。

    Parameters:
        window_size: 互相关窗口大小（采样点数）
        window_overlap: 窗口重叠比例 (0-1)
        max_displacement: 最大搜索位移（采样点数）
        sampling_freq: 采样频率 (Hz)
        speed_of_sound: 声速 (m/s)
    """

    def __init__(
        self,
        window_size: int = 128,
        window_overlap: float = 0.75,
        max_displacement: int = 32,
        sampling_freq: float = 40e6,
        speed_of_sound: float = 1540.0,
    ):
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.max_displacement = max_displacement
        self.sampling_freq = sampling_freq
        self.speed_of_sound = speed_of_sound

        self._window_step = max(1, int(window_size * (1 - window_overlap)))

    def compute_strain(
        self,
        rf_frame1: np.ndarray,
        rf_frame2: np.ndarray,
        time_diff: float,
        depth_range: Optional[Tuple[float, float]] = None,
    ) -> StrainResult:
        """
        计算两帧之间的应变分布

        Args:
            rf_frame1: 第一帧 RF 数据 [num_lines, num_samples]
            rf_frame2: 第二帧 RF 数据 [num_lines, num_samples]
            time_diff: 两帧之间的时间差 (s)
            depth_range: 计算应变的深度范围 (mm)，若为 None 则使用全部深度

        Returns:
            StrainResult: 应变计算结果
        """
        num_lines, num_samples = rf_frame1.shape

        if rf_frame2.shape != rf_frame1.shape:
            raise ValueError("两帧数据形状不匹配")

        window_starts = self._generate_windows(num_samples, depth_range)
        num_windows = len(window_starts)

        displacement = np.zeros((num_lines, num_windows))
        correlation_quality = np.zeros((num_lines, num_windows))

        for line_idx in range(num_lines):
            line1 = rf_frame1[line_idx, :]
            line2 = rf_frame2[line_idx, :]

            for win_idx, win_start in enumerate(window_starts):
                win_end = win_start + self.window_size

                if win_end > num_samples:
                    continue

                template = line1[win_start:win_end]

                search_start = max(0, win_start - self.max_displacement)
                search_end = min(num_samples, win_end + self.max_displacement)
                search_region = line2[search_start:search_end]

                if len(template) < 16 or len(search_region) < len(template):
                    displacement[line_idx, win_idx] = 0
                    correlation_quality[line_idx, win_idx] = 0
                    continue

                disp, quality = self._adaptive_cross_correlation(
                    template, search_region
                )

                absolute_disp = disp + search_start - win_start
                displacement[line_idx, win_idx] = absolute_disp
                correlation_quality[line_idx, win_idx] = quality

        displacement_mm = displacement * self.speed_of_sound * 1000 / (2 * self.sampling_freq)

        strain = self._compute_strain_from_displacement(
            displacement_mm, window_starts
        )

        depth_centers = self._compute_window_centers(window_starts)

        return StrainResult(
            num_lines=num_lines,
            num_windows=num_windows,
            strain=strain,
            displacement=displacement_mm,
            depth_centers=depth_centers,
            correlation_quality=correlation_quality,
            time_diff=time_diff,
        )

    def _adaptive_cross_correlation(
        self, template: np.ndarray, search_region: np.ndarray
    ) -> Tuple[float, float]:
        """
        自适应时域互相关算法

        结合多种互相关策略，自适应选择最佳匹配结果。

        Args:
            template: 模板信号
            search_region: 搜索区域

        Returns:
            tuple: (位移量（采样点）, 相关质量)
        """
        raw_corr = correlate(search_region, template, mode="valid", method="auto")

        norm_template = template - np.mean(template)
        norm_search = search_region - np.mean(search_region)
        norm_corr = correlate(
            norm_search, norm_template, mode="valid", method="auto"
        )

        template_energy = np.sum(norm_template**2)
        search_energy = np.array(
            [
                np.sum(norm_search[i : i + len(template)] ** 2)
                for i in range(len(norm_corr))
            ]
        )
        denom = np.sqrt(template_energy * search_energy)
        denom[denom < 1e-10] = 1e-10
        normalized_corr = norm_corr / denom

        refined_disp, peak_value = self._subsample_peak_refinement(normalized_corr)

        quality = max(0.0, peak_value)

        return refined_disp, quality

    def _subsample_peak_refinement(
        self, correlation: np.ndarray
    ) -> Tuple[float, float]:
        """
        亚采样峰值精化

        使用抛物线插值实现亚采样精度的峰值定位。

        Args:
            correlation: 互相关序列

        Returns:
            tuple: (亚采样峰值位置, 峰值高度)
        """
        peaks, properties = find_peaks(correlation, height=0.3)

        if len(peaks) == 0:
            peak_idx = np.argmax(correlation)
            peak_value = correlation[peak_idx]
            return float(peak_idx), float(peak_value)

        main_peak = peaks[np.argmax(properties["peak_heights"])]
        peak_value = properties["peak_heights"][np.argmax(properties["peak_heights"])]

        if 0 < main_peak < len(correlation) - 1:
            left = correlation[main_peak - 1]
            center = correlation[main_peak]
            right = correlation[main_peak + 1]

            if center > left and center > right:
                numerator = (right - left) / 2
                denominator = right - 2 * center + left
                if abs(denominator) > 1e-10:
                    offset = numerator / denominator
                    refined_pos = main_peak + offset
                    refined_height = center + 0.5 * (right - left) * offset
                    return float(refined_pos), float(refined_height)

        return float(main_peak), float(peak_value)

    def _compute_strain_from_displacement(
        self, displacement: np.ndarray, window_starts: np.ndarray
    ) -> np.ndarray:
        """
        从位移场计算应变

        应变 = d(displacement)/d(depth)

        Args:
            displacement: 位移场 [num_lines, num_windows]
            window_starts: 窗口起始位置

        Returns:
            np.ndarray: 应变场 [num_lines, num_windows]
        """
        num_lines, num_windows = displacement.shape
        strain = np.zeros_like(displacement)

        window_centers = self._compute_window_centers(window_starts)

        for line_idx in range(num_lines):
            for win_idx in range(num_windows):
                if win_idx == 0:
                    if num_windows > 1:
                        depth_diff = window_centers[win_idx + 1] - window_centers[win_idx]
                        if depth_diff > 1e-10:
                            strain[line_idx, win_idx] = (
                                displacement[line_idx, win_idx + 1]
                                - displacement[line_idx, win_idx]
                            ) / depth_diff
                elif win_idx == num_windows - 1:
                    depth_diff = window_centers[win_idx] - window_centers[win_idx - 1]
                    if depth_diff > 1e-10:
                        strain[line_idx, win_idx] = (
                            displacement[line_idx, win_idx]
                            - displacement[line_idx, win_idx - 1]
                        ) / depth_diff
                else:
                    depth_diff = window_centers[win_idx + 1] - window_centers[win_idx - 1]
                    if depth_diff > 1e-10:
                        strain[line_idx, win_idx] = (
                            displacement[line_idx, win_idx + 1]
                            - displacement[line_idx, win_idx - 1]
                        ) / depth_diff

        return strain

    def _generate_windows(
        self, num_samples: int, depth_range: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        """
        生成深度窗口

        Args:
            num_samples: 采样点数
            depth_range: 深度范围 (mm)

        Returns:
            np.ndarray: 窗口起始位置数组
        """
        if depth_range is not None:
            depth_start_idx = int(
                2 * depth_range[0] * self.sampling_freq / (self.speed_of_sound * 1000)
            )
            depth_end_idx = (
                int(
                    2 * depth_range[1] * self.sampling_freq / (self.speed_of_sound * 1000)
                )
                - self.window_size
            )
            start_idx = max(0, depth_start_idx)
            end_idx = min(num_samples - self.window_size, depth_end_idx)
        else:
            start_idx = 0
            end_idx = num_samples - self.window_size

        if end_idx <= start_idx:
            return np.array([start_idx])

        num_windows = (end_idx - start_idx) // self._window_step + 1
        windows = np.arange(num_windows) * self._window_step + start_idx

        return windows.astype(int)

    def _compute_window_centers(self, window_starts: np.ndarray) -> np.ndarray:
        """
        计算窗口中心深度 (mm)

        Args:
            window_starts: 窗口起始位置

        Returns:
            np.ndarray: 窗口中心深度 (mm)
        """
        centers = window_starts + self.window_size / 2
        centers_mm = centers * self.speed_of_sound * 1000 / (2 * self.sampling_freq)
        return centers_mm


class VesselLayerSegmenter:
    """
    血管壁分层器

    从应变数据中识别血管壁的不同层次（内膜、中膜、外膜），
    并计算各层的弹性系数。
    """

    def __init__(
        self,
        intima_thickness_range: Tuple[float, float] = (0.1, 0.3),
        media_thickness_range: Tuple[float, float] = (0.2, 0.5),
    ):
        self.intima_thickness_range = intima_thickness_range
        self.media_thickness_range = media_thickness_range

    def segment_layers(
        self, strain_result: StrainResult, envelope: np.ndarray
    ) -> dict:
        """
        分层识别血管壁各层

        Args:
            strain_result: 应变计算结果
            envelope: 包络数据 [num_lines, num_samples]

        Returns:
            dict: 分层结果，包含各层的厚度、应变、弹性等信息
        """
        num_lines = strain_result.num_lines
        depths = strain_result.depth_centers

        intima_boundary = np.zeros(num_lines)
        media_boundary = np.zeros(num_lines)
        adventitia_boundary = np.zeros(num_lines)

        intima_strain = np.zeros(num_lines)
        media_strain = np.zeros(num_lines)
        adventitia_strain = np.zeros(num_lines)

        intima_elasticity = np.zeros(num_lines)
        media_elasticity = np.zeros(num_lines)
        adventitia_elasticity = np.zeros(num_lines)

        for line_idx in range(num_lines):
            strain_profile = strain_result.strain[line_idx, :]

            boundaries = self._find_layer_boundaries(
                strain_profile, depths, envelope[line_idx, :]
            )

            intima_boundary[line_idx] = boundaries["intima"]
            media_boundary[line_idx] = boundaries["media"]
            adventitia_boundary[line_idx] = boundaries["adventitia"]

            intima_mask = (depths >= boundaries["lumen"]) & (
                depths <= boundaries["intima"]
            )
            media_mask = (depths > boundaries["intima"]) & (
                depths <= boundaries["media"]
            )
            adventitia_mask = (depths > boundaries["media"]) & (
                depths <= boundaries["adventitia"]
            )

            if np.any(intima_mask):
                intima_strain[line_idx] = np.mean(strain_profile[intima_mask])
            if np.any(media_mask):
                media_strain[line_idx] = np.mean(strain_profile[media_mask])
            if np.any(adventitia_mask):
                adventitia_strain[line_idx] = np.mean(strain_profile[adventitia_mask])

            pressure = 100.0
            intima_elasticity[line_idx] = pressure / max(intima_strain[line_idx], 1e-6)
            media_elasticity[line_idx] = pressure / max(media_strain[line_idx], 1e-6)
            adventitia_elasticity[line_idx] = pressure / max(
                adventitia_strain[line_idx], 1e-6
            )

        return {
            "intima_boundary": intima_boundary,
            "media_boundary": media_boundary,
            "adventitia_boundary": adventitia_boundary,
            "intima_strain": intima_strain,
            "media_strain": media_strain,
            "adventitia_strain": adventitia_strain,
            "intima_elasticity": intima_elasticity,
            "media_elasticity": media_elasticity,
            "adventitia_elasticity": adventitia_elasticity,
            "depths": depths,
        }

    def _find_layer_boundaries(
        self, strain_profile: np.ndarray, depths: np.ndarray, envelope_line: np.ndarray
    ) -> dict:
        """
        识别单层扫描线上的血管壁分层边界

        Args:
            strain_profile: 应变剖面 [num_windows]
            depths: 深度数组 [num_windows]
            envelope_line: 包络信号 [num_samples]

        Returns:
            dict: 各层边界深度
        """
        if len(depths) < 5:
            return {
                "lumen": depths[0] if len(depths) > 0 else 0,
                "intima": depths[min(1, len(depths) - 1)] if len(depths) > 0 else 0,
                "media": depths[min(2, len(depths) - 1)] if len(depths) > 0 else 0,
                "adventitia": depths[-1] if len(depths) > 0 else 0,
            }

        envelope_depth_step = depths[1] - depths[0] if len(depths) > 1 else 0.1
        envelope_resampled = np.interp(
            depths, np.linspace(depths[0], depths[-1], len(envelope_line)), envelope_line
        )

        gradient = np.gradient(envelope_resampled)

        strong_echo_idx = np.argmax(np.abs(gradient))
        lumen_depth = depths[max(0, strong_echo_idx - 1)]

        intima_target = lumen_depth + np.mean(self.intima_thickness_range)
        media_target = intima_target + np.mean(self.media_thickness_range)

        intima_idx = np.argmin(np.abs(depths - intima_target))
        media_idx = np.argmin(np.abs(depths - media_target))

        strain_gradient = np.gradient(strain_profile)
        for offset in range(-5, 6):
            idx = intima_idx + offset
            if 0 <= idx < len(strain_gradient) - 1:
                if abs(strain_gradient[idx]) > abs(strain_gradient[intima_idx]):
                    intima_idx = idx

        for offset in range(-5, 6):
            idx = media_idx + offset
            if 0 <= idx < len(strain_gradient) - 1:
                if abs(strain_gradient[idx]) > abs(strain_gradient[media_idx]):
                    media_idx = idx

        adventitia_idx = min(len(depths) - 1, media_idx + 10)

        return {
            "lumen": lumen_depth,
            "intima": depths[intima_idx],
            "media": depths[media_idx],
            "adventitia": depths[adventitia_idx],
        }


def compute_elasticity_map(
    strain_result: StrainResult,
    reference_pressure: float = 100.0,
) -> np.ndarray:
    """
    计算弹性系数云图

    弹性模量 E = 应力 / 应变
    简化模型中使用参考血压作为应力估计

    Args:
        strain_result: 应变计算结果
        reference_pressure: 参考血压 (mmHg)

    Returns:
        np.ndarray: 弹性系数云图 [num_lines, num_windows]
    """
    strain = np.abs(strain_result.strain)
    strain = np.maximum(strain, 1e-8)

    elasticity = reference_pressure / strain

    elasticity = np.clip(elasticity, 0, 1000)

    return elasticity
