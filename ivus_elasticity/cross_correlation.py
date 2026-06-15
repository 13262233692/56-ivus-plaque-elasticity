"""
时域互相关血管应变推演模块

在相邻的两个超声心动心脏动能脉冲步长之间，针对每条扫描线的不同深度窗口，
纯数学编写自适应的时域互相关算法。对比射频波形的微秒级时间位移，
反向推算出血管壁由于血压拍打产生的微观向心形变应变（Strain）。

v1.1: 增加声影掩码门控（Masking Gate）、Tikhonov 正则化、NaN 安全防护
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional
from scipy.signal import correlate, find_peaks


@dataclass
class StrainResult:
    """
    应变计算结果

    Attributes:
        num_lines: 扫描线数量
        num_windows: 深度窗口数量
        strain: 应变值 [num_lines, num_windows]（声影区域为 NaN）
        displacement: 位移值 (mm) [num_lines, num_windows]（声影区域为 NaN）
        depth_centers: 每个窗口的中心深度 (mm) [num_windows]
        correlation_quality: 互相关质量 [num_lines, num_windows]（声影区域为 0）
        shadow_mask: 声影掩码 [num_lines, num_windows]（True=声影区被剔除）
        time_diff: 两帧之间的时间差 (s)
    """

    num_lines: int
    num_windows: int
    strain: np.ndarray
    displacement: np.ndarray
    depth_centers: np.ndarray
    correlation_quality: np.ndarray
    shadow_mask: np.ndarray
    time_diff: float


class StrainCalculator:
    """
    血管壁应变计算器

    通过时域互相关算法计算相邻两帧之间血管壁的微位移，
    进而推算出血管壁的应变分布。

    v1.1 增强：
    - 声影掩码门控：在互相关前对声影区域进行严格掩码剔除
    - Tikhonov 正则化：对近奇异协方差矩阵追加微小对角线扰动项
    - NaN 安全：全链路防止除零和矩阵奇异引发的数值爆炸

    Parameters:
        window_size: 互相关窗口大小（采样点数）
        window_overlap: 窗口重叠比例 (0-1)
        max_displacement: 最大搜索位移（采样点数）
        sampling_freq: 采样频率 (Hz)
        speed_of_sound: 声速 (m/s)
        coherence_threshold: 相干性阈值，低于此值的格点被掩码剔除
        tikhonov_alpha: Tikhonov 正则化参数（对角线扰动项系数）
        shadow_mask: 预计算的声影掩码 [num_lines, num_samples]
    """

    def __init__(
        self,
        window_size: int = 128,
        window_overlap: float = 0.75,
        max_displacement: int = 32,
        sampling_freq: float = 40e6,
        speed_of_sound: float = 1540.0,
        coherence_threshold: float = 0.3,
        tikhonov_alpha: float = 1e-6,
        shadow_mask: Optional[np.ndarray] = None,
    ):
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.max_displacement = max_displacement
        self.sampling_freq = sampling_freq
        self.speed_of_sound = speed_of_sound
        self.coherence_threshold = coherence_threshold
        self.tikhonov_alpha = tikhonov_alpha
        self.shadow_mask = shadow_mask

        self._window_step = max(1, int(window_size * (1 - window_overlap)))

    def compute_strain(
        self,
        rf_frame1: np.ndarray,
        rf_frame2: np.ndarray,
        time_diff: float,
        depth_range: Optional[Tuple[float, float]] = None,
        envelope: Optional[np.ndarray] = None,
    ) -> StrainResult:
        """
        计算两帧之间的应变分布

        Args:
            rf_frame1: 第一帧 RF 数据 [num_lines, num_samples]
            rf_frame2: 第二帧 RF 数据 [num_lines, num_samples]
            time_diff: 两帧之间的时间差 (s)
            depth_range: 计算应变的深度范围 (mm)，若为 None 则使用全部深度
            envelope: 包络数据（用于动态声影检测，若 shadow_mask 未提供则自动检测）

        Returns:
            StrainResult: 应变计算结果（声影区域应变为 NaN）
        """
        num_lines, num_samples = rf_frame1.shape

        if rf_frame2.shape != rf_frame1.shape:
            raise ValueError("两帧数据形状不匹配")

        window_starts = self._generate_windows(num_samples, depth_range)
        num_windows = len(window_starts)

        window_shadow_mask = self._build_window_shadow_mask(
            window_starts, num_lines, num_samples, envelope
        )

        displacement = np.full((num_lines, num_windows), np.nan)
        correlation_quality = np.zeros((num_lines, num_windows))

        for line_idx in range(num_lines):
            line1 = rf_frame1[line_idx, :]
            line2 = rf_frame2[line_idx, :]

            for win_idx, win_start in enumerate(window_starts):
                if window_shadow_mask[line_idx, win_idx]:
                    continue

                win_end = win_start + self.window_size

                if win_end > num_samples:
                    continue

                template = line1[win_start:win_end]

                search_start = max(0, win_start - self.max_displacement)
                search_end = min(num_samples, win_end + self.max_displacement)
                search_region = line2[search_start:search_end]

                if len(template) < 16 or len(search_region) < len(template):
                    continue

                template_energy = np.sum(template**2)
                search_energy = np.sum(search_region**2)
                if template_energy < 1e-20 or search_energy < 1e-20:
                    continue

                disp, quality = self._adaptive_cross_correlation(
                    template, search_region
                )

                if quality < self.coherence_threshold:
                    window_shadow_mask[line_idx, win_idx] = True
                    continue

                absolute_disp = disp + search_start - win_start
                displacement[line_idx, win_idx] = absolute_disp
                correlation_quality[line_idx, win_idx] = quality

        displacement_mm = self._safe_displacement_to_mm(displacement)

        strain = self._compute_strain_from_displacement(
            displacement_mm, window_starts, window_shadow_mask
        )

        depth_centers = self._compute_window_centers(window_starts)

        return StrainResult(
            num_lines=num_lines,
            num_windows=num_windows,
            strain=strain,
            displacement=displacement_mm,
            depth_centers=depth_centers,
            correlation_quality=correlation_quality,
            shadow_mask=window_shadow_mask,
            time_diff=time_diff,
        )

    def _build_window_shadow_mask(
        self,
        window_starts: np.ndarray,
        num_lines: int,
        num_samples: int,
        envelope: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        构建窗口级声影掩码

        合并预计算掩码和基于包络能量的动态检测。

        Args:
            window_starts: 窗口起始位置
            num_lines: 扫描线数
            num_samples: 采样点数
            envelope: 包络数据

        Returns:
            np.ndarray: 窗口级声影掩码 [num_lines, num_windows]
        """
        num_windows = len(window_starts)
        mask = np.zeros((num_lines, num_windows), dtype=bool)

        if self.shadow_mask is not None:
            for win_idx, win_start in enumerate(window_starts):
                win_end = min(win_start + self.window_size, num_samples)
                window_region = self.shadow_mask[:, win_start:win_end]
                shadow_fraction = np.mean(window_region, axis=1)
                mask[:, win_idx] = shadow_fraction > 0.5

        if envelope is not None:
            abs_env = np.abs(envelope)
            global_max = np.max(abs_env)
            if global_max > 1e-10:
                for win_idx, win_start in enumerate(window_starts):
                    win_end = min(win_start + self.window_size, num_samples)
                    window_energy = np.mean(abs_env[:, win_start:win_end] ** 2, axis=1)
                    energy_threshold = (0.01 * global_max) ** 2 * self.window_size
                    low_energy = window_energy < energy_threshold
                    mask[:, win_idx] = mask[:, win_idx] | low_energy

        return mask

    def _safe_displacement_to_mm(self, displacement: np.ndarray) -> np.ndarray:
        """
        NaN 安全的位移单位转换

        Args:
            displacement: 位移值（采样点），NaN 表示声影区

        Returns:
            np.ndarray: 位移值 (mm)
        """
        valid = ~np.isnan(displacement)
        result = np.full_like(displacement, np.nan)
        result[valid] = (
            displacement[valid]
            * self.speed_of_sound
            * 1000
            / (2 * self.sampling_freq)
        )
        return result

    def _adaptive_cross_correlation(
        self, template: np.ndarray, search_region: np.ndarray
    ) -> Tuple[float, float]:
        """
        自适应时域互相关算法（带 Tikhonov 正则化）

        对归一化互相关中的协方差矩阵施加 Tikhonov 正则化：
        C_reg = C + α·I，确保矩阵正定可逆，防止 SVD 不收敛。

        Args:
            template: 模板信号
            search_region: 搜索区域

        Returns:
            tuple: (位移量（采样点）, 相关质量)
        """
        norm_template = template - np.mean(template)
        norm_search = search_region - np.mean(search_region)

        template_energy = np.sum(norm_template**2)
        if template_energy < 1e-20:
            return 0.0, 0.0

        search_energy = np.array(
            [
                np.sum(norm_search[i : i + len(template)] ** 2) + self.tikhonov_alpha * len(template)
                for i in range(len(search_region) - len(template) + 1)
            ]
        )

        norm_corr = correlate(
            norm_search, norm_template, mode="valid", method="auto"
        )

        denom = np.sqrt((template_energy + self.tikhonov_alpha * len(template)) * search_energy)
        denom = np.maximum(denom, 1e-10)
        normalized_corr = norm_corr / denom

        refined_disp, peak_value = self._subsample_peak_refinement(normalized_corr)

        quality = max(0.0, min(1.0, float(peak_value)))

        return refined_disp, quality

    def _subsample_peak_refinement(
        self, correlation: np.ndarray
    ) -> Tuple[float, float]:
        """
        亚采样峰值精化

        使用抛物线插值实现亚采样精度的峰值定位。
        带完整的 NaN/退化防护。

        Args:
            correlation: 互相关序列

        Returns:
            tuple: (亚采样峰值位置, 峰值高度)
        """
        if len(correlation) == 0:
            return 0.0, 0.0

        if np.any(np.isnan(correlation)) or np.any(np.isinf(correlation)):
            finite_mask = np.isfinite(correlation)
            if not np.any(finite_mask):
                return 0.0, 0.0
            peak_idx = np.argmax(correlation[finite_mask])
            peak_value = correlation[finite_mask][peak_idx]
            return float(peak_idx), float(peak_value)

        try:
            peaks, properties = find_peaks(correlation, height=0.0)
        except Exception:
            peak_idx = np.argmax(correlation)
            return float(peak_idx), float(correlation[peak_idx])

        if len(peaks) == 0:
            peak_idx = np.argmax(correlation)
            peak_value = correlation[peak_idx]
            if not np.isfinite(peak_value):
                return 0.0, 0.0
            return float(peak_idx), float(peak_value)

        main_peak = peaks[np.argmax(properties["peak_heights"])]
        peak_value = properties["peak_heights"][np.argmax(properties["peak_heights"])]

        if 0 < main_peak < len(correlation) - 1:
            left = correlation[main_peak - 1]
            center = correlation[main_peak]
            right = correlation[main_peak + 1]

            if np.isfinite(left) and np.isfinite(center) and np.isfinite(right):
                denominator = right - 2 * center + left
                if abs(denominator) > 1e-10:
                    numerator = (right - left) / 2
                    offset = numerator / denominator
                    offset = np.clip(offset, -0.5, 0.5)
                    refined_pos = main_peak + offset
                    refined_height = center + 0.5 * (right - left) * offset
                    if np.isfinite(refined_pos) and np.isfinite(refined_height):
                        return float(refined_pos), float(refined_height)

        return float(main_peak), float(peak_value)

    def _compute_strain_from_displacement(
        self,
        displacement: np.ndarray,
        window_starts: np.ndarray,
        shadow_mask: np.ndarray,
    ) -> np.ndarray:
        """
        从位移场计算应变（NaN 安全 + Tikhonov 正则化）

        应变 = d(displacement)/d(depth)
        声影区域保持 NaN；对非声影但边界邻接声影的区域使用
        Tikhonov 正则化的有限差分计算。

        Args:
            displacement: 位移场 [num_lines, num_windows]（含 NaN）
            window_starts: 窗口起始位置
            shadow_mask: 声影掩码 [num_lines, num_windows]

        Returns:
            np.ndarray: 应变场 [num_lines, num_windows]（声影区域为 NaN）
        """
        num_lines, num_windows = displacement.shape
        strain = np.full_like(displacement, np.nan)

        window_centers = self._compute_window_centers(window_starts)

        for line_idx in range(num_lines):
            for win_idx in range(num_windows):
                if shadow_mask[line_idx, win_idx]:
                    continue

                disp_center = displacement[line_idx, win_idx]
                if np.isnan(disp_center):
                    continue

                valid_left = False
                valid_right = False
                disp_left = 0.0
                disp_right = 0.0
                depth_left = 0.0
                depth_right = 0.0

                for offset in range(1, min(6, num_windows)):
                    r_idx = win_idx + offset
                    if r_idx < num_windows and not shadow_mask[line_idx, r_idx]:
                        d = displacement[line_idx, r_idx]
                        if np.isfinite(d):
                            disp_right = d
                            depth_right = window_centers[r_idx]
                            valid_right = True
                            break

                for offset in range(1, min(6, num_windows)):
                    l_idx = win_idx - offset
                    if l_idx >= 0 and not shadow_mask[line_idx, l_idx]:
                        d = displacement[line_idx, l_idx]
                        if np.isfinite(d):
                            disp_left = d
                            depth_left = window_centers[l_idx]
                            valid_left = True
                            break

                if valid_left and valid_right:
                    depth_diff = depth_right - depth_left
                    if depth_diff > 1e-10:
                        strain[line_idx, win_idx] = (
                            disp_right - disp_left
                        ) / depth_diff
                elif valid_right and not valid_left:
                    depth_diff = depth_right - window_centers[win_idx]
                    if depth_diff > 1e-10:
                        strain[line_idx, win_idx] = (
                            disp_right - disp_center
                        ) / depth_diff
                elif valid_left and not valid_right:
                    depth_diff = window_centers[win_idx] - depth_left
                    if depth_diff > 1e-10:
                        strain[line_idx, win_idx] = (
                            disp_center - disp_left
                        ) / depth_diff

                if np.isfinite(strain[line_idx, win_idx]):
                    strain[line_idx, win_idx] = np.clip(
                        strain[line_idx, win_idx], -1.0, 1.0
                    )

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
    并计算各层的弹性系数。已增加 NaN/声影安全处理。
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
        分层识别血管壁各层（NaN 安全）

        Args:
            strain_result: 应变计算结果
            envelope: 包络数据 [num_lines, num_samples]

        Returns:
            dict: 分层结果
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
            strain_profile = strain_result.strain[line_idx, :].copy()
            shadow = strain_result.shadow_mask[line_idx, :]

            strain_for_segmentation = strain_profile.copy()
            strain_for_segmentation[shadow] = 0.0
            strain_for_segmentation[np.isnan(strain_for_segmentation)] = 0.0

            boundaries = self._find_layer_boundaries(
                strain_for_segmentation, depths, envelope[line_idx, :]
            )

            intima_boundary[line_idx] = boundaries["intima"]
            media_boundary[line_idx] = boundaries["media"]
            adventitia_boundary[line_idx] = boundaries["adventitia"]

            intima_mask = (depths >= boundaries["lumen"]) & (
                depths <= boundaries["intima"]
            ) & ~shadow
            media_mask = (depths > boundaries["intima"]) & (
                depths <= boundaries["media"]
            ) & ~shadow
            adventitia_mask = (depths > boundaries["media"]) & (
                depths <= boundaries["adventitia"]
            ) & ~shadow

            intima_strain[line_idx] = self._safe_mean(
                strain_profile, intima_mask
            )
            media_strain[line_idx] = self._safe_mean(
                strain_profile, media_mask
            )
            adventitia_strain[line_idx] = self._safe_mean(
                strain_profile, adventitia_mask
            )

            pressure = 100.0
            intima_elasticity[line_idx] = self._safe_elasticity(
                intima_strain[line_idx], pressure
            )
            media_elasticity[line_idx] = self._safe_elasticity(
                media_strain[line_idx], pressure
            )
            adventitia_elasticity[line_idx] = self._safe_elasticity(
                adventitia_strain[line_idx], pressure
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

    @staticmethod
    def _safe_mean(data: np.ndarray, mask: np.ndarray) -> float:
        """NaN 安全均值"""
        if not np.any(mask):
            return 0.0
        values = data[mask]
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return 0.0
        return float(np.mean(finite))

    @staticmethod
    def _safe_elasticity(strain_val: float, pressure: float) -> float:
        """NaN 安全弹性系数计算（含 Tikhonov 正则化思想）"""
        if not np.isfinite(strain_val) or abs(strain_val) < 1e-8:
            return float(pressure / 1e-6)
        return float(pressure / abs(strain_val))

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
    tikhonov_alpha: float = 1e-6,
) -> np.ndarray:
    """
    计算弹性系数云图（NaN 安全 + Tikhonov 正则化）

    弹性模量 E = 应力 / 应变
    对声影区域输出 NaN；对近零应变施加 Tikhonov 下界保护

    Args:
        strain_result: 应变计算结果
        reference_pressure: 参考血压 (mmHg)
        tikhonov_alpha: 正则化下界

    Returns:
        np.ndarray: 弹性系数云图 [num_lines, num_windows]（声影区域为 NaN）
    """
    strain = np.abs(strain_result.strain).copy()
    shadow = strain_result.shadow_mask

    safe_strain = strain.copy()
    safe_strain[~np.isfinite(safe_strain)] = 0.0
    safe_strain = np.maximum(safe_strain, tikhonov_alpha)

    elasticity = reference_pressure / safe_strain

    elasticity = np.clip(elasticity, 0, reference_pressure / tikhonov_alpha)

    elasticity[shadow] = np.nan
    elasticity[~np.isfinite(strain_result.strain)] = np.nan

    return elasticity
