"""
Hilbert 变换与 NURD 畸变校正模块

利用 Hilbert（希尔伯特）变换执行复数求模提取出幅值，
剔除由于导管自转速度不均（NURD 畸变）引入的时序伪影。
"""

import numpy as np
from scipy.signal import hilbert, medfilt
from scipy.interpolate import interp1d
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class EnvelopeData:
    """
    Hilbert 变换后的包络数据

    Attributes:
        frame_id: 帧编号
        num_lines: 扫描线数量
        num_samples: 采样点数
        envelope: 幅值包络数据 [num_lines, num_samples]
        analytic: 解析信号（复数）[num_lines, num_samples]
        instantaneous_phase: 瞬时相位 [num_lines, num_samples]
        instantaneous_freq: 瞬时频率 [num_lines, num_samples]
    """

    frame_id: int
    num_lines: int
    num_samples: int
    envelope: np.ndarray
    analytic: np.ndarray
    instantaneous_phase: np.ndarray
    instantaneous_freq: np.ndarray


class HilbertProcessor:
    """
    Hilbert 变换器

    对 RF 信号执行 Hilbert 变换，提取解析信号、幅值包络、
    瞬时相位和瞬时频率等特征。
    """

    def __init__(self, axis: int = -1):
        self.axis = axis

    def process(self, rf_data: np.ndarray, sampling_freq: float) -> EnvelopeData:
        """
        对 RF 数据执行 Hilbert 变换

        Args:
            rf_data: 射频数据 [num_lines, num_samples]
            sampling_freq: 采样频率 (Hz)

        Returns:
            EnvelopeData: Hilbert 变换结果
        """
        safe_data = rf_data.copy()
        safe_data[~np.isfinite(safe_data)] = 0.0

        analytic_signal = hilbert(safe_data, axis=self.axis)

        envelope = np.abs(analytic_signal)

        instantaneous_phase = np.unwrap(np.angle(analytic_signal), axis=self.axis)

        instantaneous_freq = np.diff(instantaneous_phase, axis=self.axis) / (
            2.0 * np.pi
        ) * sampling_freq
        instantaneous_freq = np.concatenate(
            [instantaneous_freq[:, 0:1], instantaneous_freq], axis=1
        )

        shadow_mask = envelope < 1e-10
        envelope[shadow_mask] = 0.0
        instantaneous_phase[shadow_mask] = 0.0
        instantaneous_freq[shadow_mask] = 0.0

        return EnvelopeData(
            frame_id=0,
            num_lines=rf_data.shape[0],
            num_samples=rf_data.shape[1],
            envelope=envelope,
            analytic=analytic_signal,
            instantaneous_phase=instantaneous_phase,
            instantaneous_freq=instantaneous_freq,
        )

    def process_frame(self, rf_slice) -> EnvelopeData:
        """
        处理 RFSlice 对象

        Args:
            rf_slice: RFSlice 对象

        Returns:
            EnvelopeData: Hilbert 变换结果
        """
        result = self.process(rf_slice.data, rf_slice.sampling_freq)
        result.frame_id = rf_slice.frame_id
        return result

    @staticmethod
    def log_compression(
        envelope: np.ndarray,
        dynamic_range: float = 60.0,
        reference: Optional[float] = None,
    ) -> np.ndarray:
        """
        对包络数据进行对数压缩

        Args:
            envelope: 幅值包络数据
            dynamic_range: 动态范围 (dB)
            reference: 参考值，若为 None 则使用最大值

        Returns:
            np.ndarray: 对数压缩后的数据 (dB)
        """
        if reference is None:
            reference = np.max(envelope)

        if reference <= 0:
            reference = 1e-10

        log_env = 20 * np.log10(np.maximum(envelope, 1e-10) / reference)
        log_env = np.maximum(log_env, -dynamic_range)

        return log_env


class NURDCorrector:
    """
    NURD (Non-Uniform Rotational Distortion) 畸变校正器

    用于校正由于 IVUS 导管自转速度不均引入的时序伪影。
    通过检测扫描线之间的相关性，估计旋转速度的变化，
    并通过插值方法将非均匀采样的扫描线重新采样为均匀角度分布。
    """

    def __init__(
        self,
        num_lines_target: int = 256,
        correlation_window: int = 64,
        smoothing_window: int = 5,
    ):
        self.num_lines_target = num_lines_target
        self.correlation_window = correlation_window
        self.smoothing_window = smoothing_window

    def correct(
        self, envelope_data: EnvelopeData, method: str = "phase_correlation"
    ) -> EnvelopeData:
        """
        执行 NURD 校正

        Args:
            envelope_data: 输入的包络数据
            method: 校正方法
                - 'phase_correlation': 基于相位相关的旋转估计
                - 'envelope_correlation': 基于包络相关的旋转估计
                - 'adaptive_smoothing': 自适应平滑校正

        Returns:
            EnvelopeData: 校正后的包络数据
        """
        if method == "phase_correlation":
            return self._phase_correlation_correct(envelope_data)
        elif method == "envelope_correlation":
            return self._envelope_correlation_correct(envelope_data)
        elif method == "adaptive_smoothing":
            return self._adaptive_smoothing_correct(envelope_data)
        else:
            raise ValueError(f"未知的校正方法: {method}")

    def _phase_correlation_correct(
        self, envelope_data: EnvelopeData
    ) -> EnvelopeData:
        """
        基于相位相关的 NURD 校正

        通过相邻扫描线之间的相位相关估计旋转位移，
        然后通过插值重建均匀角度分布的扫描线。
        """
        num_lines = envelope_data.num_lines
        analytic = envelope_data.analytic

        angular_offsets = np.zeros(num_lines)

        for i in range(1, num_lines):
            prev_line = analytic[i - 1, : self.correlation_window]
            curr_line = analytic[i, : self.correlation_window]

            correlation = np.correlate(
                np.abs(prev_line), np.abs(curr_line), mode="full"
            )
            max_idx = np.argmax(correlation)
            offset = max_idx - len(prev_line) + 1

            angular_offsets[i] = offset * (2 * np.pi / num_lines)

        angular_positions = np.cumsum(angular_offsets)

        angular_positions = angular_positions - angular_positions[0]
        total_angle = angular_positions[-1]
        if total_angle > 0:
            angular_positions = angular_positions * (2 * np.pi / total_angle)
        else:
            angular_positions = np.linspace(0, 2 * np.pi, num_lines, endpoint=False)

        if self.smoothing_window > 1:
            angular_positions = self._smooth_1d(
                angular_positions, self.smoothing_window
            )

        target_angles = np.linspace(0, 2 * np.pi, self.num_lines_target, endpoint=False)

        corrected_envelope = self._interpolate_circular(
            envelope_data.envelope, angular_positions, target_angles
        )
        corrected_phase = self._interpolate_circular(
            envelope_data.instantaneous_phase, angular_positions, target_angles
        )
        corrected_freq = self._interpolate_circular(
            envelope_data.instantaneous_freq, angular_positions, target_angles
        )
        corrected_analytic = corrected_envelope * np.exp(1j * corrected_phase)

        return EnvelopeData(
            frame_id=envelope_data.frame_id,
            num_lines=self.num_lines_target,
            num_samples=envelope_data.num_samples,
            envelope=corrected_envelope,
            analytic=corrected_analytic,
            instantaneous_phase=corrected_phase,
            instantaneous_freq=corrected_freq,
        )

    def _envelope_correlation_correct(
        self, envelope_data: EnvelopeData
    ) -> EnvelopeData:
        """
        基于包络相关的 NURD 校正
        """
        num_lines = envelope_data.num_lines
        envelope = envelope_data.envelope

        similarity_matrix = np.zeros((num_lines, num_lines))

        for i in range(num_lines):
            for j in range(num_lines):
                seg_i = envelope[i, : self.correlation_window]
                seg_j = envelope[j, : self.correlation_window]
                if np.std(seg_i) < 1e-15 or np.std(seg_j) < 1e-15:
                    similarity_matrix[i, j] = 0.0
                else:
                    similarity = np.corrcoef(seg_i, seg_j)[0, 1]
                    similarity_matrix[i, j] = 0.0 if not np.isfinite(similarity) else similarity

        angular_positions = np.zeros(num_lines)
        current_angle = 0.0
        visited = [0]
        unvisited = list(range(1, num_lines))

        while unvisited:
            last_idx = visited[-1]
            best_next = None
            best_sim = -1

            for idx in unvisited:
                if similarity_matrix[last_idx, idx] > best_sim:
                    best_sim = similarity_matrix[last_idx, idx]
                    best_next = idx

            expected_angle = 2 * np.pi * len(visited) / num_lines
            angle_diff = expected_angle - current_angle
            current_angle += angle_diff * 0.8
            angular_positions[best_next] = current_angle

            visited.append(best_next)
            unvisited.remove(best_next)

        angular_positions = np.sort(angular_positions)
        target_angles = np.linspace(0, 2 * np.pi, self.num_lines_target, endpoint=False)

        corrected_envelope = self._interpolate_circular(
            envelope, angular_positions, target_angles
        )
        corrected_phase = self._interpolate_circular(
            envelope_data.instantaneous_phase, angular_positions, target_angles
        )
        corrected_freq = self._interpolate_circular(
            envelope_data.instantaneous_freq, angular_positions, target_angles
        )
        corrected_analytic = corrected_envelope * np.exp(1j * corrected_phase)

        return EnvelopeData(
            frame_id=envelope_data.frame_id,
            num_lines=self.num_lines_target,
            num_samples=envelope_data.num_samples,
            envelope=corrected_envelope,
            analytic=corrected_analytic,
            instantaneous_phase=corrected_phase,
            instantaneous_freq=corrected_freq,
        )

    def _adaptive_smoothing_correct(
        self, envelope_data: EnvelopeData
    ) -> EnvelopeData:
        """
        自适应平滑 NURD 校正

        对包络数据进行角度方向的自适应平滑，
        减轻非均匀旋转带来的伪影。
        """
        envelope = envelope_data.envelope
        num_lines = envelope.shape[0]

        smoothed_envelope = np.zeros_like(envelope)
        for i in range(num_lines):
            window_size = self._adaptive_window_size(envelope, i)
            start = max(0, i - window_size // 2)
            end = min(num_lines, i + window_size // 2 + 1)
            smoothed_envelope[i, :] = np.mean(envelope[start:end, :], axis=0)

        corrected_analytic = (
            smoothed_envelope * np.exp(1j * envelope_data.instantaneous_phase)
        )

        return EnvelopeData(
            frame_id=envelope_data.frame_id,
            num_lines=num_lines,
            num_samples=envelope_data.num_samples,
            envelope=smoothed_envelope,
            analytic=corrected_analytic,
            instantaneous_phase=envelope_data.instantaneous_phase,
            instantaneous_freq=envelope_data.instantaneous_freq,
        )

    def _adaptive_window_size(self, envelope: np.ndarray, line_idx: int) -> int:
        """
        计算自适应窗口大小

        根据局部特征的变化程度调整窗口大小。
        """
        num_lines = envelope.shape[0]
        local_std = 0

        for d in range(1, min(5, line_idx, num_lines - line_idx - 1) + 1):
            diff = np.abs(
                envelope[line_idx + d, : self.correlation_window]
                - envelope[line_idx - d, : self.correlation_window]
            )
            local_std += np.mean(diff)

        base_window = self.smoothing_window
        if local_std < 0.01:
            return min(base_window * 3, 15)
        elif local_std < 0.05:
            return base_window * 2
        else:
            return base_window

    @staticmethod
    def _smooth_1d(data: np.ndarray, window_size: int) -> np.ndarray:
        """
        一维数据平滑
        """
        if window_size <= 1:
            return data

        kernel = np.ones(window_size) / window_size
        return np.convolve(data, kernel, mode="same")

    @staticmethod
    def _interpolate_circular(
        data: np.ndarray, source_angles: np.ndarray, target_angles: np.ndarray
    ) -> np.ndarray:
        """
        圆形插值

        Args:
            data: 原始数据 [num_lines, num_samples]
            source_angles: 原始角度 [num_lines]
            target_angles: 目标角度 [num_lines_target]

        Returns:
            np.ndarray: 插值后的数据 [num_lines_target, num_samples]
        """
        num_samples = data.shape[1]
        num_target = len(target_angles)

        source_angles_sorted = np.sort(source_angles)
        sort_indices = np.argsort(source_angles)
        data_sorted = data[sort_indices, :]

        extended_angles = np.concatenate([
            source_angles_sorted - 4 * np.pi,
            source_angles_sorted - 2 * np.pi,
            source_angles_sorted,
            source_angles_sorted + 2 * np.pi,
        ])
        extended_data = np.concatenate([
            data_sorted,
            data_sorted,
            data_sorted,
            data_sorted,
        ], axis=0)

        target_clipped = np.clip(
            target_angles,
            extended_angles[0] + 1e-10,
            extended_angles[-1] - 1e-10,
        )

        interpolated = np.zeros((num_target, num_samples))
        for i in range(num_samples):
            f = interp1d(extended_angles, extended_data[:, i], kind="linear")
            interpolated[:, i] = f(target_clipped)

        return interpolated


def detect_nurd_artifact(envelope: np.ndarray) -> Tuple[bool, float]:
    """
    检测 NURD 伪影

    Args:
        envelope: 包络数据 [num_lines, num_samples]

    Returns:
        tuple: (是否存在 NURD 伪影, 伪影程度评分)
    """
    num_lines = envelope.shape[0]

    angular_variation = np.zeros(num_lines)
    for i in range(num_lines):
        prev_idx = (i - 1) % num_lines
        next_idx = (i + 1) % num_lines
        angular_variation[i] = np.mean(
            np.abs(envelope[i, :] - (envelope[prev_idx, :] + envelope[next_idx, :]) / 2)
        )

    variation_std = np.std(angular_variation)
    variation_mean = np.mean(angular_variation)

    if variation_mean > 0:
        nurd_score = variation_std / variation_mean
    else:
        nurd_score = 0.0

    is_nurd = nurd_score > 0.3

    return is_nurd, nurd_score
