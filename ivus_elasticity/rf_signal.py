"""
RF 信号加载与流式处理模块

负责流式加载 IVUS 导管回传的原始未检波高频射频二进制数据。
单个切片包含 256 条高密扫描线，每线包含上万个高采样点。
"""

import struct
import numpy as np
from dataclasses import dataclass, field
from typing import Generator, Optional, Tuple


@dataclass
class RFSlice:
    """
    单帧 IVUS 射频切片数据结构

    Attributes:
        frame_id: 帧编号
        num_lines: 扫描线数量（默认 256）
        num_samples: 每条扫描线的采样点数
        sampling_freq: 采样频率 (Hz)
        data: 二维射频数据数组 [num_lines, num_samples]
        timestamp: 时间戳 (s)
        ecg_trigger: ECG 触发标记
    """

    frame_id: int
    num_lines: int
    num_samples: int
    sampling_freq: float
    data: np.ndarray
    timestamp: float = 0.0
    ecg_trigger: bool = False

    def __post_init__(self):
        if self.data.shape != (self.num_lines, self.num_samples):
            raise ValueError(
                f"数据形状不匹配: 期望 ({self.num_lines}, {self.num_samples}), "
                f"实际 {self.data.shape}"
            )

    @property
    def depth_axis(self) -> np.ndarray:
        """获取深度轴（单位：mm）"""
        speed_of_sound = 1540.0
        depth_m = np.arange(self.num_samples) * speed_of_sound / (2 * self.sampling_freq)
        return depth_m * 1000


class IVUSSignalLoader:
    """
    IVUS 射频信号流式加载器

    支持从二进制文件流式加载高带宽 RF 数据，避免一次性加载全部数据到内存。

    Parameters:
        num_lines: 每帧扫描线数量
        num_samples: 每条扫描线采样点数
        sampling_freq: 采样频率 (Hz)
        dtype: 数据类型，默认为 'int16'（16位采样）
    """

    _DTYPE_MAP = {
        "int8": (1, "b"),
        "uint8": (1, "B"),
        "int16": (2, "h"),
        "uint16": (2, "H"),
        "int32": (4, "i"),
        "float32": (4, "f"),
    }

    def __init__(
        self,
        num_lines: int = 256,
        num_samples: int = 10240,
        sampling_freq: float = 40e6,
        dtype: str = "int16",
    ):
        self.num_lines = num_lines
        self.num_samples = num_samples
        self.sampling_freq = sampling_freq
        self.dtype = dtype

        if dtype not in self._DTYPE_MAP:
            raise ValueError(f"不支持的数据类型: {dtype}")

        self._bytes_per_sample, self._struct_fmt = self._DTYPE_MAP[dtype]
        self._bytes_per_line = self._bytes_per_sample * num_samples
        self._bytes_per_frame = self._bytes_per_line * num_lines

    def load_from_file(self, filepath: str) -> Generator[RFSlice, None, None]:
        """
        从二进制文件流式加载 RF 数据

        Args:
            filepath: 二进制文件路径

        Yields:
            RFSlice: 逐帧产生的射频切片
        """
        frame_id = 0
        with open(filepath, "rb") as f:
            while True:
                raw_data = f.read(self._bytes_per_frame)
                if len(raw_data) < self._bytes_per_frame:
                    break

                data = self._unpack_frame(raw_data)
                yield RFSlice(
                    frame_id=frame_id,
                    num_lines=self.num_lines,
                    num_samples=self.num_samples,
                    sampling_freq=self.sampling_freq,
                    data=data,
                    timestamp=frame_id / 30.0,
                )
                frame_id += 1

    def load_single_frame(self, filepath: str, frame_index: int) -> Optional[RFSlice]:
        """
        加载指定帧的 RF 数据

        Args:
            filepath: 二进制文件路径
            frame_index: 帧索引

        Returns:
            RFSlice: 指定帧的射频切片，若超出范围则返回 None
        """
        offset = frame_index * self._bytes_per_frame
        try:
            with open(filepath, "rb") as f:
                f.seek(offset)
                raw_data = f.read(self._bytes_per_frame)
                if len(raw_data) < self._bytes_per_frame:
                    return None

                data = self._unpack_frame(raw_data)
                return RFSlice(
                    frame_id=frame_index,
                    num_lines=self.num_lines,
                    num_samples=self.num_samples,
                    sampling_freq=self.sampling_freq,
                    data=data,
                    timestamp=frame_index / 30.0,
                )
        except IOError:
            return None

    def _unpack_frame(self, raw_bytes: bytes) -> np.ndarray:
        """
        将原始字节数据解包为二维 numpy 数组

        Args:
            raw_bytes: 原始字节数据

        Returns:
            np.ndarray: 二维数据 [num_lines, num_samples]
        """
        if self.dtype in ("int16", "uint16", "int32", "float32"):
            np_dtype = np.dtype(self.dtype)
            data = np.frombuffer(raw_bytes, dtype=np_dtype)
        else:
            fmt = f"<{self.num_lines * self.num_samples}{self._struct_fmt}"
            data = np.array(struct.unpack(fmt, raw_bytes))

        return data.reshape(self.num_lines, self.num_samples).astype(np.float64)

    def estimate_frame_count(self, filepath: str) -> int:
        """
        估算文件中的帧数

        Args:
            filepath: 文件路径

        Returns:
            int: 估算的帧数
        """
        import os

        file_size = os.path.getsize(filepath)
        return file_size // self._bytes_per_frame


def generate_synthetic_rf_data(
    num_frames: int = 10,
    num_lines: int = 256,
    num_samples: int = 2048,
    sampling_freq: float = 40e6,
    vessel_depths: Tuple[float, float] = (1.5, 2.5),
    add_noise: bool = True,
    cardiac_amplitude: float = 0.05,
    seed: int = 42,
) -> list:
    """
    生成合成的 IVUS RF 数据用于测试

    Args:
        num_frames: 生成的帧数
        num_lines: 每帧扫描线数
        num_samples: 每条扫描线采样点数
        sampling_freq: 采样频率
        vessel_depths: 血管壁深度范围 (mm)
        add_noise: 是否添加噪声
        cardiac_amplitude: 心动周期位移幅度 (mm)
        seed: 随机种子

    Returns:
        list: RFSlice 对象列表
    """
    rng = np.random.RandomState(seed)
    speed_of_sound = 1540.0
    depth = np.arange(num_samples) * speed_of_sound / (2 * sampling_freq)

    frames = []
    center_freq = 20e6
    bandwidth = 0.5
    pulse_length = max(8, int(sampling_freq / (center_freq * bandwidth)))

    for frame_id in range(num_frames):
        data = np.zeros((num_lines, num_samples), dtype=np.float64)

        cardiac_phase = 2 * np.pi * frame_id / max(num_frames - 1, 1)
        radial_displacement = cardiac_amplitude * (1 - np.cos(cardiac_phase)) / 2

        for line_idx in range(num_lines):
            angle = 2 * np.pi * line_idx / num_lines

            vessel_radius_inner = (
                vessel_depths[0]
                + 0.05 * np.sin(2 * angle)
                + radial_displacement
            )
            vessel_radius_outer = (
                vessel_depths[1]
                + 0.08 * np.cos(3 * angle)
                + radial_displacement * 0.8
            )

            pulse_inner = _generate_gaussian_pulse(
                pulse_length, center_freq, sampling_freq
            )
            pulse_outer = _generate_gaussian_pulse(
                pulse_length, center_freq, sampling_freq, amplitude=0.6
            )

            idx_inner = int(
                2 * vessel_radius_inner * 1e-3 * sampling_freq / speed_of_sound
            )
            idx_outer = int(
                2 * vessel_radius_outer * 1e-3 * sampling_freq / speed_of_sound
            )

            half_pulse = pulse_length // 2
            if idx_inner - half_pulse >= 0 and idx_inner + half_pulse < num_samples:
                data[line_idx, idx_inner - half_pulse : idx_inner + half_pulse] += (
                    pulse_inner
                )
            if idx_outer - half_pulse >= 0 and idx_outer + half_pulse < num_samples:
                data[line_idx, idx_outer - half_pulse : idx_outer + half_pulse] += (
                    pulse_outer
                )

        if add_noise:
            data += rng.normal(0, 0.05, data.shape)

        frames.append(
            RFSlice(
                frame_id=frame_id,
                num_lines=num_lines,
                num_samples=num_samples,
                sampling_freq=sampling_freq,
                data=data,
                timestamp=frame_id / 30.0,
            )
        )

    return frames


def _generate_gaussian_pulse(
    length: int, center_freq: float, sampling_freq: float, amplitude: float = 1.0
) -> np.ndarray:
    """
    生成高斯包络的正弦脉冲

    Args:
        length: 脉冲长度（采样点数）
        center_freq: 中心频率 (Hz)
        sampling_freq: 采样频率 (Hz)
        amplitude: 脉冲幅度

    Returns:
        np.ndarray: 脉冲信号
    """
    t = np.arange(length) - length / 2
    t = t / sampling_freq

    sigma = length / (4 * sampling_freq)
    envelope = amplitude * np.exp(-(t**2) / (2 * sigma**2))

    carrier = np.cos(2 * np.pi * center_freq * t)

    return envelope * carrier
