"""
IVUS 斑块弹性分析 - 主程序入口

整合 RF 信号加载、Hilbert 变换、NURD 校正、时域互相关应变计算
和 Plotly 极坐标可视化的完整分析流程。
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ivus_elasticity.rf_signal import (
    IVUSSignalLoader,
    generate_synthetic_rf_data,
)
from ivus_elasticity.hilbert_transform import (
    HilbertProcessor,
    NURDCorrector,
    detect_nurd_artifact,
)
from ivus_elasticity.cross_correlation import (
    StrainCalculator,
    VesselLayerSegmenter,
    compute_elasticity_map,
)
from ivus_elasticity.polar_visualization import (
    PolarElasticityVisualizer,
    VisualizationConfig,
)


def run_synthetic_demo(output_dir: str = "output"):
    """
    运行合成数据演示

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("IVUS 斑块弹性分析系统 - 合成数据演示")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    print("\n[1/6] 生成合成 RF 数据...")
    num_frames = 5
    num_lines = 256
    num_samples = 2048
    sampling_freq = 40e6

    rf_frames = generate_synthetic_rf_data(
        num_frames=num_frames,
        num_lines=num_lines,
        num_samples=num_samples,
        sampling_freq=sampling_freq,
        vessel_depths=(1.5, 2.5),
        add_noise=True,
        cardiac_amplitude=0.1,
        seed=42,
    )
    print(f"  生成 {num_frames} 帧数据")
    print(f"  每帧 {num_lines} 条扫描线 × {num_samples} 采样点")
    print(f"  采样频率: {sampling_freq/1e6:.1f} MHz")

    print("\n[2/6] Hilbert 变换提取包络...")
    hilbert_processor = HilbertProcessor()
    envelope_frames = []
    for i, rf_frame in enumerate(rf_frames):
        envelope = hilbert_processor.process_frame(rf_frame)
        envelope_frames.append(envelope)
        print(f"  帧 {i}: 完成 Hilbert 变换")

    is_nurd, nurd_score = detect_nurd_artifact(envelope_frames[0].envelope)
    print(f"  NURD 检测: {'存在' if is_nurd else '无明显'} (评分: {nurd_score:.3f})")

    print("\n[3/6] NURD 畸变校正...")
    nurd_corrector = NURDCorrector(
        num_lines_target=num_lines,
        correlation_window=128,
        smoothing_window=3,
    )
    corrected_frames = []
    for i, envelope in enumerate(envelope_frames):
        corrected = nurd_corrector.correct(envelope, method="phase_correlation")
        corrected_frames.append(corrected)
        print(f"  帧 {i}: NURD 校正完成")

    print("\n[4/6] 时域互相关应变计算...")
    strain_calculator = StrainCalculator(
        window_size=64,
        window_overlap=0.75,
        max_displacement=40,
        sampling_freq=sampling_freq,
        speed_of_sound=1540.0,
    )

    strain_results = []
    for i in range(len(rf_frames) - 1):
        time_diff = rf_frames[i + 1].timestamp - rf_frames[i].timestamp
        strain_result = strain_calculator.compute_strain(
            rf_frames[i].data,
            rf_frames[i + 1].data,
            time_diff=time_diff,
            depth_range=(0.8, 4.0),
        )
        strain_results.append(strain_result)
        print(f"  帧 {i} → 帧 {i+1}: 窗口数={strain_result.num_windows}, 平均应变 = {np.mean(strain_result.strain):.6f}")

    print("\n[5/6] 血管壁分层与弹性系数计算...")
    segmenter = VesselLayerSegmenter()

    if strain_results:
        layer_data = segmenter.segment_layers(
            strain_results[0],
            envelope_frames[0].envelope,
        )
        print(f"  内膜平均厚度: {np.mean(layer_data['intima_boundary']) - 1.5:.3f} mm")
        print(f"  中膜平均厚度: {np.mean(layer_data['media_boundary']) - np.mean(layer_data['intima_boundary']):.3f} mm")

        elasticity_map = compute_elasticity_map(strain_results[0])
        print(f"  平均弹性系数: {np.mean(elasticity_map):.2f} kPa")
    else:
        layer_data = None
        elasticity_map = None

    print("\n[6/6] 生成可视化图表...")
    viz_config = VisualizationConfig(
        title="IVUS 血管壁弹性分析",
        color_scale_strain="RdBu_r",
        color_scale_elasticity="Viridis",
        color_scale_ivus="gray",
        min_radius=0.5,
        max_radius=4.0,
        show_layers=True,
        polar_resolution=400,
        strain_range=(-0.05, 0.05),
        elasticity_range=(0, 200),
    )
    visualizer = PolarElasticityVisualizer(viz_config)

    ivus_fig = visualizer.create_envelope_polar_chart(
        envelope_frames[0].envelope,
        sampling_freq,
        title="IVUS 血管横截面图像",
    )
    ivus_path = os.path.join(output_dir, "ivus_polar_image.html")
    visualizer.save_figure(ivus_fig, ivus_path, format="html")
    print(f"  IVUS 极坐标图像: {ivus_path}")

    ivus_unrolled_fig = visualizer.create_envelope_unrolled_chart(
        envelope_frames[0].envelope,
        sampling_freq,
        title="IVUS 血管横截面图像 (展开图)",
    )
    ivus_unrolled_path = os.path.join(output_dir, "ivus_unrolled_image.html")
    visualizer.save_figure(ivus_unrolled_fig, ivus_unrolled_path, format="html")
    print(f"  IVUS 展开图像: {ivus_unrolled_path}")

    if strain_results:
        strain_fig = visualizer.create_strain_polar_chart(
            strain_results[0],
            layer_data=layer_data,
            title="血管壁应变分布",
        )
        strain_path = os.path.join(output_dir, "strain_distribution.html")
        visualizer.save_figure(strain_fig, strain_path, format="html")
        print(f"  应变分布图: {strain_path}")

        if elasticity_map is not None:
            elastic_fig = visualizer.create_elasticity_polar_chart(
                elasticity_map,
                strain_results[0].depth_centers,
                strain_results[0].num_lines,
                layer_data=layer_data,
                title="血管壁弹性系数分布",
            )
            elastic_path = os.path.join(output_dir, "elasticity_distribution.html")
            visualizer.save_figure(elastic_fig, elastic_path, format="html")
            print(f"  弹性分布图: {elastic_path}")

        ts_fig = visualizer.create_strain_time_series(
            strain_results,
            angles_of_interest=[0, 90, 180, 270],
        )
        ts_path = os.path.join(output_dir, "strain_timeseries.html")
        visualizer.save_figure(ts_fig, ts_path, format="html")
        print(f"  应变时间序列: {ts_path}")

        if elasticity_map is not None:
            multi_fig = visualizer.create_multi_panel_figure(
                strain_results[0],
                envelope_frames[0].envelope,
                sampling_freq,
                elasticity_map=elasticity_map,
                layer_data=layer_data,
            )
            multi_path = os.path.join(output_dir, "multi_panel_view.html")
            visualizer.save_figure(multi_fig, multi_path, format="html")
            print(f"  多面板视图: {multi_path}")

    print("\n" + "=" * 60)
    print("演示完成！输出目录:", os.path.abspath(output_dir))
    print("=" * 60)


def run_file_analysis(
    rf_filepath: str,
    output_dir: str = "output",
    num_lines: int = 256,
    num_samples: int = 10240,
    sampling_freq: float = 40e6,
):
    """
    从二进制文件运行分析

    Args:
        rf_filepath: RF 数据文件路径
        output_dir: 输出目录
        num_lines: 每帧扫描线数
        num_samples: 每条扫描线采样点数
        sampling_freq: 采样频率
    """
    print("=" * 60)
    print("IVUS 斑块弹性分析系统 - 文件分析")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n输入文件: {rf_filepath}")
    if not os.path.exists(rf_filepath):
        print("错误: 文件不存在")
        return

    loader = IVUSSignalLoader(
        num_lines=num_lines,
        num_samples=num_samples,
        sampling_freq=sampling_freq,
        dtype="int16",
    )

    total_frames = loader.estimate_frame_count(rf_filepath)
    print(f"估算帧数: {total_frames}")

    print("\n[1/5] 加载 RF 数据...")
    rf_frames = []
    for i, frame in enumerate(loader.load_from_file(rf_filepath)):
        rf_frames.append(frame)
        if i >= 9:
            break
    print(f"  已加载 {len(rf_frames)} 帧")

    print("\n[2/5] Hilbert 变换...")
    hilbert_processor = HilbertProcessor()
    envelope_frames = [hilbert_processor.process_frame(f) for f in rf_frames]
    print("  完成")

    print("\n[3/5] NURD 校正...")
    nurd_corrector = NURDCorrector(
        num_lines_target=num_lines,
        correlation_window=64,
        smoothing_window=3,
    )
    corrected_frames = [nurd_corrector.correct(e) for e in envelope_frames]
    print("  完成")

    print("\n[4/5] 应变计算...")
    strain_calculator = StrainCalculator(
        window_size=256,
        window_overlap=0.75,
        max_displacement=64,
        sampling_freq=sampling_freq,
    )

    strain_results = []
    for i in range(len(rf_frames) - 1):
        time_diff = rf_frames[i + 1].timestamp - rf_frames[i].timestamp
        result = strain_calculator.compute_strain(
            rf_frames[i].data,
            rf_frames[i + 1].data,
            time_diff=time_diff,
        )
        strain_results.append(result)
        print(f"  帧对 {i}: 平均应变 = {np.mean(result.strain):.6f}")

    print("\n[5/5] 可视化...")
    viz_config = VisualizationConfig(
        title="IVUS 斑块弹性分析",
        color_scale="RdBu_r",
    )
    visualizer = PolarElasticityVisualizer(viz_config)

    if strain_results:
        strain_fig = visualizer.create_strain_polar_chart(
            strain_results[0],
            title="应变分布",
        )
        strain_path = os.path.join(output_dir, "strain_analysis.html")
        visualizer.save_figure(strain_fig, strain_path)
        print(f"  输出: {strain_path}")

    print("\n分析完成！")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description="IVUS 斑块弹性分析系统"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="demo",
        choices=["demo", "file"],
        help="运行模式: demo(合成数据演示) 或 file(文件分析)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="RF 数据文件路径 (file 模式)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="输出目录",
    )
    parser.add_argument(
        "--num-lines",
        type=int,
        default=256,
        help="每帧扫描线数量",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2048,
        help="每条扫描线采样点数",
    )
    parser.add_argument(
        "--sampling-freq",
        type=float,
        default=40e6,
        help="采样频率 (Hz)",
    )

    args = parser.parse_args()

    if args.mode == "demo":
        run_synthetic_demo(args.output)
    elif args.mode == "file":
        if not args.input:
            print("错误: file 模式需要指定 --input 参数")
            sys.exit(1)
        run_file_analysis(
            args.input,
            args.output,
            num_lines=args.num_lines,
            num_samples=args.num_samples,
            sampling_freq=args.sampling_freq,
        )


if __name__ == "__main__":
    main()
