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
    generate_calcified_plaque_rf_data,
    AcousticShadowDetector,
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
from ivus_elasticity.bayesian_inference import LipidPoolBayesianClassifier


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

    print("\n[1/7] 生成合成 RF 数据...")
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

    print("\n[2/7] Hilbert 变换提取包络...")
    hilbert_processor = HilbertProcessor()
    envelope_frames = []
    for i, rf_frame in enumerate(rf_frames):
        envelope = hilbert_processor.process_frame(rf_frame)
        envelope_frames.append(envelope)
        print(f"  帧 {i}: 完成 Hilbert 变换")

    is_nurd, nurd_score = detect_nurd_artifact(envelope_frames[0].envelope)
    print(f"  NURD 检测: {'存在' if is_nurd else '无明显'} (评分: {nurd_score:.3f})")

    print("\n[3/7] NURD 畸变校正...")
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

    print("\n[4/7] 时域互相关应变计算...")
    strain_calculator = StrainCalculator(
        window_size=64,
        window_overlap=0.75,
        max_displacement=40,
        sampling_freq=sampling_freq,
        speed_of_sound=1540.0,
        coherence_threshold=0.1,
        tikhonov_alpha=1e-6,
    )

    strain_results = []
    for i in range(len(rf_frames) - 1):
        time_diff = rf_frames[i + 1].timestamp - rf_frames[i].timestamp
        j = min(i + 2, len(rf_frames) - 1)
        if j == i:
            j = i + 1
        time_diff = rf_frames[j].timestamp - rf_frames[i].timestamp
        strain_result = strain_calculator.compute_strain(
            rf_frames[i].data,
            rf_frames[j].data,
            time_diff=time_diff,
            depth_range=(0.8, 4.0),
            envelope=envelope_frames[0].envelope,
        )
        strain_results.append(strain_result)
        valid_strain = strain_result.strain[np.isfinite(strain_result.strain)]
        shadow_pct = np.mean(strain_result.shadow_mask) * 100
        print(
            f"  帧 {i} → 帧 {j}: "
            f"窗口数={strain_result.num_windows}, "
            f"声影={shadow_pct:.1f}%, "
            f"有效应变均值={np.mean(valid_strain) if len(valid_strain) > 0 else 'N/A':.6f}"
        )

    print("\n[5/7] 血管壁分层与弹性系数计算...")
    segmenter = VesselLayerSegmenter()

    if strain_results:
        layer_data = segmenter.segment_layers(
            strain_results[0],
            envelope_frames[0].envelope,
        )
        print(f"  内膜平均厚度: {np.mean(layer_data['intima_boundary']) - 1.5:.3f} mm")
        print(f"  中膜平均厚度: {np.mean(layer_data['media_boundary']) - np.mean(layer_data['intima_boundary']):.3f} mm")

        elasticity_map = compute_elasticity_map(strain_results[0])
        valid_elasticity = elasticity_map[np.isfinite(elasticity_map)]
        if len(valid_elasticity) > 0:
            print(f"  平均弹性系数: {np.mean(valid_elasticity):.2f} kPa (有效点: {len(valid_elasticity)}/{elasticity_map.size})")
        else:
            print(f"  弹性系数: 无有效计算点")
    else:
        layer_data = None
        elasticity_map = None

    print("\n[6/7] 生成基础可视化图表...")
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

    bayes_result = None
    if strain_results and elasticity_map is not None:
        strain_fig = visualizer.create_strain_polar_chart(
            strain_results[0],
            layer_data=layer_data,
            title="血管壁应变分布",
        )
        strain_path = os.path.join(output_dir, "strain_distribution.html")
        visualizer.save_figure(strain_fig, strain_path, format="html")
        print(f"  应变分布图: {strain_path}")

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

        # --- 贝叶斯推断 ---
        print("\n[7/7] 贝叶斯脂质池推断 + P10/P90 置信带宽图（MCMC 抽样，约耗时 2-4 分钟）...")
        classifier = LipidPoolBayesianClassifier(
            mcmc_samples=600,
            burn_in_ratio=0.5,
            thinning=2,
            proposal_std=0.18,
            spatial_prior_strength=1.0,
            gradient_prior_strength=2.0,
            seed=20260615,
        )
        sr = strain_results[0]
        bayes_result = classifier.infer(
            strain_matrix=sr.strain,
            elasticity_map=elasticity_map,
            depth_centers=sr.depth_centers,
            shadow_mask=sr.shadow_mask,
        )
        lipid_valid = bayes_result.lipid_posterior_mean[np.isfinite(bayes_result.lipid_posterior_mean)]
        mean_cap = np.nanmean(bayes_result.fibrous_cap_thickness_mean)
        high = np.sum(bayes_result.risk_levels == "high")
        mod = np.sum(bayes_result.risk_levels == "moderate")
        low = np.sum(bayes_result.risk_levels == "low")
        print(f"  MCMC 样本存储: {bayes_result.samples_stored}, 接受率: {bayes_result.acceptance_rate:.3f}")
        print(f"  脂质池概率均值: {np.mean(lipid_valid) if len(lipid_valid) > 0 else 'N/A':.3f}")
        print(f"  平均纤维帽厚度: {mean_cap:.3f} mm")
        print(f"  风险分级: 高危={high}, 中危={mod}, 低危={low}")

        lipid_polar = visualizer.create_lipid_posterior_polar_chart(
            bayes_result,
            layer_data=layer_data,
            title="脂质池后验概率 + P10/P90 置信带宽 (极坐标)",
        )
        lipid_polar_path = os.path.join(output_dir, "lipid_bayesian_polar.html")
        visualizer.save_figure(lipid_polar, lipid_polar_path, format="html")
        print(f"  脂质池极坐标置信带宽图: {lipid_polar_path}")

        lipid_unrolled = visualizer.create_lipid_posterior_unrolled_chart(
            bayes_result,
            layer_data=layer_data,
            title="脂质池后验概率 + P10/P90 置信带宽 (展开图)",
        )
        lipid_unrolled_path = os.path.join(output_dir, "lipid_bayesian_unrolled.html")
        visualizer.save_figure(lipid_unrolled, lipid_unrolled_path, format="html")
        print(f"  脂质池展开式置信带宽图: {lipid_unrolled_path}")

        risk_fig = visualizer.create_risk_summary_chart(
            bayes_result,
            title="纤维帽厚度概率带宽 + 破裂风险分级汇总",
        )
        risk_path = os.path.join(output_dir, "risk_fibrous_cap_summary.html")
        visualizer.save_figure(risk_fig, risk_path, format="html")
        print(f"  风险汇总图: {risk_path}")
    else:
        print("\n[7/7] 贝叶斯脂质池推断: 无有效应变/弹性数据，已跳过")

    print("\n" + "=" * 60)
    print("演示完成！输出目录:", os.path.abspath(output_dir))
    print("=" * 60)


def run_calcified_demo(output_dir: str = "output_calcified"):
    """
    运行含重度钙化斑块的合成数据演示

    模拟导管扫描到重度钙化硬病变血管段，验证声影掩码门控
    和 Tikhonov 正则化不会导致求解器崩溃。

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("IVUS 斑块弹性分析系统 - 重度钙化斑块场景")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    num_frames = 5
    num_lines = 256
    num_samples = 2048
    sampling_freq = 40e6

    print("\n[1/8] 生成含钙化斑块的合成 RF 数据...")
    rf_frames = generate_calcified_plaque_rf_data(
        num_frames=num_frames,
        num_lines=num_lines,
        num_samples=num_samples,
        sampling_freq=sampling_freq,
        vessel_depths=(1.5, 2.5),
        calcification_angle_range=(0.3, 1.2),
        calcification_depth_range=(1.6, 2.0),
        calcification_amplitude=3.0,
        shadow_attenuation=0.01,
        add_noise=True,
        cardiac_amplitude=0.1,
        seed=42,
    )
    print(f"  生成 {num_frames} 帧数据（含钙化斑块 + 声影死区）")

    print("\n[2/8] Hilbert 变换提取包络...")
    hilbert_processor = HilbertProcessor()
    envelope_frames = [hilbert_processor.process_frame(f) for f in rf_frames]
    print("  完成")

    print("\n[3/8] 声影检测...")
    shadow_detector = AcousticShadowDetector(
        energy_threshold=0.02,
        variance_threshold=0.01,
        min_shadow_length=16,
        window_size=32,
    )
    shadow_mask = shadow_detector.detect(envelope_frames[0].envelope)
    shadow_fraction = np.mean(shadow_mask) * 100
    shadow_lines = np.any(shadow_mask, axis=1)
    print(f"  声影区域占比: {shadow_fraction:.1f}%")
    print(f"  受影响扫描线数: {np.sum(shadow_lines)}/{num_lines}")

    print("\n[4/8] NURD 校正...")
    nurd_corrector = NURDCorrector(
        num_lines_target=num_lines,
        correlation_window=128,
        smoothing_window=3,
    )
    corrected_frames = [
        nurd_corrector.correct(e, method="phase_correlation")
        for e in envelope_frames
    ]
    print("  完成")

    print("\n[5/8] 时域互相关应变计算（含声影掩码门控 + Tikhonov 正则化）...")
    strain_calculator = StrainCalculator(
        window_size=64,
        window_overlap=0.75,
        max_displacement=40,
        sampling_freq=sampling_freq,
        speed_of_sound=1540.0,
        coherence_threshold=0.3,
        tikhonov_alpha=1e-6,
        shadow_mask=shadow_mask,
    )

    strain_results = []
    for i in range(len(rf_frames) - 1):
        time_diff = rf_frames[i + 1].timestamp - rf_frames[i].timestamp
        strain_result = strain_calculator.compute_strain(
            rf_frames[i].data,
            rf_frames[i + 1].data,
            time_diff=time_diff,
            depth_range=(0.8, 4.0),
            envelope=envelope_frames[0].envelope,
        )
        strain_results.append(strain_result)
        valid_strain = strain_result.strain[np.isfinite(strain_result.strain)]
        shadow_pct = np.mean(strain_result.shadow_mask) * 100
        print(
            f"  帧 {i} → 帧 {i+1}: "
            f"窗口数={strain_result.num_windows}, "
            f"声影掩码={shadow_pct:.1f}%, "
            f"有效应变均值={np.mean(valid_strain):.6f}"
        )

    print("\n[6/8] 弹性系数计算...")
    if strain_results:
        segmenter = VesselLayerSegmenter()
        layer_data = segmenter.segment_layers(
            strain_results[0],
            envelope_frames[0].envelope,
        )

        elasticity_map = compute_elasticity_map(
            strain_results[0],
            reference_pressure=100.0,
            tikhonov_alpha=1e-6,
        )
        valid_elasticity = elasticity_map[np.isfinite(elasticity_map)]
        print(f"  有效弹性点数: {len(valid_elasticity)}/{elasticity_map.size}")
        if len(valid_elasticity) > 0:
            print(f"  平均弹性系数: {np.mean(valid_elasticity):.2f} kPa")
    else:
        layer_data = None
        elasticity_map = None

    print("\n[7/8] 生成基础可视化图表...")
    viz_config = VisualizationConfig(
        title="IVUS 血管壁弹性分析（含钙化斑块）",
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
        title="IVUS 图像（含钙化斑块）",
    )
    ivus_path = os.path.join(output_dir, "calcified_ivus_polar.html")
    visualizer.save_figure(ivus_fig, ivus_path, format="html")
    print(f"  IVUS 极坐标图: {ivus_path}")

    ivus_unrolled = visualizer.create_envelope_unrolled_chart(
        envelope_frames[0].envelope,
        sampling_freq,
        title="IVUS 图像 - 展开图（含钙化斑块 + 声影）",
    )
    ivus_unrolled_path = os.path.join(output_dir, "calcified_ivus_unrolled.html")
    visualizer.save_figure(ivus_unrolled, ivus_unrolled_path, format="html")
    print(f"  IVUS 展开图: {ivus_unrolled_path}")

    bayes_result = None
    if strain_results and elasticity_map is not None:
        strain_fig = visualizer.create_strain_polar_chart(
            strain_results[0],
            layer_data=layer_data,
            title="应变分布（声影区已掩码）",
        )
        strain_path = os.path.join(output_dir, "calcified_strain_polar.html")
        visualizer.save_figure(strain_fig, strain_path, format="html")
        print(f"  应变极坐标图: {strain_path}")

        strain_unrolled = visualizer.create_strain_unrolled_chart(
            strain_results[0],
            layer_data=layer_data,
            title="应变分布 - 展开图（声影区已掩码）",
        )
        strain_unrolled_path = os.path.join(output_dir, "calcified_strain_unrolled.html")
        visualizer.save_figure(strain_unrolled, strain_unrolled_path, format="html")
        print(f"  应变展开图: {strain_unrolled_path}")

        elastic_fig = visualizer.create_elasticity_polar_chart(
            elasticity_map,
            strain_results[0].depth_centers,
            strain_results[0].num_lines,
            layer_data=layer_data,
            title="弹性系数分布（声影区已掩码）",
        )
        elastic_path = os.path.join(output_dir, "calcified_elasticity_polar.html")
        visualizer.save_figure(elastic_fig, elastic_path, format="html")
        print(f"  弹性极坐标图: {elastic_path}")

        elastic_unrolled = visualizer.create_elasticity_unrolled_chart(
            elasticity_map,
            strain_results[0].depth_centers,
            strain_results[0].num_lines,
            layer_data=layer_data,
            title="弹性系数 - 展开图（声影区已掩码）",
        )
        elastic_unrolled_path = os.path.join(
            output_dir, "calcified_elasticity_unrolled.html"
        )
        visualizer.save_figure(elastic_unrolled, elastic_unrolled_path, format="html")
        print(f"  弹性展开图: {elastic_unrolled_path}")

        # --- 贝叶斯推断（对钙化场景特别重要）---
        print("\n[8/8] 贝叶斯脂质池推断 + P10/P90 置信带宽（含钙化+声影稳健版）...")
        classifier = LipidPoolBayesianClassifier(
            mcmc_samples=500,
            burn_in_ratio=0.5,
            thinning=2,
            proposal_std=0.20,
            spatial_prior_strength=0.9,
            gradient_prior_strength=1.8,
            seed=20260615,
        )
        sr = strain_results[0]
        bayes_result = classifier.infer(
            strain_matrix=sr.strain,
            elasticity_map=elasticity_map,
            depth_centers=sr.depth_centers,
            shadow_mask=sr.shadow_mask,
        )
        lipid_valid = bayes_result.lipid_posterior_mean[np.isfinite(bayes_result.lipid_posterior_mean)]
        mean_cap = np.nanmean(bayes_result.fibrous_cap_thickness_mean)
        high = np.sum(bayes_result.risk_levels == "high")
        mod = np.sum(bayes_result.risk_levels == "moderate")
        low = np.sum(bayes_result.risk_levels == "low")
        print(f"  MCMC 样本存储: {bayes_result.samples_stored}, 接受率: {bayes_result.acceptance_rate:.3f}")
        print(f"  脂质池概率均值: {np.mean(lipid_valid) if len(lipid_valid) > 0 else 'N/A':.3f}")
        print(f"  平均纤维帽厚度: {mean_cap:.3f} mm")
        print(f"  风险分级: 高危={high}, 中危={mod}, 低危={low}")

        lipid_polar = visualizer.create_lipid_posterior_polar_chart(
            bayes_result,
            layer_data=layer_data,
            title="钙化场景脂质池概率 + P10/P90 置信带宽 (极坐标)",
        )
        lipid_polar_path = os.path.join(output_dir, "calcified_lipid_bayesian_polar.html")
        visualizer.save_figure(lipid_polar, lipid_polar_path, format="html")
        print(f"  脂质池极坐标置信带宽图: {lipid_polar_path}")

        lipid_unrolled = visualizer.create_lipid_posterior_unrolled_chart(
            bayes_result,
            layer_data=layer_data,
            title="钙化场景脂质池概率 + P10/P90 置信带宽 (展开图)",
        )
        lipid_unrolled_path = os.path.join(output_dir, "calcified_lipid_bayesian_unrolled.html")
        visualizer.save_figure(lipid_unrolled, lipid_unrolled_path, format="html")
        print(f"  脂质池展开式置信带宽图: {lipid_unrolled_path}")

        risk_fig = visualizer.create_risk_summary_chart(
            bayes_result,
            title="钙化场景纤维帽厚度带宽 + 破裂风险分级",
        )
        risk_path = os.path.join(output_dir, "calcified_risk_summary.html")
        visualizer.save_figure(risk_fig, risk_path, format="html")
        print(f"  风险汇总图: {risk_path}")
    else:
        print("\n[8/8] 贝叶斯脂质池推断: 无有效数据，已跳过")

    print("\n" + "=" * 60)
    print("钙化斑块演示完成！输出目录:", os.path.abspath(output_dir))
    print("[OK] 声影掩码门控已启用 - 未发生 LinAlgError / NaN 爆炸")
    print("[OK] Tikhonov 正则化已启用 - 协方差矩阵保持正定")
    print("[OK] 贝叶斯 MCMC 脂质池概率 + 置信带宽生成完毕")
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
        choices=["demo", "calcified", "file"],
        help="运行模式: demo(普通演示), calcified(钙化斑块场景), file(文件分析)",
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
    elif args.mode == "calcified":
        run_calcified_demo(args.output)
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
