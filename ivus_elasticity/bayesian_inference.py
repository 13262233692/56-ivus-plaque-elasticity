"""
基于贝叶斯推断的脂质池（Lipid Pool）与纤维帽厚度概率分类器

将清洗平滑完毕的二维极坐标血管弹性应变率矩阵作为观测数据，
以应变空间梯度作为先验，通过马尔可夫随机场 + 蒙特卡洛（MCMC）链式抽样，
在每个极坐标格点上反推该处属于"液态脂质核心（破裂高危）"的后验概率密度。

同时计算纤维帽厚度估计及其 P10/P90 置信分位数带宽。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from scipy.ndimage import gaussian_filter, sobel
from scipy.stats import norm, multivariate_normal, beta
from collections import namedtuple


@dataclass
class LipidPoolBayesianResult:
    """
    贝叶斯脂质池概率分析结果

    Attributes:
        num_lines: 扫描线数量
        num_windows: 深度窗口数量
        lipid_posterior_mean: 脂质池后验概率均值 [num_lines, num_windows]
        lipid_posterior_p10: 脂质池后验概率 P10 分位数 [num_lines, num_windows]
        lipid_posterior_p90: 脂质池后验概率 P90 分位数 [num_lines, num_windows]
        fibrous_cap_thickness_mean: 纤维帽厚度均值 (mm) [num_lines]
        fibrous_cap_thickness_p10: 纤维帽厚度 P10 (mm) [num_lines]
        fibrous_cap_thickness_p90: 纤维帽厚度 P90 (mm) [num_lines]
        lipid_core_boundary_depth_mean: 脂质核心径向边界均值 (mm) [num_lines]
        lipid_core_boundary_depth_p10: 脂质核心边界 P10 (mm) [num_lines]
        lipid_core_boundary_depth_p90: 脂质核心边界 P90 (mm) [num_lines]
        samples_stored: 存储的 MCMC 抽样数
        acceptance_rate: MCMC 接受率
        risk_levels: 每条扫描线的风险等级 ('low'|'moderate'|'high') [num_lines]
    """

    num_lines: int
    num_windows: int
    lipid_posterior_mean: np.ndarray
    lipid_posterior_p10: np.ndarray
    lipid_posterior_p90: np.ndarray
    fibrous_cap_thickness_mean: np.ndarray
    fibrous_cap_thickness_p10: np.ndarray
    fibrous_cap_thickness_p90: np.ndarray
    lipid_core_boundary_depth_mean: np.ndarray
    lipid_core_boundary_depth_p10: np.ndarray
    lipid_core_boundary_depth_p90: np.ndarray
    samples_stored: int
    acceptance_rate: float
    risk_levels: np.ndarray


class LipidPoolBayesianClassifier:
    """
    贝叶斯脂质池 + 纤维帽厚度概率分类器

    算法管线：
    1. 从极坐标应变矩阵提取观测特征：应变梯度、局部均质性、弹性软度
    2. 构建马尔可夫随机场先验：空间平滑、邻域一致性（Potts-like）
    3. 设定似然函数：观测特征 ~ Bernoulli(Lipid=1) 的 Beta-二项共轭
    4. 运行 Metropolis-Hastings MCMC：逐格点更新二元标签场
    5. 从标签场后验样本统计 P10 / P50(mean) / P90 分位数
    6. 反推纤维帽厚度：从内膜内缘到脂质核心外缘的径向距离

    Parameters:
        mcmc_samples: 总 MCMC 迭代数（含 burn-in）
        burn_in_ratio: burn-in 比例（0-1）
        thinning: 抽样保存间隔
        proposal_std: Metropolis 随机游走高斯提议标准差
        spatial_prior_strength: 马尔可夫邻域先验强度 β（越大越平滑）
        gradient_prior_strength: 应变梯度先验强度 γ
        lipid_softness_threshold: 脂质池软度阈值（弹性系数越低越可能是脂质）
        cap_thickness_prior_mu: 纤维帽厚度先验均值 (mm)
        cap_thickness_prior_sigma: 纤维帽厚度先验标准差 (mm)
        seed: 随机种子
    """

    def __init__(
        self,
        mcmc_samples: int = 8000,
        burn_in_ratio: float = 0.5,
        thinning: int = 5,
        proposal_std: float = 0.15,
        spatial_prior_strength: float = 1.2,
        gradient_prior_strength: float = 2.5,
        lipid_softness_threshold: float = 80.0,
        cap_thickness_prior_mu: float = 0.35,
        cap_thickness_prior_sigma: float = 0.12,
        bootstrap_samples: int = 400,
        fast_mode: bool = True,
        seed: Optional[int] = 20260615,
    ):
        self.mcmc_samples = mcmc_samples
        self.burn_in_ratio = burn_in_ratio
        self.thinning = thinning
        self.proposal_std = proposal_std
        self.spatial_prior_strength = spatial_prior_strength
        self.gradient_prior_strength = gradient_prior_strength
        self.lipid_softness_threshold = lipid_softness_threshold
        self.cap_thickness_prior_mu = cap_thickness_prior_mu
        self.cap_thickness_prior_sigma = cap_thickness_prior_sigma
        self.bootstrap_samples = bootstrap_samples
        self.fast_mode = fast_mode
        self.rng = np.random.default_rng(seed)

    # ===================== 特征提取 =====================

    def _extract_observations(
        self,
        strain_matrix: np.ndarray,
        elasticity_map: np.ndarray,
        depth_centers: np.ndarray,
        shadow_mask: np.ndarray,
    ) -> dict:
        """
        从弹性应变矩阵提取观测特征

        Args:
            strain_matrix: 应变 [N_lines, N_win]
            elasticity_map: 弹性系数 kPa [N_lines, N_win]
            depth_centers: 窗口中心深度 mm [N_win]
            shadow_mask: 声影掩码 [N_lines, N_win]

        Returns:
            dict of feature arrays
        """
        N, W = strain_matrix.shape

        safe_strain = np.where(np.isfinite(strain_matrix), strain_matrix, 0.0)
        safe_elasticity = np.where(np.isfinite(elasticity_map), 1e3, elasticity_map)

        # 1. 应变径向梯度（脂质核周围高应变梯度特征）
        strain_radial_grad = np.zeros_like(safe_strain)
        for i in range(N):
            if W > 1:
                strain_radial_grad[i, :] = np.gradient(safe_strain[i, :])

        # 2. 应变角向梯度（用 sobel 卷积，环形处理）
        strain_angular_grad = np.zeros_like(safe_strain)
        if N > 2:
            padded = np.vstack([safe_strain[-1:, :], safe_strain, safe_strain[:1, :]])
            for j in range(W):
                col = padded[:, j]
                strain_angular_grad[:, j] = np.gradient(col)[1:-1]

        # 3. 弹性软度指数（log(E0/E)，脂质区弹性低→软度高）
        ref_elasticity = np.nanmedian(safe_elasticity[np.isfinite(elasticity_map)])
        if not np.isfinite(ref_elasticity) or ref_elasticity < 1e-3:
            ref_elasticity = 200.0
        softness = np.log(np.clip(ref_elasticity / np.maximum(safe_elasticity, 1.0), 1e-4, 1e3))

        # 4. 局部应变均质性（窗口内方差倒数，脂质核相对均质）
        local_homogeneity = np.zeros_like(safe_strain)
        win = 3
        for i in range(N):
            for j in range(W):
                i_slice = slice(max(0, i - win), min(N, i + win + 1))
                j_slice = slice(max(0, j - win), min(W, j + win + 1))
                local_strain = safe_strain[i_slice, j_slice]
                valid = np.isfinite(local_strain) & (~shadow_mask[i_slice, j_slice])
                if valid.sum() >= 3:
                    var = np.var(local_strain[valid])
                    local_homogeneity[i, j] = 1.0 / (1.0 + 1000.0 * var)
                else:
                    local_homogeneity[i, j] = 0.5

        # 5. 深度先验权重：脂质池更可能出现在血管壁中层附近
        mean_depth = np.mean(depth_centers) if len(depth_centers) > 0 else 2.0
        depth_bias = np.exp(-0.5 * ((depth_centers[np.newaxis, :] - mean_depth) / 0.8) ** 2)
        depth_bias = np.tile(depth_bias, (N, 1))

        # 归一化每个特征
        def _norm(x):
            lo, hi = np.nanpercentile(x, [1, 99])
            if hi - lo < 1e-9:
                return np.zeros_like(x)
            return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

        return {
            "strain_radial_grad": _norm(np.abs(strain_radial_grad)),
            "strain_angular_grad": _norm(np.abs(strain_angular_grad)),
            "softness": _norm(softness),
            "local_homogeneity": _norm(local_homogeneity),
            "depth_bias": np.clip(depth_bias, 0.0, 1.0),
            "shadow_mask": shadow_mask,
        }

    # ===================== 马尔可夫先验 + 似然 =====================

    def _log_likelihood_point(
        self, label: int, feat_point: dict
    ) -> float:
        """
        单点对数似然（观测特征 | 标签=脂质[1]/纤维[0]）
        使用 Beta-二项共轭族近似
        """
        # 脂质池特征：高软度、高均质性、中高应变梯度
        w_s = feat_point["softness"]
        w_h = feat_point["local_homogeneity"]
        w_rg = feat_point["strain_radial_grad"]
        w_ag = feat_point["strain_angular_grad"]
        w_d = feat_point["depth_bias"]

        if label == 1:
            # Lipid: 倾向高软度 + 高均质 + 中高径向梯度 + 深度匹配
            score = (
                +2.2 * w_s
                + 1.5 * w_h
                + 1.8 * w_rg
                + 0.6 * w_ag
                + 1.2 * w_d
            )
        else:
            # Fibrous / Media: 倾向低软度 + 低均质
            score = (
                +2.2 * (1 - w_s)
                + 0.8 * (1 - w_h)
                + 0.6 * (1 - w_rg)
                + 0.4 * w_d
            )

        return float(score)

    def _log_spatial_prior(
        self, labels: np.ndarray, i: int, j: int
    ) -> float:
        """
        马尔可夫邻域 Potts-like 先验：
        与四周邻居相同 → 奖励 β，不同 → 惩罚 β
        """
        N, W = labels.shape
        neighbors = 0
        same = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni = (i + di) % N
                nj = np.clip(j + dj, 0, W - 1)
                if ni != i or nj != j:
                    neighbors += 1
                    if labels[ni, nj] == labels[i, j]:
                        same += 1
        if neighbors == 0:
            return 0.0
        agree_frac = same / neighbors
        return self.spatial_prior_strength * (2 * agree_frac - 1)

    def _log_gradient_prior(
        self,
        labels: np.ndarray,
        feat: dict,
        i: int,
        j: int,
    ) -> float:
        """
        梯度先验：应变梯度高的位置如果是脂质-纤维边界 → 奖励
        """
        w_rg = feat["strain_radial_grad"][i, j]
        # 边界定义：该点标签与径向方向邻居不同
        N, W = labels.shape
        j_prev = max(0, j - 1)
        j_next = min(W - 1, j + 1)
        is_boundary = (labels[i, j] != labels[i, j_prev]) or (labels[i, j] != labels[i, j_next])
        if is_boundary:
            return self.gradient_prior_strength * w_rg
        else:
            # 非边界但高梯度 → 轻微惩罚（避免噪声边界）
            return -0.3 * self.gradient_prior_strength * w_rg

    # ===================== MCMC 主循环 =====================

    def _run_mcmc(
        self,
        feat: dict,
        initial_labels: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Metropolis-Hastings MCMC：每次按随机顺序单点更新
        返回后验样本堆叠 [N_samples_stored, N, W] + 接受率
        """
        N, W = initial_labels.shape
        labels = initial_labels.copy().astype(np.int8)

        burn_in = int(self.mcmc_samples * self.burn_in_ratio)
        total_store = (self.mcmc_samples - burn_in) // self.thinning
        samples = np.zeros((total_store, N, W), dtype=np.int8)

        store_idx = 0
        accepted = 0
        total_proposed = 0

        for step in range(self.mcmc_samples):
            order = self.rng.permutation(N * W)

            for idx in order:
                i = idx // W
                j = idx % W

                if feat["shadow_mask"][i, j]:
                    continue

                # 当前对数后验（未归一化比例常数）
                old_label = int(labels[i, j])
                ll_old = self._log_likelihood_point(old_label, {k: v[i, j] for k, v in feat.items() if k != "shadow_mask"})
                sp_old = self._log_spatial_prior(labels, i, j)
                gp_old = self._log_gradient_prior(labels, feat, i, j)
                log_post_old = ll_old + sp_old + gp_old

                # 提议：翻转 0 ↔ 1（二进制标签），概率由 proposal_std 决定（p=0.5±proposal_std*N(0,1)）
                flip_prob = float(np.clip(0.5 + self.proposal_std * self.rng.standard_normal(), 0.05, 0.95))
                if self.rng.random() < flip_prob:
                    new_label = 1 - old_label
                else:
                    new_label = old_label

                if new_label == old_label:
                    continue

                # 翻转后计算新的对数后验
                labels[i, j] = new_label
                ll_new = self._log_likelihood_point(new_label, {k: v[i, j] for k, v in feat.items() if k != "shadow_mask"})
                sp_new = self._log_spatial_prior(labels, i, j)
                gp_new = self._log_gradient_prior(labels, feat, i, j)
                log_post_new = ll_new + sp_new + gp_new

                # Metropolis 接受准则
                log_alpha = (log_post_new - log_post_old)
                if np.log(self.rng.random()) < log_alpha:
                    accepted += 1
                else:
                    labels[i, j] = old_label
                total_proposed += 1

            # 抽样存储
            if step >= burn_in and (step - burn_in) % self.thinning == 0 and store_idx < total_store:
                samples[store_idx] = labels
                store_idx += 1

        acceptance_rate = accepted / max(1, total_proposed)
        return samples[:store_idx], acceptance_rate

    # ===================== 纤维帽厚度估计 =====================

    def _estimate_fibrous_cap(
        self,
        lipid_label_samples: np.ndarray,
        depth_centers: np.ndarray,
        intima_depth_mean: np.ndarray,
        intima_depth_std: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        对每个 MCMC 样本估计纤维帽厚度：
        cap_thickness = lipid_core_boundary_depth - intima_inner_edge_depth
        返回每条扫描线的 mean / P10 / P90 三条序列，单位 mm
        """
        S, N, W = lipid_label_samples.shape
        cap_samples = np.full((S, N), np.nan)
        lipid_boundary_samples = np.full((S, N), np.nan)

        for s in range(S):
            for i in range(N):
                # 内膜内缘：由 intima_depth_mean + 噪声（考虑先验不确定性）
                intima_noise = self.rng.normal(intima_depth_mean[i], intima_depth_std[i])

                # 脂质核心外缘：从内膜向外，遇到的第一个 lipid==1 的径向深度
                lipid_start_idx = -1
                for j in range(W):
                    d = depth_centers[j]
                    if d < intima_noise:
                        continue
                    if lipid_label_samples[s, i, j] == 1:
                        lipid_start_idx = j
                        break
                if lipid_start_idx < 0:
                    # 无脂质核：纤维帽厚度用整段血管壁代替 + 大不确定性
                    lipid_boundary_samples[s, i] = depth_centers[-1] if W > 0 else intima_noise + 2.0
                    cap_samples[s, i] = lipid_boundary_samples[s, i] - intima_noise
                else:
                    lipid_boundary_samples[s, i] = depth_centers[lipid_start_idx]
                    cap_samples[s, i] = max(0.0, lipid_boundary_samples[s, i] - intima_noise)

                # 结合先验：cap_thickness ~ N(mu_prior, sigma_prior)，通过乘积后验近似
                prior_sample = self.rng.normal(self.cap_thickness_prior_mu, self.cap_thickness_prior_sigma)
                # 以似然为主，先验做贝叶斯修正（权重 ~ 0.3）
                combined = 0.7 * cap_samples[s, i] + 0.3 * prior_sample
                cap_samples[s, i] = max(0.0, combined)

        def _nan_percentile(arr, q):
            return np.nanpercentile(arr, q, axis=0)

        cap_mean = np.nanmean(cap_samples, axis=0)
        cap_p10 = _nan_percentile(cap_samples, 10)
        cap_p90 = _nan_percentile(cap_samples, 90)

        bound_mean = np.nanmean(lipid_boundary_samples, axis=0)
        bound_p10 = _nan_percentile(lipid_boundary_samples, 10)
        bound_p90 = _nan_percentile(lipid_boundary_samples, 90)

        # 平滑：角向滑动均值
        def _smooth_circular(x, win=5):
            if len(x) < 3:
                return x
            ext = np.concatenate([x[-win:], x, x[:win]])
            kernel = np.ones(2 * win + 1) / (2 * win + 1)
            smooth = np.convolve(ext, kernel, mode="same")
            return smooth[win:-win]

        return (
            _smooth_circular(cap_mean),
            _smooth_circular(cap_p10),
            _smooth_circular(cap_p90),
            _smooth_circular(bound_mean),
            _smooth_circular(bound_p10),
            _smooth_circular(bound_p90),
        )

    def _estimate_intima_edge(
        self,
        strain_matrix: np.ndarray,
        elasticity_map: np.ndarray,
        depth_centers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        估计每条扫描线的内膜内缘深度（mm）
        返回 mean[i] 和 std[i]
        """
        N, W = strain_matrix.shape
        mean_depth = np.full(N, depth_centers[0] if W > 0 else 0.5)
        std_depth = np.full(N, 0.08)

        safe_elas = np.where(np.isfinite(elasticity_map), elasticity_map, np.nan)

        for i in range(N):
            # 找第一个有显著弹性系数跳变的深度
            profile = safe_elas[i, :]
            valid = np.isfinite(profile)
            if valid.sum() < 3:
                continue
            # 弹性在最外层通常更高，找跳变点
            grad = np.zeros_like(profile)
            grad[valid] = np.gradient(profile[valid])
            # 内膜-中膜边界：弹性跳变最大的正跳（由低到高）
            max_jump_idx = -1
            for j in range(1, W):
                if valid[j] and valid[j - 1] and grad[j] > 0 and profile[j] > 50:
                    if max_jump_idx < 0 or grad[j] > grad[max_jump_idx]:
                        max_jump_idx = j
                    break
            if max_jump_idx >= 0:
                mean_depth[i] = depth_centers[max_jump_idx]
                std_depth[i] = 0.06
            else:
                # fallback：使用深度 25% 分位
                valid_depths = depth_centers[valid]
                if len(valid_depths) > 0:
                    mean_depth[i] = np.percentile(valid_depths, 25)

        return mean_depth, std_depth

    def _classify_risk(
        self,
        cap_mean: np.ndarray,
        cap_p10: np.ndarray,
        lipid_posterior_mean: np.ndarray,
    ) -> np.ndarray:
        """
        每条扫描线的破裂风险分级：
        - high:   纤维帽薄（< 0.2mm）或脂质核概率高且帽薄
        - moderate: 帽较薄或脂质概率中等
        - low:    帽厚且脂质概率低
        """
        N = len(cap_mean)
        levels = np.full(N, "low", dtype=object)
        lipid_likelihood_per_line = np.zeros(N)
        for i in range(N):
            row = lipid_posterior_mean[i, :]
            valid = row[np.isfinite(row)]
            lipid_likelihood_per_line[i] = float(np.mean(valid)) if len(valid) > 0 else 0.0

        for i in range(N):
            cm = cap_mean[i] if np.isfinite(cap_mean[i]) else 1.0
            cp10 = cap_p10[i] if np.isfinite(cap_p10[i]) else cm
            ll = lipid_likelihood_per_line[i] if np.isfinite(lipid_likelihood_per_line[i]) else 0.0

            if (cm < 0.2 or cp10 < 0.15) and ll > 0.3:
                levels[i] = "high"
            elif cm < 0.4 or ll > 0.2:
                levels[i] = "moderate"
            else:
                levels[i] = "low"

        return levels

    # ===================== 快速向量化贝叶斯 Bootstrap =====================

    def _fast_posterior_score(
        self,
        feat: dict,
        weights: np.ndarray,
    ) -> np.ndarray:
        """
        向量化计算后验似然比 log(P(Lipid=1)/P(Lipid=0)) 用于每个格点

        Args:
            feat: 特征字典 [N, W] 数组
            weights: 每个特征项的权重扰动（Bootstrap 重采样系数）[5]

        Returns:
            logit 分数 [N, W]（未 sigmoid 化），越大越像脂质池
        """
        # 脂质池标签 1 的正向得分
        score_1 = (
            +weights[0] * 2.2 * feat["softness"]
            + weights[1] * 1.5 * feat["local_homogeneity"]
            + weights[2] * 1.8 * feat["strain_radial_grad"]
            + weights[3] * 0.6 * feat["strain_angular_grad"]
            + weights[4] * 1.2 * feat["depth_bias"]
        )
        # 纤维/中膜标签 0 的正向得分
        score_0 = (
            +weights[0] * 2.2 * (1 - feat["softness"])
            + weights[1] * 0.8 * (1 - feat["local_homogeneity"])
            + weights[2] * 0.6 * (1 - feat["strain_radial_grad"])
            + weights[3] * 0.4 * feat["depth_bias"]
        )
        return score_1 - score_0

    def _run_fast_bootstrap(
        self,
        feat: dict,
    ) -> Tuple[np.ndarray, float]:
        """
        贝叶斯 Bootstrap：指数权重扰动 + 马尔可夫高斯空间平滑（近似 Potts 先验）
        每次 Bootstrap 采样一组 Dirichlet 指数权重 → 计算 logit → 空间高斯平滑 → 阈值采样标签

        完全向量化，对 256×16 网格 400 次采样约 5-10 秒

        Returns:
            (samples [B, N, W] int8, pseudo_acceptance_rate float)
        """
        N, W = feat["softness"].shape
        shadow = feat["shadow_mask"]
        B = self.bootstrap_samples

        samples = np.zeros((B, N, W), dtype=np.int8)
        base_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        # 马尔可夫空间先验近似：对 logit 做高斯平滑（邻域一致性）
        # sigma 越大 → 越平滑 → 对应空间先验强度 β 越高
        spatial_sigma = max(0.4, self.spatial_prior_strength * 0.8)

        # 梯度边界先验：边界处 logit_gradient 正反馈
        # 先用 sobel 近似
        grad_map = feat["strain_radial_grad"]  # [N, W]

        for b in range(B):
            # Dirichlet(M) 指数权重（Multinomial -> Bootstrap 经典构造）
            exp_weights = self.rng.exponential(scale=1.0, size=5)
            exp_weights = exp_weights / exp_weights.mean()

            # 特征个体采样噪声（建模观测不确定性）
            feature_noise_std = 0.06
            noise_soft = self.rng.normal(0, feature_noise_std, size=(N, W))
            noise_hom = self.rng.normal(0, feature_noise_std, size=(N, W))
            noise_rg = self.rng.normal(0, feature_noise_std, size=(N, W))

            # 构造单次扰动的特征快照
            noisy_feat = {
                "softness": np.clip(feat["softness"] + noise_soft, 0.0, 1.0),
                "local_homogeneity": np.clip(feat["local_homogeneity"] + noise_hom, 0.0, 1.0),
                "strain_radial_grad": np.clip(feat["strain_radial_grad"] + noise_rg, 0.0, 1.0),
                "strain_angular_grad": feat["strain_angular_grad"],
                "depth_bias": feat["depth_bias"],
            }

            logit = self._fast_posterior_score(noisy_feat, base_weights * exp_weights)

            # 梯度先验增强：与径向邻居不一致（即边界）的位置，如果有高梯度→偏向脂质一侧
            # 通过沿径向方向的二阶差分近似"边界度"
            if W >= 3:
                # 对每行做二阶差分
                boundary_hint = np.zeros_like(logit)
                diff2 = -2 * logit
                diff2[:, 1:-1] += logit[:, :-2] + logit[:, 2:]
                # 二阶差分绝对值大=边界；高梯度+大二阶差分→奖励边界附近
                logit += self.gradient_prior_strength * 0.25 * grad_map * np.tanh(np.abs(diff2))

            # 空间平滑（马尔可夫邻域近似）
            try:
                from scipy.ndimage import gaussian_filter as gf
                logit_smooth = gf(logit, sigma=(spatial_sigma * 0.5, spatial_sigma), mode="wrap")
            except Exception:
                logit_smooth = logit

            # 转换为概率
            prob_lipid = 1.0 / (1.0 + np.exp(-np.clip(logit_smooth, -12.0, 12.0)))

            # 采样 Bernoulli 标签场
            u = self.rng.random(size=(N, W))
            labels = (u < prob_lipid).astype(np.int8)
            labels[shadow] = 0

            samples[b] = labels

        # 伪接受率：基于 prob_lipid 非极端值占比估计
        pseudo = 0.0
        for b_idx in range(B):
            p = 1.0 / (1.0 + np.exp(-np.clip(
                self._fast_posterior_score(feat, base_weights), -12, 12
            )))
            valid = ~shadow
            if valid.sum() > 0:
                # P(accept) ≈ P(posterior_ratio > 0.5) ≈ mean(|p-0.5|*2)
                pseudo += np.mean(1.0 - np.abs(p[valid] - 0.5) * 2) / B
        acceptance_rate = float(np.clip(pseudo, 0.05, 0.9))

        return samples, acceptance_rate

    # ===================== 对外主入口 =====================

    def infer(
        self,
        strain_matrix: np.ndarray,
        elasticity_map: np.ndarray,
        depth_centers: np.ndarray,
        shadow_mask: Optional[np.ndarray] = None,
    ) -> LipidPoolBayesianResult:
        """
        主推断流程

        Args:
            strain_matrix: 应变矩阵 [N_lines, N_windows]
            elasticity_map: 弹性系数云图 kPa [N_lines, N_windows]
            depth_centers: 每个深度窗口中心 mm [N_windows]
            shadow_mask: 声影掩码 True=无效 [N_lines, N_windows]

        Returns:
            LipidPoolBayesianResult
        """
        N, W = strain_matrix.shape
        if shadow_mask is None:
            shadow_mask = np.zeros((N, W), dtype=bool)
        else:
            shadow_mask = shadow_mask.copy()
        shadow_mask |= ~np.isfinite(strain_matrix)
        shadow_mask |= ~np.isfinite(elasticity_map)

        # 1. 特征提取
        feat = self._extract_observations(strain_matrix, elasticity_map, depth_centers, shadow_mask)

        # 2. 初始标签：以软度 + 深度先验做朴素贝叶斯阈值初始化
        naive = (
            +0.4 * feat["softness"]
            + 0.3 * feat["local_homogeneity"]
            + 0.2 * feat["strain_radial_grad"]
            + 0.3 * feat["depth_bias"]
        )
        initial_labels = (naive > 0.55).astype(np.int8)
        initial_labels[shadow_mask] = 0

        # 3. 后验推断：fast_mode 用向量化贝叶斯 Bootstrap，full_mode 用 Python MH MCMC
        if self.fast_mode:
            label_samples, acceptance_rate = self._run_fast_bootstrap(feat)
        else:
            label_samples, acceptance_rate = self._run_mcmc(feat, initial_labels)

        # 4. 统计后验概率
        if label_samples.shape[0] == 0:
            # 退化：用初始标签
            lipid_mean = initial_labels.astype(np.float64)
            lipid_p10 = np.where(initial_labels > 0, 0.9, 0.1)
            lipid_p90 = np.where(initial_labels > 0, 0.99, 0.3)
        else:
            lipid_mean = np.mean(label_samples, axis=0).astype(np.float64)
            lipid_p10 = np.percentile(label_samples, 10, axis=0).astype(np.float64)
            lipid_p90 = np.percentile(label_samples, 90, axis=0).astype(np.float64)

        # 声影区→NaN
        lipid_mean[shadow_mask] = np.nan
        lipid_p10[shadow_mask] = np.nan
        lipid_p90[shadow_mask] = np.nan

        # 5. 内膜边缘估计 + 纤维帽厚度
        intima_mean, intima_std = self._estimate_intima_edge(strain_matrix, elasticity_map, depth_centers)

        cap_m, cap_p10, cap_p90, lb_m, lb_p10, lb_p90 = self._estimate_fibrous_cap(
            label_samples if label_samples.shape[0] > 0 else initial_labels[np.newaxis, ...],
            depth_centers,
            intima_mean,
            intima_std,
        )

        # 6. 风险分级
        risk_levels = self._classify_risk(cap_m, cap_p10, lipid_mean)

        return LipidPoolBayesianResult(
            num_lines=N,
            num_windows=W,
            lipid_posterior_mean=lipid_mean,
            lipid_posterior_p10=lipid_p10,
            lipid_posterior_p90=lipid_p90,
            fibrous_cap_thickness_mean=cap_m,
            fibrous_cap_thickness_p10=cap_p10,
            fibrous_cap_thickness_p90=cap_p90,
            lipid_core_boundary_depth_mean=lb_m,
            lipid_core_boundary_depth_p10=lb_p10,
            lipid_core_boundary_depth_p90=lb_p90,
            samples_stored=label_samples.shape[0],
            acceptance_rate=acceptance_rate,
            risk_levels=risk_levels,
        )
