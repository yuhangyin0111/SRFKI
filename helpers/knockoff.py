import torch
from knockpy.knockoffs import GaussianSampler
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def generate_pcc_knockoff(X_np, pc_num=10, random_state=None):
    """
    仿照 R 实现生成 knockoff 特征矩阵（PCC 法）

    参数:
    -------
    X_np : ndarray, shape (n_samples, n_features)
        原始数据矩阵

    pc_num : int
        使用的主成分数量

    random_state : int or None
        随机种子

    返回:
    -------
    Z : ndarray, shape (n_samples, n_features)
        knockoff 特征矩阵
    """
    np.random.seed(random_state)
    n, p = X_np.shape
    bound = min(n, p)

    if pc_num >= bound:
        pc_num = bound - 1
        print(f"[Warning] pc_num too large. Reset to {pc_num}.")

    Z = np.zeros_like(X_np)
    X_working = X_np.copy()  # 工作副本，逐步加入 knockoff 特征

    for i in range(p):
        # 删除第 i 列
        X_minus_i = np.delete(X_working, i, axis=1)

        # 标准化（模仿 R 的 prcomp(..., scale. = TRUE)）
        scaler = StandardScaler()
        X_minus_i_scaled = scaler.fit_transform(X_minus_i)

        # PCA 取前 pc_num 个主成分
        pca = PCA(n_components=pc_num)
        PCs = pca.fit_transform(X_minus_i_scaled)

        # 主成分回归预测第 i 列变量
        model = LinearRegression().fit(PCs, X_working[:, i])
        fitted = model.predict(PCs)
        residuals = X_working[:, i] - fitted

        # 残差置换构造 knockoff
        permuted_residuals = np.random.permutation(residuals)
        knockoff = fitted + permuted_residuals
        Z[:, i] = knockoff

        # 把 knockoff 特征加入 X_working（模仿 R 中 cbind）
        X_working = np.column_stack((X_working, knockoff))

    return Z


def generate_knockoff_tensor(X_tensor, pc_num=10, random_state=None):
    """
    高层封装：从 torch.Tensor 输入生成 PCC knockoff，并返回拼接后的 2d 特征张量。

    参数:
    -------
    X_tensor : torch.Tensor, shape (n_samples, n_features)
        原始输入特征张量

    返回:
    -------
    X_aug : torch.Tensor, shape (n_samples, 2 * n_features)
        拼接后的扩展输入特征张量
    """
    X_np = X_tensor.detach().cpu().numpy()
    Z_np = generate_pcc_knockoff(X_np, pc_num=pc_num, random_state=random_state)
    Z_tensor = torch.from_numpy(Z_np).to(X_tensor.device).type_as(X_tensor)

    X_aug = torch.cat([X_tensor, Z_tensor], dim=1)
    return X_aug


def generate_gaussian_knockoff(X_np, method='mvr'):
    """
    使用 knockpy 的 GaussianSampler 生成 Gaussian Knockoff 特征。

    参数
    ----------
    X_np : ndarray (n_samples, n_features)
        原始特征数据（推荐为正态或近似正态分布）

    method : str, default='mvr'
        协方差估计方法，如 'mvr', 'sdp'

    返回
    ----------
    X_k_np : ndarray (n_samples, n_features)
        knockoff 特征矩阵
    """
    if not isinstance(X_np, np.ndarray):
        raise TypeError("X_np 必须是 numpy.ndarray")
    if X_np.ndim != 2:
        raise ValueError("X_np 必须是二维矩阵")

    try:
        sampler = GaussianSampler(X=X_np, method=method)
        X_k_np = sampler.sample_knockoffs(check_psd=False)  # ✅ 正确写法
    except Exception as e:
        raise RuntimeError(f"❌ 生成 knockoff 特征失败: {e}")

    return X_k_np