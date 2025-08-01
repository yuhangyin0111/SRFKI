import numpy as np
from scipy.linalg import toeplitz
import os
import pandas as pd
from helpers import knockoff
from helpers.knockoff import generate_pcc_knockoff, generate_gaussian_knockoff


def SE_generateData(expId, trainSize, testSize, theta: float = 2.0):
    """
    Generate synthetic dataset using nonlinear model:
    y = log((sum_{s=2}^{6} x_s * θ_s)^2) + ε,  where θ_s ~ U(-θ, θ)

    Parameters:
        expId (int): Random seed ID
        trainSize (int): Number of training samples
        testSize (int): Number of test and validation samples
        theta (float): Signal strength (θ), defines the sampling range for θ_s
    """

    # Total samples
    n = trainSize + 2 * testSize
    np.random.seed(expId * trainSize)

    # Feature generation (normal with Toeplitz covariance)

    dim = 100
    cov = toeplitz(0.3 ** np.arange(dim))
    x = np.random.multivariate_normal(mean=np.zeros(dim), cov=cov, size=n)

    # Generate θ_s ~ U(-θ, θ) for s = 2..6 (5 values)
    theta_s = np.random.uniform(-theta, theta, size=5)  # shape (5,)

    # Select x2 to x6 (Python: 1 to 5), shape (n, 5)
    selected_x = x[:, 0:5]

    # Compute h(x) = log((x_s * θ_s)^2)
    linear_combo = selected_x @ theta_s
    h_x = np.log(linear_combo**2 + 1e-6)  # avoid log(0)

    # Add noise ε ~ N(0, 0.1)
    noise = np.random.normal(0, 0.1, size=n)
    y = h_x + noise

    # Shuffle and split
    perm = np.random.permutation(n)
    train_idx = perm[:trainSize]
    valid_idx = perm[trainSize:trainSize + testSize]
    test_idx = perm[-testSize:]

    train = {'X': x[train_idx], 'y': y[train_idx], 'errs': noise[train_idx]}
    valid = {'X': x[valid_idx], 'y': y[valid_idx], 'errs': noise[valid_idx]}
    test  = {'X': x[test_idx],  'y': y[test_idx],  'errs': noise[test_idx]}

    # Center y by training mean
    mean_y = np.mean(train['y'])
    train['y'] -= mean_y
    valid['y'] -= mean_y
    test['y']  -= mean_y

    train_knockoff = generate_gaussian_knockoff(train['X'])
    valid_knockoff = generate_gaussian_knockoff(valid['X'])
    test_knockoff = generate_gaussian_knockoff(test['X'])

    # 拼接 knockoff 到原始特征右侧
    train['X_aug'] = np.hstack([train['X'], train_knockoff])
    valid['X_aug'] = np.hstack([valid['X'], valid_knockoff])
    test['X_aug'] = np.hstack([test['X'], test_knockoff])

    # Save
    out_dir = f"Experiments/Data/SE1_{trainSize:03d}_{expId:03d}"
    os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame(train['X_aug']).to_csv(f"{out_dir}/trainX.csv", index=False, header=False)
    pd.DataFrame(train['y']).to_csv(f"{out_dir}/trainy.csv", index=False, header=False)
    pd.DataFrame(valid['X_aug']).to_csv(f"{out_dir}/validX.csv", index=False, header=False)
    pd.DataFrame(valid['y']).to_csv(f"{out_dir}/validy.csv", index=False, header=False)
    pd.DataFrame(test['X_aug']).to_csv(f"{out_dir}/testX.csv", index=False, header=False)
    pd.DataFrame(test['y']).to_csv(f"{out_dir}/testy.csv", index=False, header=False)

    print(f"✅ Dataset saved to: {out_dir}")
# Example usage
if __name__ == "__main__":
    SE_generateData(expId=1, trainSize=200, testSize=50,theta = 0.5)

