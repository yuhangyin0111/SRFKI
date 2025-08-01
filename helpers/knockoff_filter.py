import numpy as np
import pandas as pd
import argparse
import os

def compute_knockoff_statistics(z, z_tilde):
    """Compute knockoff statistics using absolute difference."""
    return np.abs(z) - np.abs(z_tilde)

def select_variables(W, q):
    """Standard knockoff selection based on FDR q."""
    t = np.sort(np.concatenate(([0], np.abs(W))))
    ratio = [np.sum(W <= -tt) / max(1, np.sum(W >= tt)) for tt in t]
    idx = np.where(np.array(ratio) <= q)[0]
    T = t[idx[0]] if len(idx) > 0 else np.inf
    selected = np.where(W >= T)[0]
    return selected

def main(args):
    # 读取 CSV，一列数据，每行一个变量的值（前一半是 z，后一半是 knockoff z~）
    df = pd.read_csv(args.input_csv, header=None)
    z_all = df.values.flatten()
    n = len(z_all)
    assert n % 2 == 0, "CSV 的行数必须是偶数（z 和 knockoff 一样多）"

    p = n // 2
    z = z_all[:p]
    z_tilde = z_all[p:]

    # 计算 knockoff 统计量 W = |z| - |z~|
    W = compute_knockoff_statistics(z, z_tilde)

    # Knockoff 变量选择
    selected = select_variables(W, args.q)

    # 输出结果
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "selected_variables.txt")
    np.savetxt(out_path, selected, fmt='%i')

    print("✅ 被选中的变量索引（从0开始）:")
    print(selected.tolist())
    print(f"📁 结果已保存至: {out_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knockoff variable selector from CSV")
    parser.add_argument("--input_csv", type=str, required=True, help="CSV file with [z1..zp, z1~..zp~]")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--q", type=float, default=0.2, help="FDR level (default: 0.2)")
    args = parser.parse_args()
    main(args)
