# SRFKI:Knockoff Random-Feature Algorithm for Model-free Feature Selection

SRFKI (Random Feature Knockoff Inference) is a lightweight, model-free feature selection framework that provides rigorous control of the False Discovery Rate (FDR) in high-dimensional, nonlinear data settings.

## Dependencies

SRFKI was developed and tested with the following environment:

- Python >= 3.10.9
- NumPy >= 1.26.4
- PyTorch >= 2.1.1 

## Usage

The input to SRFKI is a data matrix that combines both the original features and their corresponding knockoff features, along with a response vector.
If the original data has ppp features and nnn samples, the input matrix should have shape n×2pn \times 2pn×2p, and the response vector should have shape n×1n \times 1n×1.

- Both inputs must be in CSV format, containing pure numerical values.
- The files should not include any row or column headers.

You must also specify an output directory where all results will be saved.

After running, the following files will be saved in the specified output directory:

- `avg_gamma.csv`: Contains the average gamma values, which represent feature importance scores, computed across all bootstrap iterations.
- `avg_test_error.csv`: Reports the average test error, which reflects the model's predictive performance.
- `knockoff_selected.csv`: Lists the indices of selected features using the **knockoff** thresholding method.
- `knockoff_plus_selected.csv`: Lists the indices of selected features using the **knockoff+** thresholding method.

>  **Note:** Feature indices are **0-based**, meaning the first feature corresponds to index `0`, not `1`.



### Configurable Command-Line Arguments

| Argument                  | Type  | Default                 | Description                                     |
| ------------------------- | ----- | ----------------------- | ----------------------------------------------- |
| `--exp-name`              | str   | `""`                    | Experiment name (used to name output directory) |
| `--input-dir`             | str   | `./Experiments/Data`    | Input data directory                            |
| `--output-dir`            | str   | `./Experiments/Results` | Output directory for saving results             |
| `--kernel-type`           | str   | `gauss`                 | Kernel type: [pol, polhom, gauss, lin]          |
| `--kernel-param`          | float | `1.0`                   | Parameter for the selected kernel               |
| `--lambda-min`            | float | `-9.8`                  | Minimum exponent for λ grid (base 10)           |
| `--lambda-max`            | float | `0.0`                   | Maximum exponent for λ grid                     |
| `--lambda-step`           | float | `0.2`                   | Step size for λ grid (log-scale)                |
| `--update-thresh`         | float | `1e-5`                  | Convergence threshold for gamma update          |
| `--num-avg-samples`       | float | `5`                     | Number of samples used to average error         |
| `--num-features`          | int   | `300`                   | Number of random features                       |
| `--max-srf-algo-iter`     | int   | `1000`                  | Maximum iterations for SRF algorithm            |
| `--max-gamma-solver-iter` | int   | `100`                   | Maximum iterations for gamma solver             |
| `--debug`                 | flag  | `False`                 | Print debugging information                     |
| `--use-manual-grad`       | flag  | `False`                 | Use manual gradient instead of autograd         |
| `--use-steepest-descent`  | flag  | `False`                 | Use steepest descent instead of LU solver       |
| `--bootstrap-iterations`  | int   | `5`                     | Number of bootstrap iterations                  |
| `--q`                     | float | `0.2`                   | Target FDR level for knockoff filtering         |
| `--seed`                  | int   | `None`                  | Random seed for reproducibility                 |
| `--no-cuda`               | flag  | `False`                 | Disable GPU usage (use CPU only)                |