import os
import torch
import pprint
from types import SimpleNamespace
from SRFKI import srf_run  # Ensure SRFKI.py is in the same directory or available in PYTHONPATH
from helpers.utils import check_or_create_dir

def run_example():
    # Construct arguments (equivalent to argparse.Namespace)
    args = SimpleNamespace(
        exp_name="SE1_100_001",                  # Experiment name (subfolder under input/output)
        input_dir="./Experiments/Data",          # Directory containing trainX.csv and trainy.csv
        output_dir="./Experiments/Results",      # Where to save results
        kernel_type="gauss",                     # Kernel type: gauss, pol, lin, etc.
        kernel_param=1.0,                        # Kernel parameter
        lambda_min=-6.0,                         # Log10 min(lambda)
        lambda_max=-2.0,                         # Log10 max(lambda)
        lambda_step=0.5,                         # Log10 step for lambda search
        num_features=200,                        # Number of random features
        bootstrap_iterations=3,                  # Number of bootstrap samples
        max_srf_algo_iter=500,                   # Max SRF iterations
        max_gamma_solver_iter=100,               # Max iterations for gamma optimization
        update_thresh=1e-5,                      # Convergence threshold
        num_avg_samples=5,                       # Window size for early stopping
        use_manual_grad=False,                   # Use manual gradient (for debugging)
        use_steepest_descent=False,              # Use steepest descent solver
        use_ista=False,                          # Use ISTA instead of FISTA
        l2_ball=True,                            # Use L2 norm ball constraint
        linfty_ball=False,                       # Use L∞ norm ball constraint
        simplex_novec=False,                     # Use non-vectorized simplex projection
        debug=False,                             # Enable debug logs
        q=0.2,                                   # Knockoff FDR threshold
        seed=42,                                 # Random seed
        no_cuda=False                            # Set True to disable GPU
    )

    # Set random seeds for reproducibility
    if args.seed is not None:
        print(f"Setting random seed: {args.seed}")
        import numpy as np
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # Determine if CUDA is available and allowed
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    # Print final configuration
    print("Running SRFKI with config:")
    pprint.pprint(vars(args))

    # Create output directory if it does not exist
    check_or_create_dir(os.path.join(args.output_dir, args.exp_name))

    # Run SRF + Knockoff pipeline
    srf_run(args)


if __name__ == "__main__":
    run_example()
