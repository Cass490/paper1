"""
Complete Quantum-Classical Anomaly Detection Pipeline.

This script runs the full paper implementation:
1. Load preprocessed latent data
2. Train classical baseline  
3. Compute quantum kernels
4. Train quantum SVM
5. Compare results and generate plots

Usage:
    python run_full_pipeline.py --n_train 200 --latent_dim 8
    
For help:
    python run_full_pipeline.py --help
"""

import sys
sys.path.append('src')

import numpy as np
import argparse
from pathlib import Path
import time
from datetime import datetime

# Import our modules
from data_loader import LatentDataLoader
from quantum_circuits import create_quantum_kernel, compute_kernel_matrix, compute_test_kernel
from evaluation import compute_roc_metrics, plot_roc_comparison, print_performance_summary
from model_utils import CheckpointManager, ExperimentTracker

from sklearn.svm import OneClassSVM


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run quantum-classical anomaly detection pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--data_dir', type=str,
                       default='../latent-ad-qml/QML_paper_data',
                       help='Path to QML_paper_data directory')
    parser.add_argument('--latent_dim', type=int, default=8,
                       choices=[4, 8, 16, 32],
                       help='Latent space dimensionality')
    parser.add_argument('--signal_type', type=str,
                       default='RSGraviton_WW_NA_35',
                       choices=['RSGraviton_WW_NA_35', 'RSGraviton_WW_BR_15', 'AtoHZ_to_ZZZ_35'],
                       help='Signal type to detect')
    
    # Training parameters
    parser.add_argument('--n_train', type=int, default=200,
                       help='Number of training samples')
    parser.add_argument('--n_test_bkg', type=int, default=2000,
                       help='Number of test background samples')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Quantum parameters
    parser.add_argument('--n_qubits', type=int, default=None,
                       help='Number of qubits (default: latent_dim // 2)')
    parser.add_argument('--reps', type=int, default=3,
                       help='Number of circuit repetitions')
    parser.add_argument('--nu', type=float, default=0.01,
                       help='Nu parameter for One-Class SVM')
    
    # Execution control
    parser.add_argument('--skip_classical', action='store_true',
                       help='Skip classical baseline (load from checkpoint)')
    parser.add_argument('--skip_quantum', action='store_true',
                       help='Skip quantum computation (load from checkpoint)')
    parser.add_argument('--force_recompute', action='store_true',
                       help='Force recomputation of all kernels')
    parser.add_argument('--use_gpu', action='store_true', default=True,
                       help='Use GPU for quantum simulation (default: True, auto-detects)')
    
    # Output
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Name for this experiment (auto-generated if not provided)')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for plots and results')
    
    return parser.parse_args()


def main():
    """Main pipeline execution."""
    args = parse_args()
    
    # Auto-generate experiment name if not provided
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = f"qml_n{args.n_train}_d{args.latent_dim}_r{args.reps}_{timestamp}"
    
    # Determine n_qubits if not specified
    if args.n_qubits is None:
        args.n_qubits = args.latent_dim // 2
    
    print("="*80)
    print("QUANTUM-CLASSICAL ANOMALY DETECTION PIPELINE")
    print("="*80)
    print(f"\nExperiment: {args.experiment_name}")
    print(f"\nConfiguration:")
    print(f"  Data:")
    print(f"    Latent dimension: {args.latent_dim}")
    print(f"    Signal type: {args.signal_type}")
    print(f"    Training samples: {args.n_train}")
    print(f"    Test background samples: {args.n_test_bkg}")
    print(f"  Quantum:")
    print(f"    Number of qubits: {args.n_qubits}")
    print(f"    Circuit repetitions: {args.reps}")
    print(f"    Use GPU: {args.use_gpu}")
    print(f"  Model:")
    print(f"    Nu parameter: {args.nu}")
    print(f"  Output:")
    print(f"    Directory: {args.output_dir}")
    print("="*80)
    
    # Initialize managers
    checkpoint_manager = CheckpointManager('checkpoints')
    experiment_tracker = ExperimentTracker(args.output_dir)
    
    # ========================================================================
    # Step 1: Load Data
    # ========================================================================
    print("\n[Step 1/6] Loading data...")
    start_time = time.time()
    
    loader = LatentDataLoader(data_dir=args.data_dir, latent_dim=args.latent_dim)
    data = loader.load_train_test_split(
        n_train=args.n_train,
        n_test_bkg=args.n_test_bkg,
        signal_type=args.signal_type,
        seed=args.seed
    )
    
    z_train = data['train']
    z_test_bkg = data['test_bkg']
    z_test_sig = data['test_sig']
    
    print(f"  ✓ Loaded in {time.time() - start_time:.2f}s")
    print(f"    Train: {z_train.shape}")
    print(f"    Test background: {z_test_bkg.shape}")
    print(f"    Test signal: {z_test_sig.shape}")
    
    # ========================================================================
    # Step 2: Classical Baseline
    # ========================================================================
    print("\n[Step 2/6] Training classical baseline...")
    start_time = time.time()
    
    if not args.skip_classical:
        clf_classical = OneClassSVM(kernel='rbf', gamma='scale', nu=args.nu)
        clf_classical.fit(z_train)
        
        scores_bkg_classical = clf_classical.decision_function(z_test_bkg)
        scores_sig_classical = clf_classical.decision_function(z_test_sig)
        
        # Save scores
        np.savez(f'checkpoints/{args.experiment_name}_classical_scores.npz',
                 scores_bkg=scores_bkg_classical,
                 scores_sig=scores_sig_classical)
    else:
        print("  (Loading from checkpoint)")
        scores_file = f'checkpoints/{args.experiment_name}_classical_scores.npz'
        scores_data = np.load(scores_file)
        scores_bkg_classical = scores_data['scores_bkg']
        scores_sig_classical = scores_data['scores_sig']
    
    metrics_classical = compute_roc_metrics(scores_bkg_classical, scores_sig_classical)
    
    print(f"  ✓ Completed in {time.time() - start_time:.2f}s")
    print(f"    Classical AUC: {metrics_classical['auc']:.4f}")
    
    # ========================================================================
    # Step 3: Quantum Kernel - Training
    # ========================================================================
    print("\n[Step 3/6] Computing quantum training kernel...")
    
    kernel_name = f"{args.experiment_name}_kernel_train"
    
    if args.force_recompute or not checkpoint_manager.kernel_exists(kernel_name):
        start_time = time.time()
        
        print(f"  Creating {args.n_train}x{args.n_train} kernel matrix...")
        print(f"  (This may take 30-120 minutes depending on GPU/CPU)")
        
        quantum_kernel = create_quantum_kernel(
            n_qubits=args.n_qubits,
            reps=args.reps,
            use_gpu=args.use_gpu
        )
        
        K_train = compute_kernel_matrix(z_train, quantum_kernel, verbose=True)
        
        # Save with metadata
        metadata = {
            'n_qubits': args.n_qubits,
            'reps': args.reps,
            'latent_dim': args.latent_dim,
            'n_train': args.n_train,
            'computation_time_seconds': time.time() - start_time
        }
        checkpoint_manager.save_kernel(K_train, kernel_name, metadata)
        
        print(f"  ✓ Completed in {(time.time() - start_time)/60:.1f} minutes")
    else:
        print("  (Loading from checkpoint)")
        K_train = checkpoint_manager.load_kernel(kernel_name)
    
    # ========================================================================
    # Step 4: Train Quantum SVM
    # ========================================================================
    print("\n[Step 4/6] Training quantum SVM...")
    start_time = time.time()
    
    qsvm = OneClassSVM(kernel='precomputed', nu=args.nu)
    qsvm.fit(K_train)
    
    print(f"  ✓ Completed in {time.time() - start_time:.2f}s")
    print(f"    Support vectors: {len(qsvm.support_vectors_)}")
    
    # ========================================================================
    # Step 5: Quantum Kernel - Testing
    # ========================================================================
    print("\n[Step 5/6] Computing quantum test kernels...")
    
    kernel_test_bkg_name = f"{args.experiment_name}_kernel_test_bkg"
    kernel_test_sig_name = f"{args.experiment_name}_kernel_test_sig"
    
    if args.force_recompute or not checkpoint_manager.kernel_exists(kernel_test_bkg_name):
        start_time = time.time()
        
        quantum_kernel = create_quantum_kernel(
            n_qubits=args.n_qubits,
            reps=args.reps,
            use_gpu=args.use_gpu
        )
        
        print("  Computing background test kernel...")
        K_test_bkg = compute_test_kernel(z_test_bkg, z_train, quantum_kernel, verbose=True)
        checkpoint_manager.save_kernel(K_test_bkg, kernel_test_bkg_name)
        
        print("  Computing signal test kernel...")
        K_test_sig = compute_test_kernel(z_test_sig, z_train, quantum_kernel, verbose=True)
        checkpoint_manager.save_kernel(K_test_sig, kernel_test_sig_name)
        
        print(f"  ✓ Completed in {(time.time() - start_time)/60:.1f} minutes")
    else:
        print("  (Loading from checkpoints)")
        K_test_bkg = checkpoint_manager.load_kernel(kernel_test_bkg_name)
        K_test_sig = checkpoint_manager.load_kernel(kernel_test_sig_name)
    
    # Get predictions
    scores_bkg_quantum = qsvm.decision_function(K_test_bkg)
    scores_sig_quantum = qsvm.decision_function(K_test_sig)
    metrics_quantum = compute_roc_metrics(scores_bkg_quantum, scores_sig_quantum)
    
    print(f"    Quantum AUC: {metrics_quantum['auc']:.4f}")
    
    # ========================================================================
    # Step 6: Results & Visualization
    # ========================================================================
    print("\n[Step 6/6] Generating results...")
    
    # Create output directory
    output_path = Path(args.output_dir) / args.experiment_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Plot comparison
    plot_roc_comparison(
        {
            'Classical RBF': metrics_classical,
            'Quantum Kernel': metrics_quantum
        },
        save_path=output_path / 'roc_comparison.png'
    )
    
    # Print summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print_performance_summary(
        {
            'Classical RBF': metrics_classical,
            'Quantum Kernel': metrics_quantum
        },
        target_tpr_values=[0.6, 0.7, 0.8]
    )
    
    # Calculate improvement
    auc_improvement = (metrics_quantum['auc'] - metrics_classical['auc']) * 100
    print(f"\nQuantum Improvement: {auc_improvement:+.2f}%")
    
    # Log experiment
    experiment_config = {
        'data_dir': args.data_dir,
        'latent_dim': args.latent_dim,
        'signal_type': args.signal_type,
        'n_train': args.n_train,
        'n_test_bkg': args.n_test_bkg,
        'n_qubits': args.n_qubits,
        'reps': args.reps,
        'nu': args.nu,
        'seed': args.seed
    }
    
    experiment_metrics = {
        'classical_auc': float(metrics_classical['auc']),
        'quantum_auc': float(metrics_quantum['auc']),
        'auc_improvement_percent': float(auc_improvement)
    }
    
    experiment_tracker.log_experiment(
        name=args.experiment_name,
        config=experiment_config,
        metrics=experiment_metrics,
        notes=f"Signal: {args.signal_type}"
    )
    
    print(f"\n✓ Results saved to: {output_path}")
    print("="*80)
    
    # Return results for programmatic use
    return {
        'experiment_name': args.experiment_name,
        'metrics_classical': metrics_classical,
        'metrics_quantum': metrics_quantum,
        'improvement': auc_improvement
    }


if __name__ == "__main__":
    try:
        results = main()
        print("\n✓ Pipeline completed successfully!")
    except KeyboardInterrupt:
        print("\n\n✗ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Pipeline failed with error:")
        print(f"  {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
