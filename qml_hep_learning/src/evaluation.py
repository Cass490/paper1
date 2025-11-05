"""
Evaluation utilities for anomaly detection performance.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from typing import Tuple, Optional, Dict


def compute_roc_metrics(scores_bkg: np.ndarray, scores_sig: np.ndarray) -> Dict:
    """
    Compute ROC curve and metrics for anomaly detection.
    
    Parameters
    ----------
    scores_bkg : array
        Anomaly scores for background events (lower = more normal)
    scores_sig : array
        Anomaly scores for signal events (higher = more anomalous)
    
    Returns
    -------
    metrics : dict
        Dictionary with 'fpr', 'tpr', 'auc', 'thresholds'
    """
    # Combine scores and labels
    y_true = np.concatenate([np.zeros(len(scores_bkg)), np.ones(len(scores_sig))])
    y_scores = np.concatenate([scores_bkg, scores_sig])
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    return {
        'fpr': fpr,
        'tpr': tpr,
        'auc': roc_auc,
        'thresholds': thresholds
    }


def plot_roc_comparison(
    metrics_dict: Dict[str, Dict],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 7),
    xlim: Tuple[float, float] = (0.4, 1.0),
    ylim: Tuple[float, float] = (1, 10000)
):
    """
    Plot ROC curves for multiple methods.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary mapping method names to metric dictionaries
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    xlim : tuple
        X-axis limits (TPR range)
    ylim : tuple
        Y-axis limits (1/FPR range)
    """
    plt.figure(figsize=figsize)
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, (method_name, metrics) in enumerate(metrics_dict.items()):
        fpr = metrics['fpr']
        tpr = metrics['tpr']
        roc_auc = metrics['auc']
        
        # Plot 1/FPR vs TPR (log scale for background rejection)
        inv_fpr = 1 / (fpr + 1e-10)  # Avoid division by zero
        
        color = colors[i % len(colors)]
        plt.plot(tpr, inv_fpr, 
                label=f'{method_name} (AUC={roc_auc:.3f})',
                linewidth=2, color=color)
    
    plt.xlabel('True Positive Rate (Signal Efficiency)', fontsize=12)
    plt.ylabel('1 / False Positive Rate (Background Rejection)', fontsize=12)
    plt.yscale('log')
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.legend(fontsize=11, loc='lower left')
    plt.grid(True, alpha=0.3, which='both')
    plt.title('Anomaly Detection Performance', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def compute_background_rejection(fpr: np.ndarray, tpr: np.ndarray, 
                                 target_tpr: float = 0.8) -> float:
    """
    Compute background rejection (1/FPR) at a target signal efficiency (TPR).
    
    Parameters
    ----------
    fpr : array
        False positive rates
    tpr : array
        True positive rates
    target_tpr : float
        Target signal efficiency
    
    Returns
    -------
    bkg_rejection : float
        Background rejection = 1 / FPR at target TPR
    """
    idx = np.argmin(np.abs(tpr - target_tpr))
    return 1 / (fpr[idx] + 1e-10)


def print_performance_summary(metrics_dict: Dict[str, Dict], 
                              target_tpr_values: list = [0.6, 0.7, 0.8]):
    """
    Print summary of performance metrics.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary mapping method names to metrics
    target_tpr_values : list
        TPR values at which to report background rejection
    """
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    
    for method_name, metrics in metrics_dict.items():
        print(f"\n{method_name}:")
        print(f"  AUC: {metrics['auc']:.4f}")
        
        for target_tpr in target_tpr_values:
            bkg_rej = compute_background_rejection(metrics['fpr'], metrics['tpr'], target_tpr)
            print(f"  Background rejection at {target_tpr*100:.0f}% signal efficiency: {bkg_rej:.1f}")
    
    print("\n" + "="*70)


def plot_latent_space_2d(
    z_background: np.ndarray,
    z_signal: np.ndarray,
    save_path: Optional[str] = None,
    max_background: int = 5000,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot 2D projection of latent space (first 2 dimensions).
    
    Parameters
    ----------
    z_background : array, shape (n_bkg, latent_dim)
        Background latent vectors
    z_signal : array, shape (n_sig, latent_dim)
        Signal latent vectors
    save_path : str, optional
        Path to save figure
    max_background : int
        Maximum background points to plot (for clarity)
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    
    # Subsample background if needed
    if len(z_background) > max_background:
        idx = np.random.choice(len(z_background), max_background, replace=False)
        z_bkg_plot = z_background[idx]
    else:
        z_bkg_plot = z_background
    
    plt.scatter(z_bkg_plot[:, 0], z_bkg_plot[:, 1],
               alpha=0.3, s=1, label='Background (QCD)', c='blue')
    plt.scatter(z_signal[:, 0], z_signal[:, 1],
               alpha=0.6, s=5, label='Signal', c='red')
    
    plt.xlabel('Latent Dimension 1', fontsize=12)
    plt.ylabel('Latent Dimension 2', fontsize=12)
    plt.legend(fontsize=11)
    plt.title('Latent Space Visualization (2D Projection)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
