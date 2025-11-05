"""
Model saving, loading, and management utilities.

Handles:
- Saving/loading trained quantum kernel matrices
- Saving/loading classical model checkpoints  
- Experiment tracking and versioning
- Result comparison and visualization
"""

import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Any
import hashlib


# ============================================================================
# Checkpoint Management
# ============================================================================

class CheckpointManager:
    """
    Manage experiment checkpoints and results.
    
    Prevents recomputing expensive quantum kernels and tracks experiment history.
    
    Parameters
    ----------
    checkpoint_dir : str
        Directory for saving checkpoints
    
    Example
    -------
    >>> manager = CheckpointManager('checkpoints')
    >>> # Save kernel matrix
    >>> manager.save_kernel(K_train, 'quantum_kernel_n200_reps3')
    >>> # Load later
    >>> K_train = manager.load_kernel('quantum_kernel_n200_reps3')
    """
    
    def __init__(self, checkpoint_dir: str = 'checkpoints'):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.checkpoint_dir / 'checkpoint_registry.json'
        self._load_registry()
    
    def _load_registry(self):
        """Load checkpoint registry or create new one."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {}
    
    def _save_registry(self):
        """Save checkpoint registry."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def save_kernel(self, kernel_matrix: np.ndarray, name: str, 
                   metadata: Optional[Dict] = None):
        """
        Save kernel matrix with metadata.
        
        Parameters
        ----------
        kernel_matrix : array
            Kernel matrix to save
        name : str
            Unique identifier for this kernel
        metadata : dict, optional
            Additional information (n_qubits, reps, data params, etc.)
        """
        # Save kernel
        kernel_path = self.checkpoint_dir / f'{name}.npy'
        np.save(kernel_path, kernel_matrix)
        
        # Save metadata
        info = {
            'name': name,
            'shape': kernel_matrix.shape,
            'dtype': str(kernel_matrix.dtype),
            'file_path': str(kernel_path),
            'created': datetime.now().isoformat(),
            'size_mb': kernel_path.stat().st_size / (1024**2)
        }
        
        if metadata:
            info.update(metadata)
        
        # Compute checksum for integrity
        info['md5'] = self._compute_md5(kernel_path)
        
        # Update registry
        self.registry[name] = info
        self._save_registry()
        
        print(f"✓ Saved kernel: {name}")
        print(f"  Shape: {kernel_matrix.shape}")
        print(f"  Size: {info['size_mb']:.2f} MB")
    
    def load_kernel(self, name: str) -> Optional[np.ndarray]:
        """
        Load kernel matrix by name.
        
        Parameters
        ----------
        name : str
            Kernel identifier
        
        Returns
        -------
        kernel_matrix : array or None
            Loaded kernel matrix, or None if not found
        """
        if name not in self.registry:
            print(f"✗ Kernel not found: {name}")
            print(f"  Available: {list(self.registry.keys())}")
            return None
        
        info = self.registry[name]
        kernel_path = Path(info['file_path'])
        
        if not kernel_path.exists():
            print(f"✗ Kernel file missing: {kernel_path}")
            return None
        
        # Verify integrity
        current_md5 = self._compute_md5(kernel_path)
        if current_md5 != info['md5']:
            print(f"⚠ WARNING: Checksum mismatch for {name}")
            print(f"  File may be corrupted!")
        
        kernel = np.load(kernel_path)
        print(f"✓ Loaded kernel: {name}")
        print(f"  Shape: {kernel.shape}")
        
        return kernel
    
    def kernel_exists(self, name: str) -> bool:
        """Check if kernel checkpoint exists."""
        return name in self.registry
    
    def list_kernels(self) -> list:
        """List all saved kernels."""
        return list(self.registry.keys())
    
    def get_kernel_info(self, name: str) -> Optional[Dict]:
        """Get metadata for a kernel."""
        return self.registry.get(name)
    
    def delete_kernel(self, name: str):
        """Delete a kernel checkpoint."""
        if name not in self.registry:
            print(f"Kernel not found: {name}")
            return
        
        info = self.registry[name]
        kernel_path = Path(info['file_path'])
        
        if kernel_path.exists():
            kernel_path.unlink()
        
        del self.registry[name]
        self._save_registry()
        
        print(f"✓ Deleted kernel: {name}")
    
    @staticmethod
    def _compute_md5(file_path: Path) -> str:
        """Compute MD5 checksum of file."""
        md5 = hashlib.md5()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                md5.update(chunk)
        return md5.hexdigest()


# ============================================================================
# Experiment Tracking
# ============================================================================

class ExperimentTracker:
    """
    Track experiments and results for comparison.
    
    Parameters
    ----------
    results_dir : str
        Directory for saving experiment results
    
    Example
    -------
    >>> tracker = ExperimentTracker('results/experiments')
    >>> # Log experiment
    >>> tracker.log_experiment(
    ...     name='quantum_n200_reps3',
    ...     config={'n_train': 200, 'n_qubits': 4, 'reps': 3},
    ...     metrics={'auc': 0.85, 'train_time': 1800}
    ... )
    >>> # Compare experiments
    >>> tracker.compare_experiments(['exp1', 'exp2'])
    """
    
    def __init__(self, results_dir: str = 'results/experiments'):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.results_dir / 'experiment_log.json'
        self._load_log()
    
    def _load_log(self):
        """Load experiment log."""
        if self.log_file.exists():
            with open(self.log_file, 'r') as f:
                self.experiments = json.load(f)
        else:
            self.experiments = {}
    
    def _save_log(self):
        """Save experiment log."""
        with open(self.log_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
    
    def log_experiment(self, name: str, config: Dict, metrics: Dict, 
                      notes: str = ""):
        """
        Log an experiment run.
        
        Parameters
        ----------
        name : str
            Unique experiment name
        config : dict
            Configuration parameters (n_train, n_qubits, etc.)
        metrics : dict
            Results (auc, train_time, etc.)
        notes : str
            Optional notes about the experiment
        """
        experiment = {
            'name': name,
            'config': config,
            'metrics': metrics,
            'notes': notes,
            'timestamp': datetime.now().isoformat()
        }
        
        self.experiments[name] = experiment
        self._save_log()
        
        print(f"✓ Logged experiment: {name}")
    
    def get_experiment(self, name: str) -> Optional[Dict]:
        """Retrieve experiment by name."""
        return self.experiments.get(name)
    
    def list_experiments(self) -> list:
        """List all logged experiments."""
        return list(self.experiments.keys())
    
    def compare_experiments(self, names: list, metric: str = 'auc'):
        """
        Compare experiments by a specific metric.
        
        Parameters
        ----------
        names : list
            Experiment names to compare
        metric : str
            Metric to compare (must exist in all experiments)
        """
        print(f"\nComparing {len(names)} experiments by {metric}:")
        print("="*70)
        
        results = []
        for name in names:
            if name not in self.experiments:
                print(f"⚠ Experiment not found: {name}")
                continue
            
            exp = self.experiments[name]
            if metric not in exp['metrics']:
                print(f"⚠ Metric '{metric}' not found in {name}")
                continue
            
            results.append((name, exp['metrics'][metric]))
        
        # Sort by metric value
        results.sort(key=lambda x: x[1], reverse=True)
        
        for i, (name, value) in enumerate(results, 1):
            print(f"{i}. {name:40s}: {value:.6f}")
        
        print("="*70)
    
    def export_results(self, output_file: str):
        """Export all results to JSON file."""
        with open(output_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
        print(f"✓ Exported results to: {output_file}")


# ============================================================================
# Model Persistence
# ============================================================================

def save_model_full(model, filepath: str, metadata: Optional[Dict] = None):
    """
    Save a complete model with metadata.
    
    Parameters
    ----------
    model : sklearn model
        Trained model (e.g., OneClassSVM)
    filepath : str
        Path to save model
    metadata : dict, optional
        Additional information to save with model
    """
    model_data = {
        'model': model,
        'metadata': metadata or {},
        'timestamp': datetime.now().isoformat()
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✓ Saved model to: {filepath}")


def load_model_full(filepath: str):
    """
    Load a saved model with metadata.
    
    Parameters
    ----------
    filepath : str
        Path to model file
    
    Returns
    -------
    model : sklearn model
        Loaded model
    metadata : dict
        Saved metadata
    """
    with open(filepath, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"✓ Loaded model from: {filepath}")
    if 'timestamp' in model_data['metadata']:
        print(f"  Created: {model_data['metadata']['timestamp']}")
    
    return model_data['model'], model_data['metadata']


# ============================================================================
# Quick Usage Example
# ============================================================================

if __name__ == "__main__":
    print("Model Utils Demo")
    print("="*70)
    
    # Demo checkpoint manager
    print("\n1. Checkpoint Manager:")
    manager = CheckpointManager('checkpoints')
    print(f"   Registered kernels: {len(manager.list_kernels())}")
    
    # Demo experiment tracker
    print("\n2. Experiment Tracker:")
    tracker = ExperimentTracker('results/experiments')
    print(f"   Logged experiments: {len(tracker.list_experiments())}")
    
    print("\n" + "="*70)
    print("Use these utilities in your experiments to:")
    print("✓ Avoid recomputing expensive kernels")
    print("✓ Track experiment history")
    print("✓ Compare model performance")
    print("✓ Save/load trained models")
