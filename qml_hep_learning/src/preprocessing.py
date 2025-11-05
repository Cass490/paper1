"""
Data preprocessing utilities for raw LHC collision data.

Use this if you want to:
1. Train your own autoencoder on raw particle data
2. Generate custom latent representations
3. Experiment with different preprocessing strategies
"""

import numpy as np
import h5py
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================================
# Raw Data Loading & Reshaping
# ============================================================================

def load_lhc_olympics_data(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load LHC Olympics R&D dataset from HDF5 file.
    
    Parameters
    ----------
    file_path : str
        Path to events_anomalydetection.h5 file
    
    Returns
    -------
    particles : array, shape (N_events, 700, 3)
        Particle data: (pT, eta, phi) for up to 700 particles per event
    labels : array, shape (N_events,)
        Truth labels: 0=background, 1=signal
        
    Example
    -------
    >>> particles, labels = load_lhc_olympics_data('events_anomalydetection.h5')
    >>> print(f"Shape: {particles.shape}")  # (1100000, 700, 3)
    """
    events = pd.read_hdf(file_path)
    
    # Last column is truth bit
    labels = events.iloc[:, -1].values
    
    # First 2100 columns are particle features
    # Structure: 700 particles × 3 features = 2100 columns
    particle_data = events.iloc[:, :-1].values
    
    # Reshape to (N_events, 700, 3)
    particles = particle_data.reshape(-1, 700, 3)
    
    return particles, labels


def remove_zero_padding(particles: np.ndarray, threshold: float = 1e-6) -> list:
    """
    Remove zero-padded particles from each event.
    
    Parameters
    ----------
    particles : array, shape (N_events, N_particles, 3)
        Particle data with zero padding
    threshold : float
        pT threshold below which particles are considered padding
    
    Returns
    -------
    events : list of arrays
        List of variable-length particle arrays per event
        
    Notes
    -----
    Events have variable numbers of real particles (typically 20-200).
    Zero-padded up to 700 for fixed-size arrays.
    """
    events = []
    for event in particles:
        # Keep particles with pT > threshold
        mask = event[:, 0] > threshold
        real_particles = event[mask]
        events.append(real_particles)
    
    return events


# ============================================================================
# Feature Normalization
# ============================================================================

def normalize_particles(particles: np.ndarray, 
                        method: str = 'standard') -> Tuple[np.ndarray, dict]:
    """
    Normalize particle features.
    
    Parameters
    ----------
    particles : array, shape (N_events, N_particles, 3)
        Raw particle data: (pT, eta, phi)
    method : str
        Normalization method:
        - 'standard': z-score normalization
        - 'robust': robust scaling (median/IQR)
        - 'log_standard': log(pT) then z-score
    
    Returns
    -------
    normalized : array
        Normalized particle data
    params : dict
        Normalization parameters for later inverse transform
        
    Example
    -------
    >>> particles_norm, params = normalize_particles(particles, method='log_standard')
    >>> # Save params for later
    >>> np.savez('norm_params.npz', **params)
    """
    particles_copy = particles.copy()
    params = {}
    
    if method == 'log_standard':
        # Log-transform pT (first feature)
        particles_copy[:, :, 0] = np.log1p(particles_copy[:, :, 0])
        params['pT_log_transformed'] = True
        
        # Standardize all features
        mean = particles_copy.mean(axis=(0, 1))
        std = particles_copy.std(axis=(0, 1))
        particles_copy = (particles_copy - mean) / (std + 1e-8)
        
        params['mean'] = mean
        params['std'] = std
        params['method'] = 'log_standard'
        
    elif method == 'standard':
        # Standard z-score normalization
        mean = particles.mean(axis=(0, 1))
        std = particles.std(axis=(0, 1))
        particles_copy = (particles - mean) / (std + 1e-8)
        
        params['mean'] = mean
        params['std'] = std
        params['method'] = 'standard'
        
    elif method == 'robust':
        # Robust scaling using median and IQR
        median = np.median(particles, axis=(0, 1))
        q75 = np.percentile(particles, 75, axis=(0, 1))
        q25 = np.percentile(particles, 25, axis=(0, 1))
        iqr = q75 - q25
        particles_copy = (particles - median) / (iqr + 1e-8)
        
        params['median'] = median
        params['iqr'] = iqr
        params['method'] = 'robust'
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return particles_copy, params


def denormalize_particles(particles_norm: np.ndarray, params: dict) -> np.ndarray:
    """
    Reverse normalization transformation.
    
    Parameters
    ----------
    particles_norm : array
        Normalized particle data
    params : dict
        Normalization parameters from normalize_particles()
    
    Returns
    -------
    particles : array
        Original scale particle data
    """
    method = params['method']
    
    if method == 'log_standard':
        # Reverse standardization
        particles = particles_norm * params['std'] + params['mean']
        # Reverse log transform on pT
        particles[:, :, 0] = np.expm1(particles[:, :, 0])
        
    elif method == 'standard':
        particles = particles_norm * params['std'] + params['mean']
        
    elif method == 'robust':
        particles = particles_norm * params['iqr'] + params['median']
    
    return particles


# ============================================================================
# PyTorch Dataset Class
# ============================================================================

class ParticleDataset(Dataset):
    """
    PyTorch Dataset for particle collision events.
    
    Parameters
    ----------
    particles : array, shape (N_events, N_particles, 3)
        Particle data
    labels : array, shape (N_events,), optional
        Event labels (for supervised learning)
    transform : callable, optional
        Optional transform to apply to samples
        
    Example
    -------
    >>> dataset = ParticleDataset(particles_norm)
    >>> dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
    >>> for batch in dataloader:
    >>>     # Train autoencoder
    >>>     pass
    """
    def __init__(self, particles: np.ndarray, labels: Optional[np.ndarray] = None,
                 transform=None):
        self.particles = torch.FloatTensor(particles)
        self.labels = torch.LongTensor(labels) if labels is not None else None
        self.transform = transform
    
    def __len__(self):
        return len(self.particles)
    
    def __getitem__(self, idx):
        sample = self.particles[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        if self.labels is not None:
            return sample, self.labels[idx]
        else:
            return sample


# ============================================================================
# Preprocessing Pipeline
# ============================================================================

def preprocess_raw_data(
    input_file: str,
    output_dir: str = 'processed_data',
    normalization: str = 'log_standard',
    test_split: float = 0.2,
    seed: int = 42
) -> dict:
    """
    Complete preprocessing pipeline for raw LHC data.
    
    Steps:
    1. Load raw data
    2. Normalize features
    3. Split train/test
    4. Save processed data
    
    Parameters
    ----------
    input_file : str
        Path to raw HDF5 file (e.g., events_anomalydetection.h5)
    output_dir : str
        Directory to save processed data
    normalization : str
        Normalization method
    test_split : float
        Fraction of data for testing
    seed : int
        Random seed for reproducibility
    
    Returns
    -------
    info : dict
        Information about processed datasets
        
    Example
    -------
    >>> info = preprocess_raw_data(
    ...     'events_anomalydetection.h5',
    ...     output_dir='data/processed'
    ... )
    >>> print(f"Train samples: {info['n_train']}")
    >>> print(f"Test samples: {info['n_test']}")
    """
    np.random.seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Step 1/5: Loading raw data...")
    particles, labels = load_lhc_olympics_data(input_file)
    print(f"  Loaded {len(particles)} events")
    
    print("Step 2/5: Normalizing features...")
    particles_norm, norm_params = normalize_particles(particles, method=normalization)
    print(f"  Normalization: {normalization}")
    
    print("Step 3/5: Splitting train/test...")
    n_total = len(particles_norm)
    n_test = int(n_total * test_split)
    n_train = n_total - n_test
    
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    particles_train = particles_norm[train_idx]
    particles_test = particles_norm[test_idx]
    labels_train = labels[train_idx]
    labels_test = labels[test_idx]
    
    print(f"  Train: {n_train} events")
    print(f"  Test: {n_test} events")
    
    print("Step 4/5: Saving processed data...")
    np.save(output_path / 'particles_train.npy', particles_train)
    np.save(output_path / 'particles_test.npy', particles_test)
    np.save(output_path / 'labels_train.npy', labels_train)
    np.save(output_path / 'labels_test.npy', labels_test)
    np.savez(output_path / 'normalization_params.npz', **norm_params)
    
    print("Step 5/5: Saving metadata...")
    metadata = {
        'n_total': n_total,
        'n_train': n_train,
        'n_test': n_test,
        'n_particles': particles.shape[1],
        'n_features': particles.shape[2],
        'normalization': normalization,
        'test_split': test_split,
        'seed': seed,
        'input_file': input_file
    }
    
    import json
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Preprocessing complete!")
    print(f"Output directory: {output_path.absolute()}")
    
    return metadata


# ============================================================================
# Quick Test Function
# ============================================================================

if __name__ == "__main__":
    # Example usage
    print("Preprocessing module test")
    print("="*70)
    
    # Simulate loading (would normally use real file)
    print("\nTo use this module:")
    print("1. Download LHC Olympics data from Zenodo")
    print("2. Run: python -m src.preprocessing")
    print("3. Or import functions for custom pipeline")
    
    print("\nExample code:")
    print("""
    from src.preprocessing import preprocess_raw_data
    
    info = preprocess_raw_data(
        input_file='path/to/events_anomalydetection.h5',
        output_dir='data/processed',
        normalization='log_standard'
    )
    """)
