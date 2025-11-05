"""
Data loading utilities for preprocessed latent space data.
"""
import h5py
import numpy as np
from pathlib import Path
from typing import Tuple, Dict


class LatentDataLoader:
    """Load and manage preprocessed latent space data from paper."""
    
    def __init__(self, data_dir: str = "../latent-ad-qml/QML_paper_data", latent_dim: int = 8):
        """
        Initialize data loader.
        
        Parameters
        ----------
        data_dir : str
            Path to QML_paper_data directory
        latent_dim : int
            Latent space dimensionality (4, 8, 16, or 32)
        """
        self.data_dir = Path(data_dir) / f"latent{latent_dim}"
        self.latent_dim = latent_dim
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
    
    def load_background(self) -> np.ndarray:
        """Load QCD background events."""
        file_path = self.data_dir / "latentrep_QCD_sig.h5"
        with h5py.File(file_path, 'r') as f:
            data = f['latent_space'][:]
        return data
    
    def load_signal(self, signal_type: str = "RSGraviton_WW_NA_35") -> np.ndarray:
        """
        Load signal events.
        
        Parameters
        ----------
        signal_type : str
            One of:
            - "RSGraviton_WW_NA_35": Narrow RS Graviton 3.5 TeV
            - "RSGraviton_WW_BR_15": Broad RS Graviton 1.5 TeV
            - "AtoHZ_to_ZZZ_35": A→HZ→ZZZ 3.5 TeV
        """
        file_path = self.data_dir / f"latentrep_{signal_type}.h5"
        with h5py.File(file_path, 'r') as f:
            data = f['latent_space'][:]
        return data
    
    def load_train_test_split(
        self, 
        n_train: int = 600,
        n_test_bkg: int = 50000,
        signal_type: str = "RSGraviton_WW_NA_35",
        seed: int = 42
    ) -> Dict[str, np.ndarray]:
        """
        Load and split data into train/test sets.
        
        Parameters
        ----------
        n_train : int
            Number of background events for training
        n_test_bkg : int
            Number of background events for testing
        signal_type : str
            Signal type to use
        seed : int
            Random seed for reproducibility
        
        Returns
        -------
        dict
            Dictionary with keys: 'train', 'test_bkg', 'test_sig'
        """
        np.random.seed(seed)
        
        # Load data
        background = self.load_background()
        signal = self.load_signal(signal_type)
        
        # Shuffle background
        idx = np.random.permutation(len(background))
        
        # Split
        train = background[idx[:n_train]]
        test_bkg = background[idx[n_train:n_train + n_test_bkg]]
        test_sig = signal  # Use all signal events
        
        return {
            'train': train,
            'test_bkg': test_bkg,
            'test_sig': test_sig
        }
    
    def get_available_signals(self) -> list:
        """List available signal types."""
        signals = []
        for file in self.data_dir.glob("latentrep_*.h5"):
            if "QCD" not in file.name and "clustering" not in file.name:
                signal_name = file.stem.replace("latentrep_", "")
                signals.append(signal_name)
        return signals
    
    def get_dataset_info(self) -> Dict[str, int]:
        """Get information about dataset sizes."""
        info = {}
        
        # Background
        bkg = self.load_background()
        info['background'] = len(bkg)
        
        # Signals
        for signal_name in self.get_available_signals():
            sig = self.load_signal(signal_name)
            info[signal_name] = len(sig)
        
        return info


def load_latent_data(latent_dim: int = 8, n_train: int = 600) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Quick loader for most common use case.
    
    Returns
    -------
    train, test_bkg, test_sig : arrays
    """
    loader = LatentDataLoader(latent_dim=latent_dim)
    data = loader.load_train_test_split(n_train=n_train)
    return data['train'], data['test_bkg'], data['test_sig']
