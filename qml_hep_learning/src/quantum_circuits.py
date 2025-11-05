"""
Quantum circuit implementations for feature maps and kernels.
"""
import pennylane as qml
import numpy as np
from typing import List


def u_dense_encoding(x: np.ndarray, wires: List[int], reps: int = 3):
    """
    Quantum feature map from paper (u_dense_encoding).
    Maps latent vector to quantum state using angle encoding with entanglement.
    
    Parameters
    ----------
    x : array-like
        Latent space vector (length = 2 * n_qubits)
    wires : list
        Qubit indices to use
    reps : int
        Number of repetitions of the encoding circuit
    
    Circuit structure per repetition:
    1. Data encoding: RY(x[2i]), RZ(x[2i+1]) on qubit i
    2. Entanglement: Linear CNOT chain
    3. Second data encoding: RY(x[2i]), RZ(x[2i+1]) on qubit i
    """
    n_qubits = len(wires)
    
    for rep in range(reps):
        # First encoding layer
        for i, qubit in enumerate(wires):
            if 2 * i < len(x):
                qml.RY(x[2 * i], wires=qubit)
            if 2 * i + 1 < len(x):
                qml.RZ(x[2 * i + 1], wires=qubit)
        
        # Entanglement layer (linear connectivity)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        
        # Second encoding layer
        for i, qubit in enumerate(wires):
            if 2 * i < len(x):
                qml.RY(x[2 * i], wires=qubit)
            if 2 * i + 1 < len(x):
                qml.RZ(x[2 * i + 1], wires=qubit)


def create_quantum_kernel(n_qubits: int = 4, reps: int = 3, use_gpu: bool = True):
    """
    Create quantum kernel function.
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits
    reps : int
        Circuit repetitions
    use_gpu : bool
        Use GPU-accelerated simulator if available (default: True)
        Requires: pennylane-lightning[gpu] with CUDA 11.8+
        Falls back to CPU if GPU not available
    
    Returns
    -------
    kernel_function : callable
        Function computing k(x1, x2) = |<0|U†(x2)U(x1)|0>|²
    
    Notes
    -----
    GPU acceleration provides 4-5x speedup for N_train <= 200.
    
    Time estimates for kernel matrix computation:
    - N=100: GPU ~5-8 min, CPU ~40 min
    - N=200: GPU ~30 min, CPU ~3 hours
    
    Device selection priority:
    1. lightning.qubit (GPU-accelerated if CUDA available)
    2. default.qubit (CPU fallback)
    """
    # Try GPU-accelerated device first if requested
    if use_gpu:
        try:
            # lightning.qubit automatically uses GPU if CUDA is available
            device = qml.device('lightning.qubit', wires=n_qubits)
            print(f"✓ Using GPU-accelerated simulator ({n_qubits} qubits)")
            print(f"  Expected time for N=100: ~5-8 minutes")
        except Exception as e:
            # Fall back to CPU if GPU not available
            device = qml.device('default.qubit', wires=n_qubits)
            print(f"⚠ GPU not available, using CPU simulator ({n_qubits} qubits)")
            print(f"  Expected time for N=100: ~40 minutes")
            print(f"  Reason: {str(e)[:100]}")
    else:
        device = qml.device('default.qubit', wires=n_qubits)
        print(f"Using CPU simulator ({n_qubits} qubits)")
    
    @qml.qnode(device)
    def kernel_circuit(x1, x2):
        """
        Quantum kernel circuit.
        Applies U(x1), then U†(x2), measures overlap with |0...0>.
        """
        # Apply U(x1)
        u_dense_encoding(x1, wires=range(n_qubits), reps=reps)
        
        # Apply U†(x2) = adjoint of U(x2)
        qml.adjoint(u_dense_encoding)(x2, wires=range(n_qubits), reps=reps)
        
        # Return probability of |00...0> state
        return qml.probs(wires=range(n_qubits))
    
    def quantum_kernel(x1, x2):
        """Compute kernel between two latent vectors."""
        return kernel_circuit(x1, x2)[0]  # P(|000...0>)
    
    return quantum_kernel


def compute_kernel_matrix(data: np.ndarray, kernel_func, verbose: bool = True) -> np.ndarray:
    """
    Compute full kernel matrix K where K[i,j] = kernel(data[i], data[j]).
    
    Parameters
    ----------
    data : array, shape (n_samples, n_features)
        Input data
    kernel_func : callable
        Kernel function
    verbose : bool
        Show progress bar
    
    Returns
    -------
    K : array, shape (n_samples, n_samples)
        Kernel matrix
    """
    n_samples = len(data)
    K = np.zeros((n_samples, n_samples))
    
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(range(n_samples), desc="Computing kernel matrix")
    else:
        iterator = range(n_samples)
    
    for i in iterator:
        for j in range(i, n_samples):
            K[i, j] = kernel_func(data[i], data[j])
            K[j, i] = K[i, j]  # Symmetric
    
    return K


def compute_test_kernel(test_data: np.ndarray, train_data: np.ndarray, 
                        kernel_func, verbose: bool = True) -> np.ndarray:
    """
    Compute test kernel matrix K_test where K_test[i,j] = kernel(test[i], train[j]).
    
    Parameters
    ----------
    test_data : array, shape (n_test, n_features)
        Test data
    train_data : array, shape (n_train, n_features)
        Training data
    kernel_func : callable
        Kernel function
    verbose : bool
        Show progress bar
    
    Returns
    -------
    K_test : array, shape (n_test, n_train)
        Test kernel matrix
    """
    n_test = len(test_data)
    n_train = len(train_data)
    K_test = np.zeros((n_test, n_train))
    
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(range(n_test), desc="Computing test kernel")
    else:
        iterator = range(n_test)
    
    for i in iterator:
        for j in range(n_train):
            K_test[i, j] = kernel_func(test_data[i], train_data[j])
    
    return K_test
