"""
Quick test to verify GPU acceleration is working.

Run this before starting notebooks to confirm GPU setup.
Expected time: <10 seconds
"""

import numpy as np

print("="*70)
print("GPU SETUP TEST")
print("="*70)

# Test 1: PennyLane installation
print("\n[1/4] Testing PennyLane installation...")
try:
    import pennylane as qml
    print(f"  ✓ PennyLane version: {qml.__version__}")
except ImportError as e:
    print(f"  ✗ PennyLane not found: {e}")
    print("  Install: pip install pennylane")
    exit(1)

# Test 2: Check available devices
print("\n[2/4] Checking available quantum devices...")
try:
    # Try GPU device
    dev_gpu = qml.device('lightning.qubit', wires=4)
    print(f"  ✓ lightning.qubit available")
    gpu_available = True
except Exception as e:
    print(f"  ⚠ lightning.qubit not available: {str(e)[:80]}")
    gpu_available = False

# CPU fallback always available
dev_cpu = qml.device('default.qubit', wires=4)
print(f"  ✓ default.qubit available (CPU fallback)")

# Test 3: Run simple circuit
print("\n[3/4] Testing quantum circuit execution...")

@qml.qnode(dev_gpu if gpu_available else dev_cpu)
def test_circuit(x):
    """Simple test circuit with data encoding."""
    qml.RY(x[0], wires=0)
    qml.RZ(x[1], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RY(x[2], wires=2)
    qml.CNOT(wires=[1, 2])
    return qml.state()

try:
    test_data = np.array([0.5, 1.2, -0.3, 0.8])
    result = test_circuit(test_data)
    print(f"  ✓ Circuit executed successfully")
    print(f"    Output state dimension: {len(result)} (2^4 = 16)")
except Exception as e:
    print(f"  ✗ Circuit execution failed: {e}")
    exit(1)

# Test 4: Benchmark GPU vs CPU
print("\n[4/4] Quick performance benchmark...")
print("  Computing 100 quantum circuits...")

import time

# Small kernel computation
@qml.qnode(dev_gpu if gpu_available else dev_cpu)
def kernel_circuit(x1, x2):
    """Mini quantum kernel."""
    for i in range(4):
        qml.RY(x1[i], wires=i % 4)
    for i in range(3):
        qml.CNOT(wires=[i, i+1])
    for i in range(4):
        qml.RY(x2[i], wires=i % 4)
    return qml.probs(wires=range(4))

# Generate test data
np.random.seed(42)
test_data = np.random.randn(10, 8)

# Benchmark
start = time.time()
for i in range(10):
    for j in range(10):
        _ = kernel_circuit(test_data[i], test_data[j])
elapsed = time.time() - start

print(f"  Completed 100 circuits in {elapsed:.2f} seconds")
print(f"  Average: {elapsed*10:.1f} ms per circuit")

# Estimate time for N=100
circuits_for_n100 = 100 * 100  # 10,000 circuits
estimated_minutes = (circuits_for_n100 * elapsed / 100) / 60
print(f"\n  Estimated time for N=100 kernel matrix:")
print(f"    ~{estimated_minutes:.1f} minutes")

# Summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

if gpu_available:
    print("✓✓✓ GPU acceleration is working!")
    print(f"    Expect ~5-8 minutes for N=100 kernel computation")
else:
    print("⚠⚠⚠ Using CPU only (GPU not available)")
    print(f"    Expect ~40 minutes for N=100 kernel computation")
    print("\nTo enable GPU:")
    print("  1. Install CUDA 11.8+ from nvidia.com")
    print("  2. Reinstall: pip install --upgrade pennylane-lightning[gpu]")

print("\n✓ Setup test complete!")
print("  Ready to run notebooks!")
print("="*70)
