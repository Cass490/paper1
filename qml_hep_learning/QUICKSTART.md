# Quick Start Guide: QML for HEP Learning

## Setup

### Choose Your Path

**Path A: Minimal Learning Setup (RECOMMENDED)**
```bash
cd C:\Users\Priyanshi\QIRC\qml_hep_learning

# Install ONLY essential packages (no JAX, no GPU)
pip install numpy matplotlib scikit-learn h5py tqdm pennylane jupyter seaborn

# See MINIMAL_SETUP.md for complete guide
```
- ✓ Installs in 2 minutes
- ✓ ~200 MB dependencies
- ✓ Works on any laptop
- ✓ Sufficient for understanding paper with N_train ≤ 100

**Path B: Full Production Setup**
```bash
pip install -r requirements.txt

# Optional GPU acceleration (if you have CUDA GPU)
pip install pennylane-lightning[gpu]
```
- Takes 10-15 minutes
- ~2+ GB dependencies  
- For reproducing paper exactly (N_train=200-600)

### 2. Verify Installation

```bash
python -c "import pennylane as qml; import numpy as np; import h5py; print('All imports successful!')"
```

### 3. Check Data Availability

The preprocessed latent data should be at:
```
../latent-ad-qml/QML_paper_data/
├── latent8/    ← We'll use this
├── latent4/
├── latent16/
└── latent32/
```

---

## Learning Path (4 weeks, ~40 hours)

### Week 1: Understanding the Problem (5-10 hours)

**Day 1-2: Explore Data**
```bash
jupyter notebook notebooks/00_explore_latent_data.ipynb
```
- **Time:** 30-60 minutes
- **Goal:** Understand latent space structure
- **Output:** Visualization of signal vs background

**Day 3-5: Classical Baseline**
```bash
jupyter notebook notebooks/01_classical_baseline.ipynb
```
- **Time:** 2-3 hours
- **Goal:** Establish performance target
- **Output:** Classical AUC ~0.75-0.85

---

### Week 2-3: Quantum Kernel Machine (15-20 hours)

**Stage 1: Understand Circuits** (Day 1-2)
```bash
jupyter notebook notebooks/02_quantum_kernel_machine.ipynb
```
- Run Parts A-C
- **Time:** 3-4 hours
- **Goal:** Understand quantum feature maps

**Stage 2: Compute Kernels** (Day 3-5)
- **WARNING:** This takes HOURS
- Let it run overnight if needed
- **GPU:** ~30 min for N=200 training samples
- **CPU:** ~2-3 hours for N=200

**Stage 3: Compare Results** (Day 6-7)
- **Time:** 2-3 hours
- **Goal:** See quantum advantage
- **Expected:** 5-10% AUC improvement, 2-3x better background rejection

---

### Week 4: Experiments (10-15 hours)

Try different configurations:
- Training set sizes: 50, 100, 200, 400
- Different signals: RSGraviton, AtoHZ
- Circuit parameters: reps=1,2,3

---

## Key Checkpoints (MUST SAVE!)

After completing each stage, you should have:

1. **After Notebook 00:**
   - `results/latent_space_2d.png`
   - Understanding of data structure

2. **After Notebook 01:**
   - `checkpoints/classical_baseline.npz`
   - Classical AUC value (your target to beat)

3. **After Notebook 02 Part B:**
   - `checkpoints/quantum_kernel_train_n200.npy` ← CRITICAL!
   - This takes hours to compute, never delete!

4. **After Notebook 02 Part D:**
   - `checkpoints/quantum_kernel_test_bkg_n2000.npy`
   - `checkpoints/quantum_kernel_test_sig.npy`
   - These also take hours!

5. **After Notebook 02 Complete:**
   - `results/quantum_vs_classical_roc.png` ← THE MONEY PLOT
   - Quantum AUC > Classical AUC ✓

---

## Expected Results

### Classical Baseline
- **AUC:** ~0.75-0.85
- **Training time:** <10 seconds
- **Testing time:** <5 seconds

### Quantum Kernel (N=200)
- **AUC:** ~0.80-0.90 (5-10% better)
- **Training kernel time:** 30 min (GPU) or 2-3 hours (CPU)
- **Test kernel time:** Similar
- **Background rejection at 80% TPR:** 2-3x better than classical

---

## Troubleshooting

### GPU Not Detected
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

**If False:**
- Install CUDA Toolkit 11.8+
- Reinstall PyTorch with CUDA support
- Fallback: Use CPU (just slower)

### Kernel Computation Too Slow
- **Start smaller:** N=50 or N=100 training samples
- **Use GPU:** 10-100x speedup
- **Be patient:** This is the bottleneck, it's normal

### Memory Issues
- **Reduce test set size:** Use 1000 instead of 50000 background events
- **Batch computation:** Compute kernel in chunks (modify code)

### Import Errors
```bash
pip install --upgrade pennylane numpy matplotlib scikit-learn h5py
```

---

## Quick Validation (30 minutes)

To quickly verify everything works:

```python
# test_setup.py
import sys
sys.path.append('src')

from data_loader import LatentDataLoader
from quantum_circuits import create_quantum_kernel
import numpy as np

# Load small dataset
loader = LatentDataLoader(data_dir="../latent-ad-qml/QML_paper_data", latent_dim=8)
data = loader.load_train_test_split(n_train=10, n_test_bkg=10)

# Create quantum kernel
qkernel = create_quantum_kernel(n_qubits=4, reps=1, use_gpu=False)

# Test kernel computation (just 2 points)
x1, x2 = data['train'][0], data['train'][1]
k_value = qkernel(x1, x2)

print(f"✓ Data loading works")
print(f"✓ Quantum kernel works: k(x1,x2) = {k_value:.4f}")
print(f"✓ Setup successful!")
```

Run:
```bash
python test_setup.py
```

---

## Next Actions

1. **Right now:** Run `jupyter notebook` and open `00_explore_latent_data.ipynb`
2. **This week:** Complete notebooks 00 and 01
3. **Next week:** Start notebook 02 (plan for overnight kernel computation)
4. **By end of month:** Have full quantum vs classical comparison

---

## Success Criteria

You've succeeded if you can:
- ✓ Explain why quantum kernel differs from RBF kernel
- ✓ Draw a quantum feature map circuit
- ✓ Show ROC plot with quantum beating classical
- ✓ Describe when quantum advantage appears (small N, high TPR)

**Goal is understanding, not perfect numbers!**
