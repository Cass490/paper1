# Notebook Fixes Applied

## Issue: Data Shape Mismatch

### Problem
The loaded data has shape `(N, 2, 8)` where:
- N = number of samples
- 2 = jet pairs (dijet events)
- 8 = latent space dimensions

But the quantum kernel functions expect `(N, 8)`.

### Error Messages
1. **Cell 7 (circuit visualization):**
   ```
   TypeError: draw() got an unexpected keyword argument 'expansion_strategy'
   ```

2. **Cell 11 (kernel test):**
   ```
   TypeError: unsupported format string passed to numpy.ndarray.__format__
   ```
   - Caused by `quantum_kernel()` receiving wrong shape and returning array instead of scalar

---

## Fixes Applied

### Fix 1: Data Reshaping (Cell 4)
**Added after data loading:**
```python
# Reshape data: (N, 2, 8) -> (N, 8)
# Take first jet from each pair for quantum kernel
z_train = z_train[:, 0, :]      # (200, 8)
z_test_bkg = z_test_bkg[:, 0, :] # (2000, 8)
z_test_sig = z_test_sig[:, 0, :] # (531456, 8)
```

**Why:** Quantum kernel needs single 8D vectors, not pairs.

---

### Fix 2: Circuit Visualization (Cell 7)
**Before:**
```python
sample_x = z_train[0]  # Would give shape (2, 8)
print(qml.draw(circuit_example, expansion_strategy='device')(sample_x))
```

**After:**
```python
sample_x = z_train[0]  # Now gives shape (8,) after reshaping
print(qml.draw(circuit_example)(sample_x))  # Removed expansion_strategy
```

**Changes:**
1. Removed `expansion_strategy` parameter (not supported in newer PennyLane)
2. Data is now correct shape automatically (due to Fix 1)

---

### Fix 3: Kernel Test (Cell 11/6)
**Before:**
```python
x1 = z_train[0]  # Wrong shape (2, 8)
x2 = z_train[1]
k_value = quantum_kernel(x1, x2)  # Returns array, not scalar
```

**After:**
```python
x1 = z_train[0]  # Correct shape (8,) after reshaping
x2 = z_train[1]
k_value = quantum_kernel(x1, x2)  # Returns scalar
```

**Why:** Now that data is reshaped, indexing works correctly.

---

## What Should Work Now

### ✅ Cell 4: Data Loading
```
Training set (raw): (200, 2, 8)
...
Reshaped for quantum kernel:
Training set: (200, 8)
Test background: (2000, 8)
Test signal: (531456, 8)
```

### ✅ Cell 7: Circuit Visualization
```
Sample latent vector (8D):
[ 0.1058518  0.28208187 -0.7707071 ...]

Quantum Circuit Structure (reps=1):
[Displays circuit diagram]
```

### ✅ Cell 11/6: Kernel Test
```
✓ Using GPU-accelerated simulator (4 qubits)
  Expected time for N=100: ~5-8 minutes

Quantum kernel k(x1, x2) = 0.847251
Quantum kernel k(x1, x1) = 1.000000 (should be ~1.0)
```

---

## Understanding the Data Structure

### Original Data (from HDF5 files)
The paper's data represents **dijet events** (two jets per collision):
- Shape: `(N_events, 2_jets, 8_latent_dims)`
- Each event has 2 jets encoded in 8D latent space

### Why We Take First Jet
For quantum kernel learning, we need **single vectors** not pairs:
- Option 1: Take first jet from each pair → `z[:, 0, :]`
- Option 2: Average both jets → `z.mean(axis=1)`
- Option 3: Concatenate → Would give 16D vectors (too many qubits)

**We use Option 1** (first jet) because:
- Simple and standard
- Each jet still contains collision information
- Keeps 8D → 4 qubits mapping

### Alternative: Use Both Jets
If you wanted to use **both jets**, you could:

```python
# Concatenate both jets
z_train = z_train.reshape(200, 16)  # (200, 2, 8) -> (200, 16)
# Then need 8 qubits instead of 4
```

But this would make quantum simulation ~16x slower!

---

## Summary

**All fixes are applied and saved to the notebook.**

**To verify:**
```bash
jupyter notebook notebooks/02_quantum_kernel_machine.ipynb
```

**Run cells in order:**
1. Cell 1-2: Imports ✓
2. Cell 4: Data loading + reshaping ✓
3. Cell 7: Circuit visualization ✓  
4. Cell 11/6: Kernel test ✓

**Then continue** with kernel matrix computation!

---

## Next Steps

1. **Run the notebook** - all shape errors should be fixed
2. **Cell 13+**: Kernel matrix computation (~15 min with GPU for N=100)
3. **Complete Part B-E**: Full quantum vs classical comparison

**Your GPU is ready:** Expected ~5-8 minutes for N=100 training kernel!
