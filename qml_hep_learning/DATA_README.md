# Data Guide: LHC Anomaly Detection Datasets

## Current Data: Preprocessed Latent Representations

### What You Have

Located in: `../latent-ad-qml/QML_paper_data/`

The paper's authors provide **pre-encoded latent space representations** - the output of their trained autoencoder applied to raw LHC collision data.

```
QML_paper_data/
├── latent4/     # 4D latent space (2 qubits max)
├── latent8/     # 8D latent space (4 qubits max) ✓ START HERE
├── latent16/    # 16D latent space (8 qubits max)
└── latent32/    # 32D latent space (16 qubits max)
```

### File Structure (Example: latent8/)

Each folder contains:

| Filename | Description | Size | Samples |
|----------|-------------|------|---------|
| `latentrep_QCD_sig.h5` | QCD background (Standard Model) | ~88 MB | ~100k events |
| `latentrep_RSGraviton_WW_NA_35.h5` | Narrow RS Graviton 3.5 TeV signal | ~1-10 MB | ~1-10k events |
| `latentrep_RSGraviton_WW_BR_15.h5` | Broad RS Graviton 1.5 TeV signal | ~1-10 MB | ~1-10k events |
| `latentrep_AtoHZ_to_ZZZ_35.h5` | A→HZ→ZZZ 3.5 TeV signal | ~1-10 MB | ~1-10k events |
| `latentrep_QCD_sig_testclustering.h5` | Test set for clustering algorithms | varies | varies |

### HDF5 File Format

```python
import h5py

with h5py.File('latentrep_QCD_sig.h5', 'r') as f:
    print(f.keys())  # ['latent_space']
    
    latent_vectors = f['latent_space'][:]
    # Shape: (N_events, latent_dim)
    # Example for latent8: (100000, 8)
```

**Data characteristics:**
- **No labels** - This is unsupervised anomaly detection
- **Normalized values** - Typical range: [-3, +3]
- **Dense representation** - No missing values or padding
- **Continuous features** - Float32 or Float64

---

## Physics Background

### What is This Data?

**Raw collision events** (not provided directly) contain:
- 700 particles per event
- Each particle: (pT, η, φ) - transverse momentum, pseudorapidity, azimuthal angle
- High-dimensional: 700 × 3 = 2100 features per event

**Autoencoder compression:**
```
Raw Event (2100D) → Autoencoder → Latent Vector (4D/8D/16D/32D)
```

### Signal Types (Anomalies)

#### 1. RSGraviton_WW_NA_35
- **Physics:** Narrow Randall-Sundrum graviton decaying to W boson pairs
- **Mass:** 3.5 TeV (very heavy particle)
- **Signature:** Two high-energy W bosons → distinctive jet pattern
- **Difficulty:** Moderate (clear resonance peak)

#### 2. RSGraviton_WW_BR_15
- **Physics:** Broad Randall-Sundrum graviton (wider resonance)
- **Mass:** 1.5 TeV (lighter than NA)
- **Signature:** Similar to NA but broader mass distribution
- **Difficulty:** Hard (resonance less distinct)

#### 3. AtoHZ_to_ZZZ_35
- **Physics:** Heavy scalar A decaying via Higgs to triple Z bosons
- **Mass:** 3.5 TeV
- **Signature:** Complex final state with 3 Z bosons
- **Difficulty:** Hard (multi-step decay, complex topology)

### Background (QCD)
- **Standard Model QCD multijet production**
- **Most common process at LHC**
- **"Normal" events that quantum ML must learn as baseline**

---

## Alternative & Extended Datasets

### 1. LHC Olympics 2020 R&D Dataset (RAW DATA)

**If you want to train your own autoencoder:**

**Source:** https://zenodo.org/records/2629073

**Download:**
```bash
wget https://zenodo.org/records/2629073/files/events_anomalydetection.h5
# OR use browser: 2.8 GB file
```

**Contents:**
- **1.1M total events** (1M QCD background + 100k W'→XY signal)
- **Raw particle data:** (pT, η, φ) for up to 700 particles per event
- **Format:** HDF5 with truth labels for development
- **Structure:**
  ```python
  events = pd.read_hdf('events_anomalydetection.h5')
  # Shape: (1100000, 2101)
  # Last column: truth bit (0=background, 1=signal)
  # First 2100 columns: 700 particles × 3 coordinates
  ```

**Physics:**
- Background: QCD dijet events
- Signal: W' → XY with mW'=3.5 TeV, mX=500 GeV, mY=100 GeV
- Fat-jet (R=1.0) trigger with pT > 1.2 TeV
- Pythia8 + Delphes 3.4.1 simulation

**Preprocessing needed:**
1. Reshape to (N_events, 700, 3)
2. Remove zero-padded particles
3. Normalize features
4. Train autoencoder (see [Preprocessing Guide](#preprocessing-pipeline))

---

### 2. LHC Olympics 2020 Challenge Dataset

**Source:** https://zenodo.org/records/4536624

**Contents:**
- **Black Box 1, 2, 3:** 1M events each with hidden signals
- **Background sample:** 1M QCD dijet events
- **Format:** Pandas DataFrame in compressed h5

**Use case:** Test anomaly detection on truly blind data

---

### 3. CMS Open Data (Advanced)

**Source:** http://opendata.cern.ch/

**Real LHC data from CMS experiment**

**Pros:**
- Actual experimental data
- Multiple years (2010, 2011, 2012, 2015, 2016)
- Various physics processes

**Cons:**
- Large scale (TB)
- Complex ROOT format
- Requires significant preprocessing
- Need domain expertise

**Recommended tools:**
- `uproot` - Read ROOT files in Python
- `awkward` - Handle jagged arrays (variable particle counts)
- `coffea` - High-level analysis framework

---

### 4. Synthetic Data for Testing

**For rapid prototyping and debugging:**

```python
# src/synthetic_data.py
import numpy as np

def generate_synthetic_jets(n_events=10000, n_features=8, seed=42):
    """
    Generate toy dataset mimicking LHC kinematics.
    
    Background: Gaussian clusters
    Signal: Separated Gaussian with different mean
    """
    np.random.seed(seed)
    
    # Background: centered at origin
    background = np.random.normal(0, 1, (n_events, n_features))
    
    # Signal: shifted mean and narrower spread
    signal = np.random.normal(1.5, 0.7, (n_events // 10, n_features))
    
    return background, signal
```

---

## Preprocessing Pipeline

### Step 1: Raw Data to Autoencoder Input

**If starting from LHC Olympics raw data:**

```python
# preprocess_raw.py
import h5py
import numpy as np
import pandas as pd

def load_and_reshape(file_path):
    """Load raw data and reshape to (N, 700, 3)."""
    events = pd.read_hdf(file_path)
    
    # Separate features and labels
    truth_labels = events.iloc[:, -1].values  # Last column
    particle_data = events.iloc[:, :-1].values  # First 2100 columns
    
    # Reshape: (N, 2100) -> (N, 700, 3)
    particle_data = particle_data.reshape(-1, 700, 3)
    
    return particle_data, truth_labels

def normalize_features(data):
    """
    Normalize each feature dimension.
    
    Features: [pT, eta, phi]
    - pT: log-scale and standardize
    - eta: already ~ [-5, 5], standardize
    - phi: periodic [-π, π], use sin/cos encoding OR standardize
    """
    # Log-transform pT (first coordinate)
    data[:, :, 0] = np.log1p(data[:, :, 0])  # log(1 + pT)
    
    # Standardize all features
    mean = data.mean(axis=(0, 1), keepdims=True)
    std = data.std(axis=(0, 1), keepdims=True)
    data = (data - mean) / (std + 1e-8)
    
    return data, mean, std

# Usage:
particles, labels = load_and_reshape('events_anomalydetection.h5')
particles_norm, mean, std = normalize_features(particles)

# Save for autoencoder training
np.save('preprocessed_particles.npy', particles_norm)
np.save('preprocessing_params.npz', mean=mean, std=std)
```

---

### Step 2: Train Autoencoder (PyTorch)

**Architecture from paper (CNN-based):**

```python
# train_autoencoder.py
import torch
import torch.nn as nn

class ParticleAutoencoder(nn.Module):
    """
    Convolutional autoencoder for jet data.
    Input: (batch, 700, 3) - particles × features
    Output: (batch, latent_dim) - compressed representation
    """
    def __init__(self, latent_dim=8):
        super().__init__()
        
        # Encoder: Conv1D to capture particle patterns
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=5, padding=2),  # (batch, 3, 700) -> (batch, 32, 700)
            nn.ReLU(),
            nn.MaxPool1d(2),  # -> (batch, 32, 350)
            
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),  # -> (batch, 64, 175)
            
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # -> (batch, 128, 1)
            
            nn.Flatten(),  # -> (batch, 128)
            nn.Linear(128, latent_dim)  # -> (batch, latent_dim)
        )
        
        # Decoder: Mirror architecture
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            # ... (expand back to (batch, 700, 3))
        )
    
    def forward(self, x):
        # x: (batch, 700, 3)
        x = x.permute(0, 2, 1)  # -> (batch, 3, 700) for Conv1D
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

# Training loop
model = ParticleAutoencoder(latent_dim=8)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

for epoch in range(100):
    for batch in dataloader:
        x_recon, z = model(batch)
        loss = criterion(x_recon, batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Save encoder for inference
torch.save(model.encoder.state_dict(), 'encoder_latent8.pth')
```

---

### Step 3: Generate Latent Representations

```python
# generate_latent.py
import torch
import h5py
import numpy as np

def generate_latent_space(encoder, data, batch_size=1024):
    """Apply encoder to full dataset."""
    encoder.eval()
    latent_vectors = []
    
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = torch.tensor(data[i:i+batch_size], dtype=torch.float32)
            z = encoder(batch.permute(0, 2, 1))
            latent_vectors.append(z.cpu().numpy())
    
    return np.vstack(latent_vectors)

# Load trained encoder
encoder = ParticleAutoencoder(latent_dim=8).encoder
encoder.load_state_dict(torch.load('encoder_latent8.pth'))

# Load preprocessed data
data = np.load('preprocessed_particles.npy')

# Generate latent representations
latent = generate_latent_space(encoder, data)

# Save in same format as paper's data
with h5py.File('latentrep_custom.h5', 'w') as f:
    f.create_dataset('latent_space', data=latent)

print(f"Generated latent space: {latent.shape}")
```

---

## Dataset Recommendations by Use Case

### 1. Learning QML Basics (YOU ARE HERE)
**Use:** Paper's preprocessed `latent8/` data
- **Pros:** Ready to use, focus on quantum ML
- **Cons:** Can't modify autoencoder

### 2. Full Pipeline Development
**Use:** LHC Olympics R&D dataset
- **Pros:** Control full pipeline, learn preprocessing
- **Cons:** 1-2 weeks additional work

### 3. Research / Novel Architectures
**Use:** CMS Open Data
- **Pros:** Real experimental data, publication-worthy
- **Cons:** Requires HEP expertise, large scale

### 4. Rapid Prototyping
**Use:** Synthetic data generator
- **Pros:** Instant generation, controllable properties
- **Cons:** Not realistic physics

---

## Data Size Considerations

### Computational Requirements

| Dataset | Size | Samples | Training Time (Autoencoder) | Latent Generation |
|---------|------|---------|----------------------------|-------------------|
| Paper's latent8 | 88 MB | 100k | N/A (pre-done) | N/A |
| LHC Olympics R&D | 2.8 GB | 1.1M | 2-4 hours (GPU) | 30 min |
| LHC Olympics Full | ~10 GB | 4M | 8-12 hours (GPU) | 2 hours |
| CMS Open Data | ~1 TB | ~100M | Days (multi-GPU) | Days |

### Quantum Kernel Computation Scaling

For quantum SVM with N training samples:
- **Kernel matrix:** N² quantum circuits
- **Time (GPU):**
  - N=200: ~30 min
  - N=600: ~2-3 hours
  - N=2000: ~1 day
- **Time (CPU):** 10-50x slower

**Recommendation:** Start with N=200-600 for quantum experiments.

---

## Creating Your Own Signal Datasets

### Option 1: Use MadGraph + Pythia + Delphes

**For custom new physics signals:**

1. **MadGraph5:** Generate parton-level events
2. **Pythia8:** Hadronization and showering  
3. **Delphes:** Detector simulation
4. **Your code:** Preprocess and encode

**Example:** Generate leptoquark signal
```bash
# In MadGraph
generate p p > lq lq~
output my_leptoquark
launch my_leptoquark
# ... follow prompts
```

### Option 2: Modify Existing Signals

**Vary signal parameters:**
- Mass: 1 TeV, 2 TeV, 3.5 TeV, 5 TeV
- Width: Narrow (NA) vs Broad (BR)
- Decay modes: Different final states

---

## Quality Checks for New Data

Before using new latent representations:

```python
# check_latent_quality.py
import h5py
import numpy as np

def check_latent_data(file_path):
    """Verify latent space quality."""
    with h5py.File(file_path, 'r') as f:
        data = f['latent_space'][:]
    
    print(f"Shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    print(f"Value range: [{data.min():.3f}, {data.max():.3f}]")
    print(f"Mean: {data.mean(axis=0)}")
    print(f"Std: {data.std(axis=0)}")
    
    # Check for NaNs or Infs
    assert not np.isnan(data).any(), "Found NaN values!"
    assert not np.isinf(data).any(), "Found Inf values!"
    
    # Check dimensionality matches expectation
    assert data.shape[1] in [4, 8, 16, 32], f"Unexpected latent dim: {data.shape[1]}"
    
    print("✓ Data quality checks passed")

# Run on all files
check_latent_data('latentrep_QCD_sig.h5')
check_latent_data('latentrep_RSGraviton_WW_NA_35.h5')
```

---

## Summary

### You Have (Right Now)
✓ Preprocessed latent space (latent8/)
✓ Multiple signal types for testing
✓ Ready for quantum ML experiments

### You Can Get (If Needed)
- Raw LHC Olympics data (2.8 GB) for full pipeline
- Other signal types from paper's repository
- CMS open data for research

### You Can Generate
- Synthetic data for debugging
- Custom signals with MadGraph pipeline
- Modified versions of existing datasets

### Recommended Next Steps
1. **Start:** Use paper's latent8/ data (notebooks 00-02)
2. **Experiment:** Try different signals and training sizes (notebook 03)
3. **Optional:** Download LHC Olympics for autoencoder training
4. **Advanced:** Generate custom signals with MadGraph

---

## References

1. **Paper's Data:** https://zenodo.org/records/7673769
2. **LHC Olympics R&D:** https://zenodo.org/records/2629073
3. **LHC Olympics Challenge:** https://zenodo.org/records/4536624
4. **CMS Open Data:** http://opendata.cern.ch/
5. **MadGraph:** https://launchpad.net/mg5amcnlo
6. **Pythia8:** https://pythia.org/
7. **Delphes:** https://cp3.irmp.ucl.ac.be/projects/delphes
