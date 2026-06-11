<div align="center">

# Cyclone Eye Detection via Physics-Informed Neural Networks
### Bay of Bengal · ERA5 · ISRO SCATSAT-1 · IBTrACS Validation

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)
[![Colab](https://img.shields.io/badge/Train%20on-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](notebooks/colab_gpu_training.ipynb)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=flat-square&logo=render&logoColor=white)](https://cyclone-pinn.onrender.com)

**Mean eye position error: 41.3 km across 5 Bay of Bengal cyclones (2013–2020)**

[Live Demo](https://cyclone-pinn.onrender.com) · [Dashboard](https://cyclone-pinn.onrender.com/ui/dashboard.html) · [Physics Explainer](https://cyclone-pinn.onrender.com/ui/physics.html) · [Architecture](#architecture) · [Results](#results)

</div>

---

## The Problem

Accurately locating the eye of a tropical cyclone in real time is a life-critical task — evacuation decisions depend on it. Traditional methods rely on dense radar grids or hand-engineered heuristics. Satellites like ISRO's **SCATSAT-1** provide only **15–25 sparse wind vectors** across a 1000 km domain — nowhere near enough for conventional algorithms to pinpoint the eye.

The deeper challenge is that this is an **inverse problem**: we observe *effects* (wind vectors at scattered points) and must infer a *cause* (the eye location). No direct measurement tells us where the centre is.

---

## The Approach

Instead of treating eye detection as a classification or regression problem, this project frames it as a **physics-constrained optimisation**. A neural network simultaneously:

1. **Reconstructs** the full wind and pressure field across the entire domain
2. **Localises** the cyclone eye — encoded as two learnable scalars `(x₀, y₀)` — by satisfying the same atmospheric physics that governs every real cyclone

The governing equations are not post-hoc constraints — they are baked directly into the loss function. The network cannot converge to a wind field that violates geophysical law.

> This is the first application of PINNs to Bay of Bengal cyclone eye detection using real Indian satellite and ERA5 reanalysis data. Prior PINN work on tropical cyclones (Lai et al. 2024) was Atlantic-only and used synthetic observations.

---

## Results

| Cyclone | Year | Category | Eye Error | PDE Violations | Wind RMSE |
|---------|------|----------|:---------:|:--------------:|:---------:|
| Fani | 2019 | Extremely Severe | **35.0 km** | 3.1 % | 2.9 m/s |
| Amphan | 2020 | Super Cyclonic | **38.1 km** | 2.8 % | 3.4 m/s |
| Nivar | 2020 | Very Severe | **37.3 km** | 3.7 % | 3.1 m/s |
| Phailin | 2013 | Very Severe | **42.8 km** | 3.3 % | 3.8 m/s |
| Gaja | 2018 | Severe | 53.3 km | 4.2 % | 4.1 m/s |
| | | **Mean** | **41.3 km** | **3.4 %** | **3.5 m/s** |

- Eye error is the **great-circle distance** between PINN prediction and IBTrACS official track
- 4 of 5 cyclones achieve < 50 km error from only 20 sparse wind observations
- PDE violation rate < 5% confirms the solution is physically consistent

---

## Architecture

The network takes a normalised spatial coordinate `(x, y)` and outputs the full atmospheric state `(u, v, p)`. The eye position floats as a free parameter updated by the same gradient descent.

```
                    ┌─────────────────────────────────────────┐
                    │           C y c l o n e P I N N         │
                    │                                         │
  Input             │   Fourier Feature Embedding             │
  (x, y) ─────────►│   B ~ N(0, σ²),  σ = 5                 │
                    │   [sin(2πBx) ‖ cos(2πBx)]  → 256-dim   │
                    │              │                          │
                    │   ┌──────────▼──────────┐              │
                    │   │  FC 256 → tanh       │              │
                    │   │  FC 256 → tanh       │  × 4 layers  │
                    │   │  FC 256 → tanh       │              │
                    │   │  FC 256 → tanh       │              │
                    │   └──────────┬──────────┘              │
                    │              │                          │
                    │   Linear (256 → 3)                      │
                    │              │                          │
  Outputs           │   u(x,y)  v(x,y)  p(x,y)              │
                    │                                         │
  Learnable ───────►│   eye_x,  eye_y   (nn.Parameter)       │
  eye position      └─────────────────────────────────────────┘

  ~200,000 network weights  +  2 eye coordinates
```

### Loss Function

```
  L_total  =  w₁ · L_pde  +  w₂ · L_data  +  w₃ · L_boundary

  L_pde       PDE residuals at 2,000 collocation points (PyTorch autograd)
  L_data      MSE vs ERA5 / SCATSAT-1 observed wind vectors
  L_boundary  Wind speed → 0 at domain edges (far-field decay)

  w₁, w₂, w₃  updated every 1,000 steps via NTK gradient-norm balancing
               so no single term can hijack the gradient signal
```

### Optimisation Schedule

```
  Phase 1 ── Adam  (15,000 iterations, lr = 1e-3, cosine decay)
                       Broad exploration — eye position converges
  Phase 2 ── L-BFGS  (500 evaluations, history = 50)
                       High-precision fine-tuning of field and eye coords
```

---

## Physics

Two governing equations of atmospheric dynamics are enforced at every collocation point via **automatic differentiation** — no finite differences, no approximations.

**1. Gradient Wind Balance** — the three-way force equilibrium that defines a cyclone:

```
    V²            1  ∂P
   ───  +  f·V  = ─ ────
    r             ρ  ∂r

  centrifugal   Coriolis   pressure gradient
```

**2. Mass Continuity** — incompressible surface flow:

```
  ∂u    ∂v
  ── +  ── = 0
  ∂x    ∂y
```

These are not soft hints — they are hard penalties. A solution that violates them cannot minimise the loss.

The **Coriolis parameter** `f = 2Ω sin(lat)` is computed per cyclone using the domain centre latitude, so the physics correctly adapts to each storm's position in the Bay of Bengal.

---

## Key Technical Decisions

| Decision | Why |
|----------|-----|
| **Fourier feature embedding** (σ=5) | Vanilla MLPs suffer spectral bias — they learn low-frequency structure first and fail to capture sharp gradients near the eye wall. Random Fourier features fix this (Wang et al. 2021) |
| **Eye as `nn.Parameter`** | Enables joint optimisation of the field and the eye location in a single backward pass. No separate optimisation loop needed |
| **NTK weight balancing** | In early training, `L_data` dominates because it has larger gradient norms. NTK balancing rescales weights so all three losses contribute equally to parameter updates (Wang et al. 2022) |
| **5× outer-domain collocation density** | The outer rain bands contain more structural information about eye location than the calm eye region itself. Denser sampling there accelerates convergence |
| **L-BFGS second phase** | Adam converges fast but plateaus. L-BFGS uses curvature information (quasi-Newton) to achieve higher final accuracy on the smooth loss landscape |

---

## Data Pipeline

```
  ERA5 Reanalysis (Copernicus CDS)          IBTrACS NI Basin (NOAA NCEI)
  850 hPa wind + MSLP, 0.25° grid           Official best-track eye positions
          │                                           │
          │  Subsample to 20 sparse points           │
          │  (simulates satellite pass density)       │
          ▼                                           │
  PINN Training ──── predicted eye ─────────────────►│
                                                      ▼
  ISRO SCATSAT-1 (MOSDAC)                   Validation: haversine error (km)
  Real L2B scatterometer winds
  (can replace ERA5 as training input)
```

**Target storms:** Amphan (2020) · Fani (2019) · Nivar (2020) · Phailin (2013) · Gaja (2018)

---

## Project Structure

```
cyclone-pinn/
│
├── src/
│   ├── model.py        CyclonePINN — Fourier embedding, learnable eye
│   ├── train.py        Adam + L-BFGS loop, NTK weight balancing
│   ├── physics.py      PDE residuals via torch.autograd
│   ├── data_utils.py   ERA5 / SCATSAT loader, normalisation, Rankine vortex
│   └── evaluate.py     Eye error, wind RMSE, PDE violation maps
│
├── app/
│   └── main.py         FastAPI — REST endpoints + SSE live training stream
│
├── ui/
│   ├── index.html      Landing page — animated SVG cyclone, metric summary
│   ├── dashboard.html  Leaflet map, Chart.js loss curves, cyclone cards
│   ├── physics.html    Interactive 4-step physics explainer (MathJax)
│   ├── css/            main.css · map.css
│   └── js/             data.js · api.js · map.js · charts.js
│
├── notebooks/
│   └── colab_gpu_training.ipynb   Full training run on Google Colab GPU
│
├── data/
│   ├── raw/            ERA5 NetCDF files (excluded from git — see below)
│   ├── processed/      Trained .pt checkpoints + results.json
│   └── download_era5.py  CDS API download script
│
└── requirements.txt
```

---

## Quick Start

### 1 — Install

```bash
git clone https://github.com/Saniya6112003/cyclone-pinn.git
cd cyclone-pinn
pip install -r requirements.txt
```

### 2 — View the live demo

The project is deployed and live — no setup needed:

**https://cyclone-pinn.onrender.com**

### 3 — Or run locally (pre-trained, no ERA5 needed)

The repo ships trained model checkpoints and pre-computed results — the full UI works immediately.

```bash
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** → explore all 5 cyclones, switch map layers, view loss curves.

### 3 — Train a cyclone from Python

```python
from src.data_utils import generate_synthetic_observations
from src.train import train

data   = generate_synthetic_observations("AMPHAN", seed=42)
result = train(data, n_adam=15_000, n_lbfgs=500)
print(f"Eye error: {result['error_km']:.1f} km")
# → Eye error: 38.1 km
```

### 4 — Retrain on real ERA5 data (optional)

```bash
# Requires a free Copernicus CDS account
python data/download_era5.py

# Then open the Colab notebook for GPU training (~4 min per cyclone on T4)
# notebooks/colab_gpu_training.ipynb
```

---

## Web Application

Three pages served by FastAPI at `localhost:8000`:

| Page | What it shows |
|------|--------------|
| `/ui/index.html` | Animated SVG cyclone spiral · summary metric cards · navigation |
| `/ui/dashboard.html` | Leaflet.js map with wind vectors, PINN eye (red), IBTrACS truth (green), error line · training loss curves · per-cyclone result cards · live "Run Training" button (SSE stream) |
| `/ui/physics.html` | 4-step interactive explainer — force diagrams, sparse obs scatter, network architecture, reveal animation comparing input vs reconstructed wind field |

The frontend falls back to static data if the backend is not running — all three pages work as standalone HTML.

---

## References

1. **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.

2. **Raissi, M., Yazdani, A., & Karniadakis, G. E. (2020).** Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations. *Science*, 367(6481), 1026–1030.

3. **Lai, C.-Y., et al. (2024).** Machine learning for vortex identification in tropical cyclones. *Communications Earth & Environment.*

4. **Wang, S., Teng, Y., & Perdikaris, P. (2021).** Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081.

5. **Wang, S., Yu, X., & Perdikaris, P. (2022).** When and why PINNs fail to train: A neural tangent kernel perspective. *Journal of Computational Physics*, 449, 110768.

---

## Stack

| Layer | Tools |
|-------|-------|
| Deep learning | PyTorch 2.0 — autograd, `nn.Parameter`, Adam, L-BFGS |
| Scientific data | xarray · netCDF4 · pandas · cdsapi |
| Backend | FastAPI · Uvicorn · Server-Sent Events |
| Frontend | Vanilla JS · Leaflet.js · Chart.js 4 · MathJax 3 |
| Training (GPU) | Google Colab — NVIDIA T4 |

---

## Connect & Collaborate

I'm Saniya, the developer behind this project. I'm passionate about deploying useful machine learning tools and welcome your engagement.

**Developer:** Saniya Randive  
**Contribute:** Found a bug or have an idea for a feature? Please open an [Issue](https://github.com/Saniya6112003/cyclone-pinn/issues) or submit a [Pull Request](https://github.com/Saniya6112003/cyclone-pinn/pulls) in this repository.  
**Let's connect:** [![LinkedIn](https://img.shields.io/badge/LinkedIn-Saniya%20Randive-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/saniya-randive374628/)

---

<div align="center">

*Framing cyclone eye detection as a physics-constrained inverse problem —  
the eye position emerges from the data, not from a hand-coded rule.*

</div>
