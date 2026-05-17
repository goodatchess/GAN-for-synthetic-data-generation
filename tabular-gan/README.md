# 🧠 Conditional Tabular WGAN-GP

> Synthetic tabular data generation using a Conditional Wasserstein GAN with Gradient Penalty — built from scratch in PyTorch.

Handles **mixed numerical + categorical data** with **conditional generation** for targeted minority class oversampling. No wrappers, no black boxes — every component is hand-rolled and documented.

---

## Why WGAN-GP over vanilla GAN?

| Problem | Vanilla GAN | WGAN-GP |
|---|---|---|
| Training stability | Unstable, sensitive to hyperparams | Stable, robust |
| Mode collapse | Common | Rare |
| Loss meaning | Not interpretable | Wasserstein distance (meaningful metric) |
| Gradient signal | Vanishes when D is too good | Always informative |

The **gradient penalty** enforces the Lipschitz constraint needed for valid Wasserstein estimation — without weight clipping (which hurts capacity).

---

## Project Structure

```
tabular-gan/
├── src/
│   ├── models.py          # Generator + Critic (WGAN-GP)
│   ├── preprocessor.py    # Mixed data encoder/decoder
│   ├── trainer.py         # WGAN-GP training loop + gradient penalty
│   └── evaluate.py        # Wasserstein distance, KL div, TSTR, plots
├── notebooks/
│   └── walkthrough.ipynb  # Full end-to-end demo
├── outputs/               # Saved models + generated CSVs (gitignored)
├── data/                  # Your CSV goes here (gitignored)
├── main.py                # CLI entry point
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/yourusername/tabular-gan
cd tabular-gan
pip install -r requirements.txt
```

### 2. Train

```bash
python main.py train \
  --csv data/your_data.csv \
  --target label \
  --discrete cat_col1 cat_col2 \
  --epochs 300 \
  --output outputs/model.pt \
  --plot_curves
```

### 3. Generate synthetic minority samples

```bash
python main.py generate \
  --csv data/your_data.csv \
  --target label \
  --discrete cat_col1 cat_col2 \
  --model outputs/model.pt \
  --n 500 \
  --class_label 1 \
  --output outputs/synthetic.csv
```

> `--class_label` is the **integer index** of the class you want to generate. The class list is printed when the model loads.

### 4. Evaluate quality

```bash
python main.py evaluate \
  --csv data/your_data.csv \
  --target label \
  --discrete cat_col1 cat_col2 \
  --model outputs/model.pt \
  --n 1000
```

This runs:
- **Wasserstein distance** per numerical feature (lower = more similar)
- **KL divergence** per categorical feature (lower = more similar)
- **TSTR benchmark** — Train on Synthetic, Test on Real vs. baseline
- **Distribution plots** — real vs synthetic overlay for every feature

---

## Architecture

### Generator
```
[noise (128-d) | class_onehot] → Linear → BN → ReLU → ... → Linear → Tanh
```
- BatchNorm + ReLU hidden layers
- Tanh output matches numerical features scaled to [-1, 1]
- Categorical outputs decoded via argmax post-generation

### Critic
```
[x | class_onehot] → Linear → LeakyReLU → Dropout → ... → Linear (raw score)
```
- **No BatchNorm** — violates the Lipschitz constraint WGAN-GP requires
- Raw scalar output (no Sigmoid) — higher score = more real
- Trained N_CRITIC=5 times per generator step (WGAN requirement)

### Gradient Penalty
```python
# Interpolate between real and fake
x_hat = alpha * real + (1 - alpha) * fake
# Penalize gradient norm deviation from 1
gp = ((||∇C(x_hat)||_2 - 1)^2).mean()
```

---

## Evaluation Metrics

### Wasserstein Distance (per numerical feature)
Measures the "earth mover's distance" between real and synthetic distributions. Lower is better. Near-zero means the generator has learned the true distribution.

### KL Divergence (per categorical feature)
Compares class frequency distributions. Lower means synthetic categoricals match the real data.

### TSTR — Train on Synthetic, Test on Real
The gold standard for synthetic data quality:
- Train a Random Forest on **synthetic** data
- Test it on **real** held-out data
- Compare F1/AUC to the TRTR (Train Real, Test Real) baseline
- If TSTR ≈ TRTR → synthetic data is usable for downstream ML

---

## Key Hyperparameters

| Parameter | Default | Notes |
|---|---|---|
| `noise_dim` | 128 | Latent vector size |
| `hidden_dims` | (256, 256) | G and C hidden layers |
| `lr` | 1e-4 | Same LR for G and C (WGAN-GP recommendation) |
| `lambda_gp` | 10.0 | Gradient penalty weight (10 = standard) |
| `n_critic` | 5 | Critic steps per generator step |
| `epochs` | 300 | More = better, but watch W-distance to stop early |
| `batch_size` | 256 | Reduce if memory-constrained |

---

## Dataset Compatibility

Works with **any CSV** as long as you specify:
- `--target`: the column you want to classify / condition on
- `--discrete`: list of categorical column names (everything else treated as numerical)

Tested with:
- [IBM HR Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) — binary classification, mixed data
- [UCI Adult Income](https://archive.ics.uci.edu/dataset/2/adult) — binary, heavy categoricals
- [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — extreme imbalance, all numerical

---

## References

- [Wasserstein GAN (Arjovsky et al., 2017)](https://arxiv.org/abs/1701.07875)
- [Improved Training of WGANs — Gradient Penalty (Gulrajani et al., 2017)](https://arxiv.org/abs/1704.00028)
- [Modeling Tabular data using Conditional GAN — CTGAN (Xu et al., 2019)](https://arxiv.org/abs/1907.00503)

---

## License

MIT
