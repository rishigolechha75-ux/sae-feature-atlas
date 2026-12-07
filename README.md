# sae-feature-atlas

Sparse autoencoders (SAEs) trained from scratch on the residual stream of GPT-2 small, evaluated against PCA baselines, checked on synthetic data with a known answer, and served through a feature browser with an activation-steering playground.

An SAE rewrites each 768-dimensional activation vector as a sparse combination of a larger dictionary of learned directions (here 6,144). Interpretability research uses SAEs to find directions that line up with human-readable concepts. This repository implements the three main SAE variants (ReLU + L1, TopK, BatchTopK), measures them on reconstruction quality and on what reconstruction costs the language model downstream, and shows the learned features in a web UI.

![Feature browser, dark theme](docs/atlas-dark.jpg)

## Key results

Every number below comes from a file in `reports/`, produced by the scripts in `scripts/`.

### GPT-2 small, layer 6 residual stream (`reports/benchmark.json`)

Setup: 1,190,752 training activations and 198,501 held-out activations from WikiText-2. Each SAE has 6,144 latents (8x expansion) and trains for 3 epochs. Cross-entropy (CE) is measured on 25,400 held-out tokens. Clean CE is 4.0021. With the residual stream zero-ablated at this layer, CE rises to 12.4990.

"Loss recovered" is how much of that zero-ablation damage the reconstruction undoes: (CE_zero − CE_spliced) / (CE_zero − CE_clean).

| Method | L0 | FVU | CE increase | Loss recovered | Dead latents |
|---|---|---|---|---|---|
| TopK SAE, k=16 | 16.00 | 0.2320 | 0.3030 | 96.43% | 0.41% |
| TopK SAE, k=32 | 32.00 | 0.1916 | 0.1729 | 97.97% | 0.00% |
| TopK SAE, k=64 | 64.00 | 0.1618 | 0.1073 | 98.74% | 0.00% |
| TopK SAE, k=128 | 128.00 | 0.1318 | 0.0665 | 99.22% | 0.00% |
| BatchTopK SAE, k=32 | 31.28 | 0.1914 | 0.1613 | 98.10% | 0.00% |
| BatchTopK SAE, k=64 | 62.29 | 0.1580 | 0.0886 | 98.96% | 0.00% |
| ReLU + L1 SAE, λ=2 | 46.84 | 0.2121 | 0.2709 | 96.81% | 0.02% |
| ReLU + L1 SAE, λ=5 | 8.84 | 0.4406 | 1.2820 | 84.91% | 30.58% |
| ReLU + L1 SAE, λ=10 | 1.18 | 0.9816 | 4.0415 | 52.44% | 0.00% |
| PCA, per-token top-\|k\|, k=16 | 16.00 | 0.6010 | 1.7374 | 79.55% | n/a |
| PCA, per-token top-\|k\|, k=32 | 32.00 | 0.4845 | 1.0323 | 87.85% | n/a |
| PCA, per-token top-\|k\|, k=64 | 64.00 | 0.3502 | 0.4430 | 94.79% | n/a |
| PCA, per-token top-\|k\|, k=128 | 128.00 | 0.2081 | 0.1208 | 98.58% | n/a |
| PCA, rank k, k=32 | 32.00 | 0.6428 | 2.0070 | 76.38% | n/a |
| PCA, rank k, k=128 | 128.00 | 0.3922 | 0.6225 | 92.67% | n/a |

L0 is the mean number of non-zero latents per token. FVU is the fraction of variance unexplained, where lower is better.

![Pareto curves](reports/pareto.png)

What this shows:

- At the same sparsity (L0 = 32), the TopK SAE leaves 0.1916 of the variance unexplained, against 0.4845 for the best orthogonal basis (PCA top-|k|). Its CE increase is 0.1729 nats, against 1.0323. Even with 128 coefficients per token, PCA does not reconstruct as well as TopK does with 32 (FVU 0.2081 vs 0.1916). Learning an overcomplete dictionary is what makes the sparse code accurate.
- BatchTopK is slightly better than TopK at equal average L0 (FVU 0.1580 vs 0.1618 at L0 ≈ 64). That matches the motivation for BatchTopK: tokens that need more latents can use more.
- ReLU + L1 is hard to tune. λ=5 left 30.58% of latents dead. λ=10 collapsed to about one active latent per token. TopK sets sparsity directly and avoids both problems.

### Ground-truth recovery on synthetic data (`reports/synthetic.json`)

The synthetic data is built from a known dictionary: 256 or 512 random unit directions in 64 dimensions, about 4 active per sample, with exponential magnitudes. Each SAE has twice as many latents as there are true features. A true feature counts as recovered when some learned decoder row has |cosine| > 0.9 with it. Values are means over 3 seeds, with min–max in brackets.

| Setting | Method | MMCS | Features recovered | L0 | FVU (held out) |
|---|---|---|---|---|---|
| 4x superposition | TopK k=4 | 0.9977 | 99.6% (99.2–100.0) | 3.92 | 0.1195 |
| 4x superposition | BatchTopK k=4 | 0.9231 | 76.4% (75.4–77.7) | 3.96 | 0.2288 |
| 4x superposition | ReLU + L1 λ=3 | 0.9880 | 99.1% (98.0–100.0) | 12.18 | 0.2843 |
| 4x superposition | PCA top-\|k\| k=4 | 0.3603 | 0.0% | 4.00 | 0.6390 |
| 8x superposition | TopK k=4 | 0.9923 | 98.4% (97.9–98.8) | 3.93 | 0.1574 |
| 8x superposition | BatchTopK k=4 | 0.7280 | 26.4% (25.4–27.1) | 4.00 | 0.4093 |
| 8x superposition | ReLU + L1 λ=3 | 0.9283 | 74.3% (70.9–76.8) | 28.24 | 0.3757 |
| 8x superposition | PCA top-\|k\| k=4 | 0.3438 | 0.0% | 4.00 | 0.6620 |

MMCS is the mean max cosine similarity. ReLU with λ=1 is also in the JSON (61.3% and 2.2% recovered).

On this toy data BatchTopK did clearly worse than TopK, the opposite of the GPT-2 result. A likely cause: with only about 4 active features per sample and heavy-tailed magnitudes, choosing the active latents across the whole batch lets high-magnitude samples take more than their share of slots. Some true features then never win a slot often enough to be learned. This is a measured result, not tuned away. See WALKTHROUGH.md for a discussion.

### Steering (`reports/steering.json`)

The test takes 10 token-specific content-word features from the k=32 SAE (for example " Australian", " battle", " died", " German"). For each one it adds the feature's decoder direction to the layer-6 residual while GPT-2 samples 24 tokens from 6 neutral prompts, 2 seeds each, so 12 samples per feature per condition. A hit means the continuation contains the feature's top token or one of its top-5 logit-lens tokens. The control adds a random direction with the same norm.

| Scale (× feature max activation) | 0 | 2 | 4 | 8 |
|---|---|---|---|---|
| Feature direction | 8.3% | 24.2% | 20.0% | 31.7% |
| Random direction, same norm | 8.3% | 9.2% | 9.2% | 5.0% |

The feature direction roughly triples the hit rate. A random perturbation of the same size does not. The sample is small (120 generations per cell), and at scale 8 the text often turns ungrammatical.

### Atlas statistics (`reports/atlas_summary.json`)

Using the k=32 SAE on 198,501 held-out tokens:

- All 6,144 latents fire at least once.
- The median firing density is 0.23%.
- 13 latents fire on more than 10% of tokens. These dense latents are a known TopK artifact and are not interpretable.
- 1,827 latents have ≥90% of their top-12 activations on a single token.

## Architecture

```mermaid
flowchart LR
  A[WikiText-2<br/>HF Hub] --> B[GPT-2 small<br/>forward pre-hook on block 6]
  B -->|fp16 activations, pos 0 dropped| C[(data/acts_*.npy)]
  C --> D[SAE training<br/>ReLU-L1 / TopK / BatchTopK]
  C --> E[PCA baselines]
  D --> F[Evaluation<br/>FVU, L0, dead/dense]
  E --> F
  D --> G[Splice evaluation<br/>replace residual with reconstruction,<br/>measure CE]
  E --> G
  D --> H[Atlas builder<br/>top contexts, logit lens, density]
  H --> I[(artifacts/atlas.json)]
  I --> J[FastAPI]
  D --> K[Steering<br/>add decoder direction]
  K --> J
  J --> L[Browser UI]
```

## How it works

1. **Harvest** (`saeatlas/model.py`, `pipeline.py`). WikiText-2 is tokenized into 128-token windows. A forward pre-hook on GPT-2 block 6 captures the residual stream entering that block. The forward pass stops right there, because later layers are not needed. Position 0 is dropped: GPT-2 uses it as an attention sink, and its norm is far larger than the other positions'.
2. **Train** (`sae.py`, `train.py`). Activations are scaled so that the mean squared norm equals `d_model`. The training loop includes Adam with LR warmup and decay, a unit-norm decoder (with the parallel gradient component removed), the decoder bias initialized to the data mean, and the encoder initialized as the decoder transpose. TopK and BatchTopK also use AuxK loss to revive dead latents. BatchTopK learns a global threshold during training so that inference does not depend on which other tokens are in the batch.
3. **Evaluate** (`evaluate.py`, `metrics.py`). Reconstruction metrics are computed on held-out activations. For the downstream test, a second hook replaces positions 1..127 with the SAE reconstruction, and CE is compared with the clean and zero-ablated runs.
4. **Atlas** (`atlas.py`). For each latent the builder records the top-12 held-out contexts with per-token activations, the firing density, the logit-lens tokens (W_dec · W_U) and the token concentration.
5. **Serve** (`api.py`, `static/`). FastAPI provides list, search and detail endpoints plus `/api/steer`. The steering endpoint loads GPT-2 and the SAE on first use.

## Tech stack

Python 3.12, PyTorch 2.15 (MPS, CUDA or CPU), Hugging Face `transformers` and `datasets`, NumPy, FastAPI and Uvicorn, vanilla JS and CSS for the UI, matplotlib, pytest, GitHub Actions and Docker.

## Setup and running

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt     # use the CPU torch index on Linux CI boxes

python -m saeatlas.cli harvest             # downloads GPT-2 + WikiText-2, writes data/ (~2.1 GB)
python scripts/run_benchmark.py            # trains the 9 SAEs, evaluates SAEs and PCA, writes reports/
python scripts/run_synthetic.py            # ground-truth recovery benchmark
python -m saeatlas.cli atlas --sae artifacts/topk_k32.pt
python scripts/run_steering.py
python scripts/summarize_atlas.py

python -m saeatlas.cli serve               # http://127.0.0.1:8000
python -m saeatlas.cli steer --feature 2977 --prompt "I went to the" --alpha 0 20 40
```

After the first download, set `HF_HUB_OFFLINE=1`. Without it, `datasets` checks the Hub on every load, and on a slow connection that check can take longer than the computation itself.

Test:

```bash
python -m pytest -q
```

The tests use a tiny randomly initialized GPT-2 and synthetic data, so they need no downloads.

Docker (serves an atlas you have already built):

```bash
docker build -t sae-feature-atlas .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" sae-feature-atlas
```

## Project structure

```
saeatlas/
  sae.py         SAE module: ReLU / TopK / BatchTopK, losses incl. AuxK
  train.py       training loop, activation scaling, streaming reconstruction stats
  baselines.py   PCA top-|k| and rank-k baselines
  metrics.py     FVU, L0, dead/dense fractions, loss recovered
  model.py       GPT-2 loading, residual hooks, harvesting, CE with splicing, steering
  pipeline.py    harvest a split to data/, load stored activations
  evaluate.py    reconstruction + downstream metrics for SAEs and baselines
  synthetic.py   known-dictionary data generator and MMCS
  atlas.py       per-feature top contexts, logit lens, density
  api.py         FastAPI app
  cli.py         harvest / train / atlas / steer / serve
  static/        feature browser (HTML, CSS, JS)
scripts/         benchmark, synthetic, steering, atlas summary
reports/         JSON results and the Pareto chart
tests/           32 pytest tests
docs/            UI screenshots
```

## Data and licenses

- WikiText-2 (raw, v1) by Merity et al., 2016. CC BY-SA 3.0. Downloaded at runtime from the Hugging Face Hub (`Salesforce/wikitext`) and not committed.
- GPT-2 small by OpenAI. MIT license. Downloaded at runtime.

## Limitations

- **Small scale.** The training set is 1.19M tokens, run for 3 epochs. Published SAEs use hundreds of millions of tokens in a single pass. The FVU values here would improve with more data and are not directly comparable to published GPT-2 SAEs.
- **One layer, one expansion factor.** Only layer 6 at 8x was tested. No hyperparameter search was run beyond the listed λ and k values.
- **Simple interpretability measure.** Token concentration only shows whether a feature is lexical. It says nothing about abstract features, and no automated (LLM-based) interpretation was done.
- **Logit lens at a middle layer is noisy.** Many features' "promotes" lists contain junk tokens, because layers 7–11 still transform the residual stream before the output.
- **Small steering sample.** The steering test uses 10 features and 120 generations per cell.
- **BatchTopK on synthetic data** underperformed TopK, and the cause has not been isolated.
- **CE subset.** The downstream CE uses 200 contexts (25,400 tokens), not the whole validation split.

## License

MIT, see [LICENSE](LICENSE).
