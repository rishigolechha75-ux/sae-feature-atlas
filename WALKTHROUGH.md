# Walkthrough

These are study notes for understanding the project well enough to explain and defend it.

## 1. The problem and why it matters

A transformer's residual stream is a vector (768 numbers for GPT-2 small) that each layer reads from and writes to. We would like to know *which concepts* are present in that vector at each token. Individual neurons do not answer this well, because they are **polysemantic**: one neuron fires for many unrelated things.

The **superposition hypothesis** (Elhage et al., 2022) explains why. A model wants to represent far more features than it has dimensions. Most features are rarely active at the same time, so the model can store them as nearly-orthogonal directions that overlap a little. You cannot read such features off a basis of 768 axes. You need an *overcomplete* dictionary with more directions than dimensions, where only a few are active per token.

A **sparse autoencoder** learns that dictionary:

```
z    = sparse_activation(W_enc (x - b_dec) + b_enc)    # 6,144 numbers, ~32 non-zero
xhat = W_dec z + b_dec                                  # back to 768
```

Each row of `W_dec` is a candidate feature direction, and `z` says how strongly each one is present. This is how Anthropic, OpenAI and Google DeepMind currently look for interpretable features in LLMs. Tools that remove refusals or reduce sycophancy without retraining (such as "abliteration") rely on the same idea of finding meaningful directions in the residual stream and editing along them.

This project builds the full loop on a laptop: harvest activations, train SAEs, measure them honestly against baselines, look at the features, and steer the model with them.

## 2. Architecture and data flow

```
WikiText-2 text
  -> GPT-2 tokenizer -> [n, 128] token windows                (model.chunk_tokens)
  -> GPT-2 forward, pre-hook on block 6 captures h[:, 1:, :]  (model.harvest)
  -> data/acts_train.npy (1.19M x 768 fp16), acts_validation.npy (198k)
  -> SAE training on shuffled rows                            (train.train_sae)
  -> artifacts/<name>.pt
  -> evaluation:
       reconstruction on held-out rows                        (evaluate.reconstruction_metrics)
       splice: hook block 6 again, replace h[:, 1:] by SAE(h)  (model.mean_ce)
  -> atlas: top contexts, densities, logit lens               (atlas.build_atlas)
  -> FastAPI + static UI; /api/steer adds alpha * W_dec[f]    (api.py, model.generate_steered)
```

## 3. File-by-file tour

| File | What to look at |
|---|---|
| `saeatlas/sae.py` | `SparseAutoencoder`. `_activate` switches between ReLU, TopK and BatchTopK. `normalize_decoder` and `remove_parallel_grad` keep decoder rows at unit length. `sae_loss` adds L1 for ReLU and AuxK for TopK-style SAEs. The `input_scale` buffer means callers can pass raw activations. |
| `saeatlas/train.py` | `act_scale` normalizes the data so the mean squared norm equals d. The loop handles warmup/decay, L1 warmup and dead-latent tracking (`since_fired`). `reconstruct_stats` streams over the data so the 198k × 6,144 code matrix is never held in memory. |
| `saeatlas/baselines.py` | PCA via eigendecomposition of the covariance. `PCATopK` keeps the largest-magnitude coefficients per token. `PCATruncate` keeps the first k. |
| `saeatlas/metrics.py` | FVU, L0, dead and dense fractions, loss recovered. Each is short, so read them all. |
| `saeatlas/model.py` | `residual_hook` is the central mechanism: a `forward_pre_hook` with `with_kwargs=True` that swaps the hidden states entering a block. `_run_until` raises an exception to stop the forward pass early during harvesting. `mean_ce` splices a reconstruction in. `generate_steered` adds a direction. |
| `saeatlas/pipeline.py` | Writes activations to a NumPy memmap so 1.8 GB never has to sit in Python lists. |
| `saeatlas/evaluate.py` | Gives SAEs and PCA the same interface (`encode`/`decode`), so one function evaluates both. |
| `saeatlas/synthetic.py` | Generates data from a known dictionary, and computes MMCS. Note the separate `sample_seed`, which draws a held-out set from the *same* dictionary. |
| `saeatlas/atlas.py` | `top_examples` keeps a running top-12 per latent across chunks: concatenate, then top-k again. `row_to_position` maps an activation row back to (context, position). |
| `saeatlas/api.py`, `static/` | Plain FastAPI and plain JS. The steering function is injected, so tests can swap in a fake model. |
| `scripts/run_benchmark.py` | The sweep that produces `reports/benchmark.json` and `pareto.png`. |
| `tests/` | `conftest.py` builds a 3-layer GPT-2 with random weights, so the hook and splice tests run in CI in seconds. |

## 4. Key design decisions and trade-offs

**Hook point: resid_pre of block 6.** The middle layer of the residual stream is the most common SAE target because it holds the richest mix of features. Alternatives are MLP outputs (sparser and more local) and attention outputs. Residual-stream SAEs are easiest to splice and steer with, since that is the tensor every later layer reads.

**TopK as the main variant.** ReLU + L1 has two known problems. *Shrinkage*: L1 pulls every active value toward zero, so reconstructions are biased low. *Indirect sparsity control*: you tune λ and hope for the L0 you want. The sweep shows both: λ=5 killed 30.58% of latents and λ=10 collapsed to L0 ≈ 1. TopK fixes L0 = k directly and applies no penalty to magnitudes. Other options are JumpReLU (Rajamanoharan et al., 2024), which learns a per-latent threshold, and Gated SAEs. Both were left out to keep the scope manageable.

**BatchTopK inference threshold.** BatchTopK picks the top k·B values across the whole batch, so a token's code depends on its batch-mates, which is unacceptable at inference. Following the paper, training tracks an EMA of the smallest selected activation, and at inference that value becomes a fixed threshold (`threshold` buffer, tested in `test_batchtopk_uses_threshold_at_inference`).

**Unit-norm decoder plus parallel-gradient removal.** Without a norm constraint, the model can shrink `z` and enlarge `W_dec` rows to dodge any penalty, and the scale becomes meaningless. Projecting the gradient onto the tangent space before each Adam step, then renormalizing, keeps the optimizer and the constraint from fighting each other.

**AuxK loss.** A latent that has not fired for 2M tokens counts as dead. The top-256 dead latents are then asked to reconstruct the current residual error, which gives them a gradient again. In the final GPT-2 TopK runs, dead fractions were 0–0.41%.

**Activation normalization.** Scaling so that E‖x‖² = d means learning rate and λ carry over between layers and models. The scale is stored in the SAE, so raw-space reconstructions (needed for splicing) are exact.

**Dropping position 0.** The first position's residual norm is huge (the attention sink). If it were included, the SAE would spend capacity on it, and FVU would be dominated by one position per context.

**PCA as the baseline.** It is the best *linear, orthogonal* code. Per-token top-|k| PCA is the fair sparse comparison at equal L0. Rank-k PCA is the classic dense reference. Neither can represent more than 768 directions, and that is the point: the gap between PCA top-|k| and TopK at equal L0 measures the value of overcompleteness.

**Memmap plus fp16 storage.** Activations are stored once (about 2 GB), not recomputed for each run. fp16 halves the disk use, and the precision loss is negligible against FVU values around 0.1–0.2.

**Atlas as one JSON file.** It is simple to serve and diff, and it is about 20 MB for 6,144 features. A database would only matter for millions of features.

## 5. How the evaluation works and how to read it

- **FVU** = ‖x − x̂‖² / ‖x − mean(x)‖². A value of 0.19 means 81% of the variance (around the mean) is captured. Lower is better.
- **L0** is the mean number of active latents per token. A sparser code is easier to interpret.
- **Loss recovered** (also called fidelity): the reconstruction is spliced back into GPT-2 and the next-token CE is measured. 100% means the model cannot tell the difference, and 0% is as bad as deleting the residual stream. This matters more than FVU, because a small reconstruction error *in a direction the model cares about* can cost a lot of loss. Compare TopK k=16 (FVU 0.2320, 96.43%) with PCA top-|k| k=128 (FVU 0.2081, 98.58%). These have similar FVU but different loss recovered, which suggests the variance PCA leaves out matters less to the model, while PCA needs 8x the L0.
- **Read the Pareto plot** by looking for the curve closest to the bottom-left (FVU) or top-left (loss recovered). Better methods reach good quality at lower L0.
- **Synthetic MMCS** is the only measurement here with a true answer. It checks that the training code actually *finds* the generating features, not just that it reconstructs well. Note that ReLU λ=1 reconstructs well (FVU 0.1286) but recovers only 61.3% of features at 4x and 2.2% at 8x. Good reconstruction does not guarantee correct features.
- **Steering** gives causal evidence that a direction means something to the model, because it changes the output in the predicted way. The random-direction control matters: any large perturbation changes the text, and only the feature direction makes the target word appear more often.

Honest weak spots to raise in an interview: the training set is small (1.19M tokens); BatchTopK underperformed on synthetic data; the steering sample is small; logit-lens lists at layer 6 are noisy; and 13 latents are dense (fire on more than 10% of tokens), a known TopK artifact.

## 6. Likely interview questions

1. **What is superposition and why do SAEs help?** Superposition means a model stores more features than it has dimensions, as overlapping near-orthogonal directions, which only works because features are sparse. An SAE with more latents than dimensions and a sparsity constraint can pull those directions apart, while a basis of 768 axes cannot.

2. **Why not just use PCA?** PCA finds at most d orthogonal directions, ordered by variance. The features are neither orthogonal nor ordered by variance. At L0 = 32, PCA top-|k| has FVU 0.4845 against 0.1916 for TopK, and on synthetic data it recovers 0% of true features.

3. **TopK vs ReLU + L1?** TopK controls L0 exactly and has no shrinkage bias. L1 needs λ tuning, shrinks magnitudes, and can kill latents (30.58% dead at λ=5 here). A TopK drawback is that every token gets exactly k latents, whether it needs them or not, which is the motivation for BatchTopK.

4. **How does the BatchTopK model behave at inference?** It uses a fixed threshold learned during training (an EMA of the minimum selected activation), so a token's code does not depend on the other tokens in its batch.

5. **What are dead latents and how do you prevent them?** They are latents that never fire, which wastes capacity. Prevention: initialize the encoder as the decoder transpose, track steps since each latent last fired, and use the AuxK loss to give dead latents gradient by having them model the residual error. Resampling dead latents is another option.

6. **Why constrain decoder norms?** Without the constraint, the scale is not identifiable (z can shrink while W_dec grows), which defeats an L1 penalty and makes activation values meaningless. The project projects out the parallel gradient component and then renormalizes.

7. **How do you measure whether an SAE is good?** On three axes. Reconstruction: FVU at a given L0. Faithfulness: CE loss recovered when spliced into the model. Interpretability: human or automated labeling, here a token-concentration proxy. Where ground truth exists, also feature recovery (MMCS on synthetic data).

8. **Why can FVU and loss recovered disagree?** Errors are not equally harmful. The model reads only some directions downstream. A reconstruction can miss low-variance directions that matter a lot, or high-variance ones that matter little.

9. **How does the splice hook work?** A `forward_pre_hook` on block 6 receives the hidden states and returns `cat(h[:, :1], SAE(h[:, 1:]))`. Position 0 is left untouched. The hook is a context manager, so it is always removed (a test checks this).

10. **What is the logit lens and why is it noisy here?** It projects a direction straight through the unembedding (W_dec · W_U) to see which tokens it promotes. At layer 6, five more blocks still transform the residual stream, so the direct projection ignores much of what happens next.

11. **What does the steering experiment show, and what are its weaknesses?** Adding a feature's direction raised the target-word rate from 8.3% to 24–32%, while a same-norm random direction stayed at 5–9%. Weaknesses: only 10 features and 12 samples per feature per condition, a crude string-match metric, and fluency degrades at high scale.

12. **Why is activation normalization needed?** Residual norms differ between layers and models. Fixing E‖x‖² = d makes the learning rate and λ portable, and AuxK and L1 magnitudes comparable.

13. **How would you scale this to a 7B model?** Stream activations from the model to the trainer instead of storing them all (a shuffle buffer). Train on the GPU with bf16. Use a single pass over 100M+ tokens. Shard the dictionary across devices if needed. Use JumpReLU or BatchTopK. Evaluate with automated LLM-based interpretation.

14. **Why might BatchTopK do badly on the synthetic data?** Per-sample sparsity there is low and magnitudes are heavy-tailed, so batch-level selection gives more slots to high-magnitude samples. Some true features rarely get selected and stay unlearned. Ways to test this: train longer, use lighter-tailed magnitudes, or log how often each true feature is selected.

15. **How is the test suite structured without downloading GPT-2?** `conftest.py` builds a randomly initialized 3-layer GPT-2. The hook, harvest, splice, atlas and steering logic is architecture-level, so a random model tests it fully. Training correctness is tested on synthetic data with a known answer.

## 7. Concepts to study further

- Elhage et al., 2022, *Toy Models of Superposition*: https://transformer-circuits.pub/2022/toy_model/index.html
- Bricken et al., 2023, *Towards Monosemanticity*: https://transformer-circuits.pub/2023/monosemantic-features
- Templeton et al., 2024, *Scaling Monosemanticity*: https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Anthropic, April 2024 update (L1 weighted by decoder norm): https://transformer-circuits.pub/2024/april-update/index.html
- Gao et al., 2024, *Scaling and evaluating sparse autoencoders* (TopK, AuxK): https://arxiv.org/abs/2406.04093
- Bussmann et al., 2024, *BatchTopK Sparse Autoencoders*: https://arxiv.org/abs/2412.06410
- Rajamanoharan et al., 2024, *Jumping Ahead: JumpReLU SAEs*: https://arxiv.org/abs/2407.14435
- Turner et al., 2023, *Activation Addition* (steering): https://arxiv.org/abs/2308.10248
- nostalgebraist, 2020, *interpreting GPT: the logit lens*: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Xiao et al., 2023, *Efficient Streaming Language Models with Attention Sinks* (why position 0 is special): https://arxiv.org/abs/2309.17453
- Merity et al., 2016, *Pointer Sentinel Mixture Models* (WikiText): https://arxiv.org/abs/1609.07843
