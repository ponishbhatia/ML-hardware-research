# Data movement in ML hardware: GPU measurements, compute-in-memory, systolic arrays, and two paper reproductions

A set of small, self-contained experiments on why ML hardware is built around **data movement** rather than arithmetic, and how that shapes accelerators (GPUs, systolic arrays), analog compute-in-memory (CIM), and low-precision training. It consists of four notebooks: a GPU benchmark, a multi-part simulation notebook, and reproductions of one qualitative claim from each of two papers (Gupta et al., ICML 2015; Dao et al., NeurIPS 2022).

> **Scope, stated plainly.** These are learning-level reproductions and simulations. Models are toys (small MLPs on 8x8 digits, a single GPU, simplified device models), parameters are illustrative where stated, and nothing here reproduces a paper's headline numbers. Each notebook says what it does and does not show. The follow-up study on analog noise in a vision transformer is a separate report.

## Contents

1. [Overview](#overview)
2. [Part 1: weight reuse on a GPU (roofline and energy model)](#part-1-weight-reuse-on-a-gpu-roofline-and-energy-model)
3. [Part 2: analog crossbar, quantisation, systolic array, SCALE-Sim, PCM drift](#part-2-analog-crossbar-quantisation-systolic-array-scale-sim-pcm-drift)
4. [Part 3: reproduction, Gupta et al. 2015 (limited numerical precision)](#part-3-reproduction-gupta-et-al-2015-limited-numerical-precision)
5. [Part 4: reproduction, Dao et al. 2022 (FlashAttention IO-complexity)](#part-4-reproduction-dao-et-al-2022-flashattention-io-complexity)
6. [Limitations](#limitations)
7. [References](#references)
8. [Files and reproduction](#files-and-reproduction)

## Overview

Moving a 32-bit word from DRAM costs orders of magnitude more energy than a floating-point operation on it (Horowitz, ISSCC 2014). Accelerators therefore try to reuse data, keep it on chip, shrink it (low precision), or compute where it is stored (analog in-memory computing). The notebooks test these ideas at different levels:

| Level | What | Notebook |
|---|---|---|
| Measured | GEMM throughput vs batch size on a T4 GPU, roofline reading | `benchmarking.ipynb` (also Section 1 of the v2 notebook) |
| Simulated, analog | Noisy crossbar, ADC read-out, weight quantisation, PCM drift (toy MLP) | `data_movement_in_ml_hardware_v2.ipynb` |
| Simulated, digital | Systolic array from scratch, then SCALE-Sim | `data_movement_in_ml_hardware_v2.ipynb` |
| Paper reproduction | Rounding modes in fixed-point training | `rerro-gupta.ipynb` |
| Paper reproduction | IO-aware (tiled) exact attention | `neurips-2022.ipynb` |

All GPU numbers below were measured on a Tesla T4 (Kaggle). The two GPU benchmark runs (the standalone one and Section 1 of the v2 notebook) agree in shape and differ by about 5-10% in absolute throughput, which is ordinary run-to-run variation.

## Part 1: weight reuse on a GPU (roofline and energy model)

Notebook: `benchmarking.ipynb`. For $y = xW$ with $W\in\mathbb{R}^{4096\times4096}$ in fp16 and batch size $B$, the weights are fetched once and reused $B$ times, so the arithmetic intensity is about $B$ FLOP/byte. Low intensity means memory-bound; high means compute-bound (roofline model, Williams et al. 2009).

**Measured (T4, fp16).** Time per call is almost flat (about 0.17-0.19 ms) for $B\le16$, so throughput scales with $B$: 203 GFLOP/s at $B=1$, 2.8 TFLOP/s at $B=16$, 14 TFLOP/s at $B=64$. It saturates at about 21-23 TFLOP/s from $B\approx256$ upward (peak 23.1 TFLOP/s at $B=2048$). Single-sample inference uses roughly 1% of the throughput the same hardware reaches at large batch.

**Analytical energy model** (approximate 45 nm per-operation energies from Horowitz 2014: multiply 3.7 pJ, add 0.9 pJ, 32-bit DRAM read 640 pJ; this is a model, not a measurement). With weights fetched once, the DRAM-to-compute energy ratio is 139 at $B=1$, drops to 1.09 at $B=128$ and 0.54 at $B=256$, and reaches 0.03 at $B=4096$: at small batch, energy is dominated by moving weights, not by arithmetic.

![GPU throughput, roofline and energy model](images/01_gpu_batch_throughput_roofline_energy.png)

## Part 2: analog crossbar, quantisation, systolic array, SCALE-Sim, PCM drift

Notebook: `data_movement_in_ml_hardware_v2.ipynb` (Sections 2-6). Sections 2, 3 and 6 use a 64-64-10 MLP trained on scikit-learn's 8x8 digits (70/30 split) in NumPy.

### 2.1 Analog crossbar with device noise and ADC read-out

A crossbar stores weights as a differential pair of conductances, $W\approx G^+-G^-$, with 8-bit conductance quantisation, Gaussian programming noise (std $=\sigma G_{max}$), and an ADC on each layer's output. Compared are a **standard** model and a **noise-aware** model (trained with weight noise $\sigma=0.10$ injected every step, following the idea in Joshi et al. 2020).

| $\sigma$ | 0 | 0.02 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|---|
| standard | 0.954 | 0.952 | 0.930 | 0.829 | 0.678 | 0.487 | 0.332 |
| noise-aware | 0.963 | 0.962 | 0.950 | 0.897 | 0.800 | 0.619 | 0.366 |

Noise-aware training helps most in the middle of the noise range (e.g. +6.8 points at $\sigma=0.10$, +12 at 0.15) and little at the extremes. ADC resolution at $\sigma=0.05$ (noise-aware model): 2 bits 0.347, 3 bits 0.837, 4 bits 0.929, 5 bits 0.946, and no further gain from 6 bits up (0.949), so on this toy network about 5 ADC bits suffice.

![Crossbar noise and ADC resolution](images/02_crossbar_noise_and_adc.png)

### 2.2 Weight quantisation

Post-training symmetric weight quantisation of the same two models:

| bits | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| standard | 0.183 | 0.904 | 0.943 | 0.957 | 0.954 | 0.954 |
| noise-aware | 0.515 | 0.933 | 0.954 | 0.961 | 0.965 | 0.963 |

Accuracy holds down to about 4 bits and breaks at 2 bits; the noise-aware model degrades more gracefully (0.515 vs 0.183 at 2 bits).

![Weight quantisation](images/03_weight_quantisation.png)

### 2.3 A systolic array from scratch

A weight-stationary $R\times C$ array with $M$ input rows finishes after $M+R+C-2$ cycles, so utilisation is $\frac{M}{M+R+C-2}$. A small cycle-by-cycle simulator reproduces $XW$ exactly (max error $2.2\times10^{-16}$) and the cycle formula (13 cycles for a $4\times4$ array with $M=7$, matching $7+4+4-2$). For a tiled $1024\times1024$ layer on a $256\times256$ array (weight loading and compute not overlapped, a simplification of my own), the toy model gives compute-only cycles $16\,(B+766)$ and utilisation rising from 0.13% at $B=1$ to 40% at $B=512$ and 84% at $B=4096$.

![Toy systolic-array utilisation](images/04_toy_systolic_utilisation.png)

### 2.4 SCALE-Sim

SCALE-Sim v2 (Samajdar et al.) simulates a 256x256 weight-stationary array (TPU-v1-like) on the same $1024\times1024$ layer with the batch dimension swept, using a finite DRAM bandwidth of 10 words/cycle.

| B | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SCALE-Sim cycles | 12271 | 12287 | 12319 | 12383 | 12511 | 12767 | 13279 | 14303 | 16351 | 20447 | 119176 | 535541 | 4093201 |
| overall util. % | 0.13 | 0.26 | 0.52 | 1.03 | 2.05 | 4.01 | 7.71 | 14.32 | 25.05 | 40.06 | 13.75 | 6.12 | 1.60 |

For $B\le512$ SCALE-Sim's cycles match the toy formula $16(B+766)$ to within one cycle (e.g. 12271 vs 12272 at $B=1$, 20447 vs 20448 at $B=512$). From $B=1024$ the reported cycles include memory stalls; subtracting the stall cycles printed by the simulator (90,537; 490,518; 4,015,410 for $B=1024, 2048, 4096$) leaves 28,639; 45,023; and 77,791 compute cycles, again within one cycle of the toy model (28,640; 45,024; 77,792). So **compute utilisation keeps rising with batch size, as the toy model predicts (57%, 73%, 84%), but SCALE-Sim's overall utilisation collapses at large $B$ because stalls dominate** (76%, 92% and 98% of cycles at $B=1024, 2048, 4096$). My hypothesis is that the cause is the limited DRAM bandwidth in the configuration; I did not test it (for example by raising the bandwidth). Either way it is the Part 1 lesson again: arithmetic capacity is not the bottleneck, data movement is.

![SCALE-Sim utilisation and cycles per sample](images/05_scalesim_utilisation_and_cycles.png)

*Note:* the stall-subtracted comparison above is computed from the numbers the simulator printed; the notebook's comparison cell (5b) had no saved output in the version used for this report.

### 2.5 PCM drift and global drift compensation (toy model)

Phase-change memory conductance decays as $G(t)=G(t_0)\,(t/t_0)^{-\nu}$ with device-to-device variation in $\nu$. The model is my own (differential pairs, 8-bit levels, programming noise, per-device drift exponents, read noise, and a global compensation factor measured from the decay of total conductance). **Parameters are illustrative values I chose, not fitted values from any paper or device:** $\nu\sim\mathcal{N}(0.05,0.01^2)$, programming noise 0.03 and read noise 0.01 (fractions of $G_{max}$), $t_0=1$ s. Test accuracy, 10 trials per point:

| time | standard, no GDC | standard, GDC | noise-aware, no GDC | noise-aware, GDC |
|---|---|---|---|---|
| 1 s | 0.946 | 0.946 | 0.958 | 0.957 |
| 1 hour | 0.937 | 0.935 | 0.954 | 0.950 |
| 1 day | 0.931 | 0.929 | 0.947 | 0.951 |
| 1 month | 0.921 | 0.917 | 0.939 | 0.941 |
| 1 year | 0.904 | 0.921 | 0.931 | 0.932 |

Accuracy decays slowly (about 4 points over a year for the standard model) and the noise-aware model stays about 1.5-3 points higher. The effect of compensation (GDC) is within noise at most times (differences of about 1 point are within the 10-trial noise), with a visible gain only for the standard model at 1 year (0.904 to 0.921). With this mild drift, the result is much less dramatic than for a deeper network under stronger drift; see the separate ViT study. I first tried IBM's AIHWKit (Rasch et al. 2021) for this section, but its pip wheel was incompatible with Kaggle's PyTorch build, so I wrote the model directly; AIHWKit results are not used anywhere.

![PCM drift, toy MLP](images/06_pcm_drift_toy_mlp.png)

## Part 3: reproduction, Gupta et al. 2015 (limited numerical precision)

Notebook: `rerro-gupta.ipynb`. **Paper claim tested:** when training with low-precision fixed-point arithmetic, the *rounding scheme* is decisive; stochastic rounding allows training with far fewer bits than round-to-nearest (the paper reports 16-bit fixed point nearly matching 32-bit float with stochastic rounding).

**What I did.** A from-scratch NumPy version: a 64-64-10 MLP on 8x8 digits, minibatch SGD (lr 0.1, batch 32, 30 epochs), with *every* quantity (weights, biases, activations, logits, gradients, updates) stored in fixed point $\langle IL,FL\rangle$ with $IL=8$, comparing round-to-nearest with stochastic rounding ($\lfloor x/\epsilon+u\rfloor$, $u\sim U[0,1)$, $\epsilon=2^{-FL}$) as $FL$ shrinks. $IL=8$ is fixed because with $IL=4$ the logits saturate and training becomes erratic regardless of rounding, a separate failure mode (overflow). 5 seeds.

A sanity check confirms the mechanism: for a value of 0.3 of a quantisation step, stochastic rounding averages to 0.00467 (true 0.00469) while round-to-nearest returns 0.

| $FL$ (word bits) | 2 (10) | 4 (12) | 6 (14) | 8 (16) | 10 (18) | 12 (20) | 14 (22) |
|---|---|---|---|---|---|---|---|
| round-to-nearest | 0.109 | 0.264 | 0.102 | 0.916 | 0.959 | 0.962 | 0.961 |
| stochastic | 0.814 | 0.936 | 0.957 | 0.964 | 0.967 | 0.966 | 0.966 |

float32 baseline: $0.961\pm0.003$.

![Rounding modes in fixed-point training](images/07_gupta_rounding_modes.png)

**Mechanism: lost updates.** The fraction of first-epoch weight updates smaller than $\epsilon/2$ (which round-to-nearest erases): 100% at $FL=2,4$, 98.3% at 6, 82.2% at 8, 57.7% at 10, 42.4% at 12, 35.3% at 14. At $FL\le6$ almost every update is erased and round-to-nearest collapses to near chance; at $FL\ge10$ the larger updates survive and it trains normally even though a good share of tiny ones are still lost. Stochastic rounding preserves small updates in expectation.

**Reading the result.** The *direction* of the paper's finding is reproduced: stochastic rounding trains at about 12-14 bits where round-to-nearest fails, and reaches float32 accuracy sooner. Stochastic rounding is slightly above the float32 mean at large $FL$ (about 0.966 vs 0.961); with 5 seeds and a std of about 0.004 I would not read anything into a 0.5-point difference. The very-low-$FL$ regime is noisy for both methods (the non-monotonic round-to-nearest values at $FL=4$ and $6$ are both near chance). **Limits:** toy MLP on digits, simple SGD, no CNNs or CIFAR-10, no hardware model; exact thresholds depend on learning rate, network and data and should not be compared numerically with the paper. Stochastic rounding needs a random-number source per rounding unit, a cost the paper addresses in its accelerator design and this notebook does not model.

## Part 4: reproduction, Dao et al. 2022 (FlashAttention IO-complexity)

Notebook: `neurips-2022.ipynb`. **Paper argument tested:** attention speed is limited by reads and writes between GPU memory levels (fast on-chip SRAM, slow HBM), not just FLOPs. FlashAttention is an exact, IO-aware algorithm that tiles the computation with an online softmax; the paper's analysis gives $\Theta(Nd+N^2)$ HBM accesses for standard attention and $\Theta(N^2d^2M^{-1})$ for FlashAttention ($N$ sequence length, $d$ head dimension, $M$ SRAM size, for $d\le M\le Nd$), with memory linear in $N$ instead of quadratic.

**Part A: exactness.** Standard attention and a tiled online-softmax implementation (structure of the paper's Algorithm 1) are implemented from scratch in NumPy. The maximum difference is $5.0\times10^{-16}$, $8.3\times10^{-16}$ and $4.2\times10^{-16}$ for $(N,d)=(64,16),(257,32),(512,64)$ (including block sizes that do not divide $N$), and $7.1\times10^{-15}$ for a large-logit stress case. The speed and memory gains do not come from approximation.

**Part B: counting HBM traffic.** Counting element transfers loop by loop gives $4N^2+4Nd$ for standard attention; for the tiled algorithm (paper's block sizes $B_c=\lceil M/4d\rceil$, $B_r=\min(\lceil M/4d\rceil,d)$) it is about $12\,d^2N^2/M$, so both grow as $N^2$ and the gain is a constant factor of about $M/(3d^2)$. The counted ratio matches this prediction:

| SRAM size $M$ (elements), $d=64$ | counted ratio at $N=16384$ | predicted $M/(3d^2)$ |
|---|---|---|
| 32K | 2.61 | 2.67 |
| 96K | 7.69 | 8.00 |

The factor becomes large only when $M\gg d^2$ (large SRAM or small head dimension). The $M$ values are illustrative, not measured T4 values. Standard attention must also store the $S$ and $P$ matrices ($2N^2$ elements) while the tiled algorithm stores only $O$, $\ell$, $m$ ($Nd+2N$).

![HBM traffic and memory footprint](images/08_flashattention_hbm_traffic_and_footprint.png)

**Part C: measured on a Tesla T4 (torch 2.11, fp16, batch 1, 8 heads, $d=64$).** Naive attention (materialises $S$ and $P$) vs PyTorch's fused scaled-dot-product attention:

| $N$ | naive ms | naive MiB | fused ms | fused MiB | speedup |
|---|---|---|---|---|---|
| 256 | 0.18 | 2.2 | 0.11 | 0.2 | 1.6x |
| 1024 | 0.64 | 33.0 | 0.44 | 1.0 | 1.5x |
| 4096 | 12.96 | 516.0 | 4.60 | 4.0 | 2.8x |
| 8192 | 35.49 | 2056.0 | 10.66 | 8.0 | 3.3x |
| 16384 | 133.07 | 8208.0 | 42.19 | 16.0 | 3.2x |

- **Exactness:** maximum error against an fp32 reference is $4.1\times10^{-4}$ (naive) and $1.2\times10^{-4}$ (fused).
- **Memory:** naive extra memory grows about 4x per doubling of $N$, matching the $2N^2$ elements per head for $S$ and $P$; the fused kernel's extra memory equals the output buffer (16 MiB at $N=16384$) and grows linearly.
- **Runtime:** the fused kernel is 1.5-3.3x faster and both scale roughly as $N^2$ (from $N=8192$ to $16384$: 3.75x for naive, 3.96x for fused).
- **Versus the traffic model:** measured times lie above the HBM-bound lower bounds (at $N=16384$: 133 ms vs 54 ms for naive, 42 ms vs 21 ms for fused; launch overhead dominates at small $N$). The model predicts a 2.6x traffic reduction against a measured 3.15x speedup; one possible cause is extra memory passes in the unfused softmax, which the model does not count (not tested).

![GPU runtime and memory](images/09_flashattention_gpu_runtime_and_memory.png)

**Important caveat.** On a T4 (compute capability 7.5) PyTorch's FlashAttention backend is not available, so the "fused" kernel is PyTorch's *memory-efficient attention*. It tiles with an online softmax and never materialises the $N\times N$ matrix (the same idea), but it is **not** the FlashAttention kernel, and these timings must not be described as FlashAttention results. Forward pass only; single head in the NumPy parts; no causal mask or dropout; no end-to-end training results.

## Limitations

- Toy scale throughout: small MLPs on 8x8 digits, one GPU (T4), a single run per GPU measurement, 5 seeds in the Gupta reproduction, 10 trials per point in the PCM toy model. Differences of about 1 point are within noise.
- The energy model uses approximate 45 nm constants from Horowitz 2014 and is analytical, not measured.
- Analog and PCM parameters are illustrative, not fitted to any device; compensation and ADC models are simple.
- SCALE-Sim's stall behaviour was explained by a hypothesis (limited DRAM bandwidth) that I did not test; its stall-subtracted comparison with the toy model is computed from printed outputs.
- The FlashAttention measurements use a memory-efficient attention kernel, not the FlashAttention kernel; the Part B SRAM sizes are illustrative.
- Nothing here reproduces any paper's reported numbers; the Gupta and Dao parts reproduce a qualitative claim at toy scale.

## References

Bibliographic details were written from memory and from tool output and should be checked before being cited elsewhere.

- M. Horowitz, "Computing's energy problem (and what we can do about it)," *ISSCC*, 2014.
- N. P. Jouppi et al., "In-datacenter performance analysis of a tensor processing unit," *ISCA*, 2017.
- S. Williams, A. Waterman, D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *CACM*, 2009.
- A. Sebastian et al., "Memory devices and applications for in-memory computing," *Nature Nanotechnology* 15, 529 (2020).
- V. Joshi et al., "Accurate deep neural network inference using computational phase-change memory," *Nature Communications* 11, 2473 (2020).
- M. J. Rasch et al., "A flexible and fast PyTorch toolkit for simulating training and inference on analog crossbar arrays," *AICAS*, 2021 (attempted, not used in the final results).
- A. Samajdar et al., "SCALE-Sim: Systolic CNN Accelerator Simulator," arXiv:1811.02883, 2018 (and the SCALE-Sim v2 repository used here).
- B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," *CVPR*, 2018.
- A. Gholami et al., "A survey of quantization methods for efficient neural network inference," 2021.
- S. Gupta, A. Agrawal, K. Gopalakrishnan, P. Narayanan, "Deep Learning with Limited Numerical Precision," *Proc. 32nd ICML*, PMLR 37:1737-1746, 2015 (arXiv:1502.02551).
- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," *NeurIPS*, 2022 (arXiv:2205.14135).
- M. N. Rabe, C. Staats, "Self-attention Does Not Need $O(n^2)$ Memory," arXiv:2112.05682, 2021 (related earlier work on memory-efficient attention).

## Files and reproduction

| File | Part |
|---|---|
| `benchmarking.ipynb` | 1 |
| `data_movement_in_ml_hardware_v2.ipynb` | 2 (and a second run of Part 1) |
| `rerro-gupta.ipynb` | 3 |
| `neurips-2022.ipynb` | 4 |
| `images/` | all figures referenced above |

Parts 1 and 4 (GPU sections) need a GPU runtime (Kaggle: Accelerator = GPU T4). Part 2's SCALE-Sim section needs internet access (it clones the SCALE-Sim v2 repository) and the largest batch sizes take a few minutes to simulate (about 3 minutes in the run used here). Parts 3 and the NumPy parts of 2 and 4 run on CPU in seconds to a minute or so (the Gupta notebook measured about 23 s). The v2 notebook's first section repeats the GPU benchmark of `benchmarking.ipynb`.
