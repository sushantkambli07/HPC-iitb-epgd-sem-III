# 7. Inference (High-Performance Inference deck)

Our model is an RBF SVM on hand-crafted features, not an LLM. Most of the deck (KV cache, PagedAttention, vLLM,
TensorRT) does not apply directly. The **method** does: classify the bottleneck first, then pick the technique. The
questions below separate what we used from what we could only explain.

---

## 7.1 What we did (I1)

### Q: How does prediction work in your pipeline?
**Answer:** For each tile: apply the fitted selector (3,290 → 250 features) → RobustScaler → PCA → SVC `predict` and
`predict_proba` → **margin rule** (if top-1 minus top-2 probability ≤ 0.45, call the tile Background) → write the
per-tile table and the submission grid.

### Q: What was the bottleneck, and what did you change?
**Answer:** `predict.*.infer` ran on one core (CPU/wall 0.99): 12.5 s on the original data but **647 s** on the augmented
data. The RBF kernel must be evaluated between every tile and every support vector, so the cost grows with support
vectors × tiles, and both grew ≈ 7×. Each tile is independent, so I1 splits the tiles into blocks and predicts them in
parallel. This is the deck's "**offline batch inference = shard the input + parallel tasks**" pattern.

### Q: Threads or processes for inference, and why?
**Answer:** **Threads**, because libsvm's predict releases the GIL. We measured it first: 6 threads gave **4.4×** with
identical probabilities. All threads share **one copy of the model**. Processes would need the model pickled to every
worker and the results sent back.

### Q: Does splitting into blocks change the predictions?
**Answer:** No. Prediction is row-wise: each tile's output depends only on that tile and the fixed model. Concatenating
the per-block results in submission order (`ThreadPoolExecutor.map` keeps the order) equals one big call. The test
`test_i1_block_parallel_prediction_is_identical` checks labels and probabilities.

### Q: What went wrong first, and what did you learn?
**Answer:** A **granularity** bug, found by measuring. The first version used fixed 4,096-tile blocks. 5,120 tiles gave
only **2 blocks**, so only 2 of 6 threads had work, and we got 1.2×. The fix caps the block size at ⌈n / workers⌉, so
every thread gets at least one block. Result: `predict.train.infer` **0.90 s → 0.29 s (3.1×)**. The lesson from Week 2
is that you need at least as many tasks as workers, and preferably several times more.

### Q: `predict` and `predict_proba` both evaluate the kernel. Why not derive the label from `argmax(proba)` and halve the work?
**Answer:** Because it **can change labels**. `predict` uses the SVM decision function; `predict_proba` uses a separately
fitted Platt calibration, and the two can disagree near the decision boundary. Our margin rule uses both, so we measure
and report this redundancy (plan item I2-note) rather than remove it. Correctness comes before speed.

---

## 7.2 Inference concepts from the deck, applied

### Q: What is the difference between latency and throughput? Which matters for you?
**Answer:**
- **Latency:** the time for one request.
- **Throughput:** requests or tiles per second.

Bigger batches raise throughput but make each request wait longer. Our job is **offline batch** prediction, with no user
waiting on a single image, so we optimise **throughput** (tiles/s). Plan item I2 would measure p50/p99 latency for a
single image (extract + predict) to show the other side. Not implemented.

### Q: Why does batching help performance?
**Answer:** It raises **arithmetic intensity**: each weight (or support vector) read from memory is reused for many
inputs. For an LLM at batch 1, decode is memory-bound (≈ 1 FLOP/byte). Batching moves it toward the compute roof.

**In our project:** the SVC kernel evaluation over a block of tiles is GEMM-like: a block of tiles against all support
vectors. That is why we predict in blocks, not tile by tile.

### Q: Why are LLM prefill and decode different?
**Answer:**
- **Prefill** processes the whole prompt in one pass: big GEMMs, compute-bound. It sets the time to first token.
- **Decode** produces one token per step and must read all the weights each time: memory-bound. It sets the time per
  output token. At batch 1, tokens/s ≈ memory bandwidth ÷ weight bytes.

Not our workload, but it is the deck's main example of "classify the bottleneck before choosing the fix".

### Q: What do the KV cache and PagedAttention solve?
**Answer:** The KV cache stores each token's keys and values, so attention does not recompute them. It grows with batch
size × context and limits how many sequences fit in memory. PagedAttention (vLLM) splits it into fixed-size blocks
with a block table, like OS page tables. Waste is at most one block per sequence, blocks can be shared by sequences with
the same prefix, and the result is bigger batches and higher throughput. The gain comes from **memory management**, not
FLOPs.

### Q: What is continuous batching?
**Answer:** Scheduling at the level of one decode step. Finished sequences leave the batch and waiting requests join
immediately, instead of waiting for the longest sequence in a static batch. The GPU always runs as full a batch as memory
allows.

### Q: Could you use quantisation or TensorRT?
**Answer:**
- **TensorRT** needs an NVIDIA GPU; we have none. Its ideas are graph fusion, precision selection and kernel
  autotuning.
- **Quantisation** (float32, INT8) is the inference version of our S3 lever. We implemented **float32 feature storage**
  but kept it off until its accuracy gate passes.
- **I3** (export scaler + PCA + SVC to ONNX and run it in float32 with ONNX Runtime) is a stretch item. We would adopt it
  only if the predictions were identical, because every precision change is a numerics change that must be re-evaluated.

### Q: The deck says every inference optimisation is a numerics change. How did you handle that?
**Answer:** Every optimised path is tested against the serial one: labels and probabilities for I1, the full grid in
`check_gate.py`. The paths we kept are **bit-identical**. The ones that would not be (float32 S3, `argmax(proba)`, a
different calibration, ONNX) are either off, measured only, or rejected.

### Q: How would you scale inference beyond one laptop?
**Answer:** The deck's offline pattern: **shard the input**, one task per shard (for example a Slurm array job), each
running the same predictor, with outputs written per shard so the job is idempotent and resumable. It is embarrassingly
parallel, so data-parallel replicas scale throughput almost linearly. There is no need for tensor or pipeline
parallelism: our model is tiny compared with an LLM.
