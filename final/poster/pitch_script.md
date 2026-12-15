# Poster pitch script and Q&A preparation

Poster: `final/poster/QTIP_vLLM_poster.pdf`. The script has a 60-second version for visitors passing by, and a
3-minute version split into three parts (one per speaker). Who takes which part is still open
(see `final/DISCUSSION.md`). Point at the poster where it says **[point: ...]**.

---

## 60-second version

> QTIP is one of the most accurate ways to compress an LLM's weights to 2–4 bits, but vLLM could not run
> it. We built it into vLLM. **[point: Q1 table]** It is exactly right: decoded weights are bit-identical to
> the official code, and perplexity matches to 0.003.
>
> **[point: quality figure]** It is also worth it for quality. QTIP at 3 bits is as good as AWQ at 4 bits, in perplexity and on real tasks.
>
> **[point: speed figure]** Speed is where it gets interesting. With one user on an L40S, 2-bit QTIP is
> almost 3× faster than the uncompressed model. On an A100 it only ties, and with many users it runs at a third to half the speed. **[point: GPU map]**
> The reason is that decoding a trellis costs compute, so QTIP pays off on GPUs with a lot of compute per
> byte of memory bandwidth, and at small batch sizes.

---

## 3-minute version

### Part 1: question and method (about 60 s)

> When an LLM generates text, every token reads all the weights from GPU memory: about 15 GB for Llama-3.1-8B.
> With few users, that memory traffic sets the speed, so people store weights in fewer bits.
>
> Simple formats like AWQ decode cheaply but lose accuracy below 4 bits. QTIP, from NeurIPS 2024, is much more
> accurate at 2 and 3 bits. **[point: "QTIP in one picture"]** It does two things. First, it rotates the
> weights with Hadamard transforms so they look Gaussian. Second, it stores them as a bit stream and decodes
> each pair of weights from a 16-bit sliding window, so each pair is picked from 65,536 trellis states while costing only 2–4 bits per weight.
>
> **[point: trellis figure]** We checked why this works with a small numpy experiment. As the window grows,
> the error falls from the best scalar quantizer almost to the information-theoretic limit.
>
> The catch is that every weight now needs a hash and a table lookup to decode. Nobody knew what that costs in
> a real serving engine, because vLLM could not run QTIP. That is our project.

### Part 2: what we built and is it correct (about 50 s)

> **[point: pipeline]** We added QTIP to vLLM as a new quantization method: 8 files, about 520 lines.
> The decoding kernels are written in Triton from the storage format. For up to 4 tokens per step, we decode and
> multiply in one fused kernel. For more tokens, we decode the matrix once and use cuBLAS.
>
> **[point: Q1 table]** We verified it at four levels. The decoded weights are bit-identical to the reference
> for all 21 matrices we checked. Layer outputs agree to about 0.16%. Perplexity matches the official code to within
> 0.003 for all three bit widths on both datasets. vLLM's own test suites give exactly the same results as
> unmodified vLLM.
>
> **[point: quality figure]** On quality, QTIP 3-bit matches AWQ 4-bit with 28% fewer bits, in perplexity and on
> GSM8K and ARC-Challenge. 4-bit is within 0.4 points of the original model on ARC. At 2 bits, math accuracy
> drops from 76 to 51%, much more than perplexity suggests.

### Part 3: speed, why, and where it pays off (about 70 s)

> **[point: A100 figure]** On an A100 with one user, QTIP 2-bit ties BF16, while AWQ is 2.2× faster.
> From 4 users on, QTIP drops to about a third to a half of BF16's speed.
>
> **[point: kernel figure]** The reason is that decoding is compute work. Up to 4 tokens, the fused kernel decodes
> each weight once per token. Beyond that, we decode the whole model once per step, about 1.1 ms per layer, 3–4× the BF16 matrix
> multiply. If you plug these kernel times into the BF16 step time, you predict QTIP's measured
> speed within 8% for 2- and 3-bit. So the linear layers explain essentially the whole gap.
>
> **[point: batch-1 bars]** On an L40S, which has half the memory bandwidth but more compute, it reverses:
> QTIP 2-bit is 2.9× faster than BF16 and even slightly faster than AWQ. On an RTX 4090 it is 2.5× faster than BF16.
>
> **[point: GPU map]** So what matters is a GPU's compute per byte of bandwidth. A simple model built from the A100
> and L40S predicted the RTX 4090 before we measured it: 2.3 to 2.8× BF16 and 0.84 to 0.98× AWQ. We measured 2.52×
> and 0.93×. It suggests QTIP is a good fit for L4, A10 and RTX cards, and not for H100 or H200. Our next recorded
> prediction is the H200: 0.6 to 0.9× BF16.
>
> **Takeaway:** QTIP in vLLM is correct and buys excellent quality per bit and memory, with up to 3× the KV
> cache of BF16 on a 24 GB card. It buys speed only for small batches on compute-rich, bandwidth-poor GPUs.

---

## Q&A preparation

**Q: Why is QTIP slower than BF16 with many users, if it reads 8× fewer bytes?**
With many users, BF16 is no longer limited by bandwidth, because each weight read is reused across the batch. QTIP must
still decode every weight in every step (about 22–25 ms for the whole model on an A100), and that cost does not shrink
with the batch. From 16 users on, QTIP is a constant 22–25 ms per step slower than BF16, for all three bit widths.

**Q: Why are 2, 3 and 4 bits the same speed at high concurrency?**
The decode-once path decodes every weight to FP16, and the work is per weight, not per bit. So it is the same for all
widths.

**Q: Why is 3-bit the slowest at batch 1?**
For 2- and 4-bit codes, the two windows a kernel thread needs lie in one 32-bit read. For 3-bit they can straddle a third
word, which needs an extra read. AWQ's Marlin kernel is also a heavily hand-tuned CUDA kernel, while ours is Triton.

**Q: Is your kernel as fast as the official one?**
On one 4096×4096 matrix at one token on an A100, the official CUDA kernel takes 12.6 µs and ours 17.7 µs (BF16: 19.5 µs).
We could not reuse the official kernels because they are GPL-3.0. The official kernel is also compute-bound
(4-bit is barely slower than 2-bit), so a faster kernel would shift the numbers but not the conclusions.

**Q: Could a better kernel fix the medium-batch problem?**
Partly. We tried a fused tensor-core kernel that decodes a block in registers. It was 1.5–1.7× faster at 8 tokens
but 4× slower at 64, because each group of tokens re-decodes the weights. The missing piece is a kernel that decodes each
block once per step and shares it across all tokens, a split-K design we list as future work.

**Q: How do you know the implementation is correct?**
Four levels: bit-identical decoded weights (21/21 matrices), layer outputs within 1.6×10⁻³, perplexity within
0.003 of the official code on identical token windows, and vLLM's regression suites with the same pass/skip/fail
counts as unmodified vLLM (639/5/8).

**Q: Perplexity is not accuracy. What about real tasks?**
Agreed, so we measured GSM8K (5-shot) and ARC-Challenge inside the same vLLM build, on a rented RTX 4090 while the
cluster was down. QTIP 3-bit and AWQ 4-bit are statistically indistinguishable on both (paired tests over the same
questions), and QTIP 4-bit is within 0.4 points of BF16 on ARC-C. At 2 bits GSM8K falls from 76% to 51%, a much
larger loss than the 20% perplexity increase suggests: 2-bit is fine for short answers, not for multi-step math.

**Q: How reliable is the cross-GPU model?**
It has only two calibration GPUs, so treat it as a rule of thumb. Calibrated on the A100 alone, it predicts the L40S TPOT
18% too fast: the right direction and size, but Ada decodes about 23% fewer states per SM per cycle than Ampere in our
kernel. On the RTX 4090, measured after the model was fixed, both batch-1 ratios fell inside the predicted bands (2.52×
BF16, 0.93× AWQ), but the absolute times were 12–15% faster than predicted for every format: the 4090 uses more of its
bandwidth and runs its decoder faster per rated clock than the L40S. So trust the ratios more than the milliseconds.
Hopper (H100/H200) is an extrapolation, which is why we report a band and wrote down the H200 prediction
before measuring it.

**Q: Why does the speed-up at the kernel level (4.1× on L40S) shrink end to end (2.9×)?**
The rest of each step does not shrink with quantization: the BF16 LM head (about 1 GB), attention, sampling, and
scheduling. On the L40S that is about 2.4–3.2 ms per token, whatever the format.

**Q: Why is time to first token higher for QTIP?**
Prefill processes 128 tokens at once, so it takes the decode-once path and decodes the whole model (about 22–25 ms). On the L40S
the per-token savings over a 512-token answer (about 7 s) far outweigh it. On the A100, QTIP saves nothing per token, so
there it is a net loss.

**Q: When would you recommend QTIP?**
When memory or bandwidth is the constraint and batches are small: local or single-user assistants, 24 GB consumer
cards, inference GPUs like the L4 or A10, or fitting a bigger model (for example, a 2-bit 70B model in about 21 GB, once
`skip_list` checkpoints are supported). Not for high-concurrency serving on A100/H100-class GPUs.

**Q: What did you change in vLLM's core?**
Only 4 lines in `get_config`, which map QTIP's `quip_params` to a quantization config. Everything else is a new
quantization method (plus its registration) and tests and docs. A draft upstream pull request description is in `stage2/PR_DESCRIPTION.md`.

**Q: Does it support tensor parallelism or bigger models?**
Not yet. QTIP's Hadamard rotation spans the whole matrix, so sharding it needs care. 70B checkpoints with
unquantized layers (`skip_list`) and dimensions that need Hadamard factors 20/124 are rejected with a clear error.
