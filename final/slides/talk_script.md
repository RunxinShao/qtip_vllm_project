# Talk script for the slide deck (about 9 minutes, three speakers)

Deck: `final/slides/QTIP_vLLM_slides.pdf` (12 slides). Use this only if the final presentation is a talk; for
the poster session use `final/poster/pitch_script.md`. Speaker assignment is suggested; see
`final/DISCUSSION.md`. Times are approximate.

---

## Speaker A: slides 1–4 (about 3 min)

**Slide 1, title (15 s).**
> Hi, we are Runxin, Yanzhe and Xiaoyao. Our project brings QTIP, one of the most accurate low-bit weight
> formats, into vLLM, and asks what it actually costs to serve.

**Slide 2, why quantize (60 s).**
> Each generated token reads every weight from GPU memory, about 15 GB for Llama-3.1-8B in BF16. With few users,
> that sets the speed. Quantization stores weights in 2 to 4 bits: fewer bytes and more room for the KV cache,
> but each weight must be decoded before the multiply. AWQ and GPTQ decode cheaply but lose accuracy below 4 bits.
> QTIP is far more accurate at 2 and 3 bits, but decoding costs a hash, a table lookup and a sign flip per pair
> of weights. vLLM could not run QTIP, and the paper measured one request at a time. So we asked three questions:
> is our version correct, how fast is it under load and on which GPUs, and what quality does each bit buy?

**Slide 3, QTIP in one picture (60 s).**
> QTIP does two things. First, it rotates the weights with random-sign Hadamard transforms so they look
> Gaussian. At inference the rotation is applied to the activations instead. Second, it stores a bit stream
> and decodes each pair of weights from a 16-bit window that slides 2K bits per pair. Consecutive windows overlap, so a
> pair costs only 2K new bits but is picked from 65,536 trellis states, and Viterbi chooses the stream.
> Our numpy experiment on the right shows why this is worth it: as the window grows, the error falls from
> the best scalar quantizer to within 10% of the information-theoretic limit.

**Slide 4, what we built (45 s).**
> We added QTIP to vLLM as a new quantization method: 8 files and about 520 lines including tests and docs.
> Only 4 lines change existing engine code. It loads the published checkpoints unchanged. The core is
> a Triton custom op. Up to 4 tokens per step, it decodes and multiplies in one fused kernel. Beyond that, it
> decodes the matrix to FP16 once per step and calls cuBLAS. The Hadamard transforms use vLLM's fast kernel and
> are 387 times cheaper than a dense transform for the largest layer.

## Speaker B: slides 5–8 (about 3 min)

**Slide 5, correctness (45 s).**
> We verified it at four levels. All 21 decoded matrices are bit-identical to the reference. Layer outputs
> agree to 1.6 times 10 to the minus 3. Perplexity matches the official evaluation to within 0.0026 on identical
> token windows. And vLLM's own regression suites give exactly the same counts as unmodified vLLM. So the speed
> results that follow measure QTIP, not a bug.

**Slide 6, quality per bit (40 s).**
> QTIP 3-bit reaches the perplexity of AWQ 4-bit, 6.80 versus 6.81, with 28% fewer bits. Perplexity is only a
> proxy, so we also ran GSM8K and ARC-Challenge inside our vLLM build. They agree: QTIP 3-bit and AWQ 4-bit are
> statistically indistinguishable on both tasks, and QTIP 4-bit is within 0.4 points of the original model on ARC.
> The surprise is 2-bit: perplexity rises only 20%, but GSM8K accuracy drops from 76 to 51%. So 2-bit is fine for
> short answers, not for multi-step math.

**Slide 7, A100 speed (50 s).**
> Now speed. On an A100 with one user, QTIP 2-bit ties BF16, while AWQ is 2.2 times faster. From four users on,
> QTIP falls to a third to a half of BF16's speed. From 16 users on, all three bit widths are equally slow,
> because the cost is decoding every weight once per step, which does not depend on the bit width.

**Slide 8, L40S and RTX 4090 (45 s).**
> On an L40S the picture flips. It has half the A100's bandwidth but more compute. BF16 slows to 21 ms per
> token, while QTIP 2-bit runs at 7.3, which is 2.9 times faster than BF16 and slightly faster than AWQ. We later
> measured an RTX 4090, which has similar bandwidth: QTIP 2-bit is 2.5 times faster than BF16, 8% behind AWQ, and
> still faster than BF16 with four users. At equal quality, QTIP 3-bit is 17 to 29% slower than AWQ's hand-tuned kernel.

## Speaker C: slides 9–12 (about 3 min)

**Slide 9, why (50 s).**
> The left plot shows why. With one token, the fused kernel hides the decoding. With 2 to 4 tokens, each token
> re-decodes. Beyond 4, decoding once costs about 1.1 ms per layer, 3 to 4 times the BF16 matrix multiply. On the
> right, we take the BF16 step time and swap in the measured kernel times. That predicts QTIP's end-to-end
> time within 7.7% for 2- and 3-bit, with no fitted parameters, and within 11% on the RTX 4090. So the linear layers
> explain the gap.

**Slide 10, where it pays off (50 s).**
> BF16 is limited by memory bandwidth, and QTIP's fused kernel by decode throughput, which is SMs times clock. So what
> matters is compute per byte of bandwidth. The L40S has 5.5 times more than the A100, hence 2.9 times versus 1.0.
> Calibrated on the A100 alone, this model predicts the L40S within 18%. The real test was the RTX 4090: before we
> measured it, the model said QTIP 2-bit would be 2.3 to 2.8 times faster than BF16 and 0.84 to 0.98 times AWQ's
> speed. We measured 2.52 and 0.93, both inside the bands. Our next recorded prediction: on an H200, QTIP 2-bit at
> batch 1 should run at 0.6 to 0.9 times BF16.

**Slide 11, memory and headroom (40 s).**
> QTIP's other benefit is memory: 2.34 times the KV cache of BF16 in a 24 GB budget, and almost 3 times on a real
> 24 GB RTX 4090. And how much could a better
> kernel help? If each weight were decoded once per step and shared by all tokens, our model says QTIP would be 2 to 3 times
> faster at 4 to 128 users. But on the A100 even that only ties BF16, so the arithmetic itself is the limit there.

**Slide 12, takeaways (30 s).**
> To sum up: vLLM now serves QTIP at the official accuracy. QTIP gives 4-bit quality at 3 bits and more KV cache. It
> is the right choice when memory or bandwidth is the limit and batches are small, and the wrong one for
> high-concurrency serving on A100 or H100-class GPUs. Next: the upstream pull request, downstream evaluations,
> a shared-decode kernel, and an H200 run to test our prediction. Thank you. We are happy to take questions.

For likely questions and answers, see the Q&A section of `final/poster/pitch_script.md`.
