---
title: "Which Layer Should a VLA Read? Middle Layers, Compression Valleys, and Probes"
description: "GR00T reads a middle layer of its VLM. ABot reads the last one. π0 reads all of them. A review of why, and a few cheap measurements on what the popular explanations can and cannot tell us."
date: 2026-11-29
author: Yuxi Zheng
tags: ["VLA", "representations", "robotics"]
showToc: true
TocOpen: false
math: true
---

## Three models, three answers

A vision-language-action model (VLA) is usually built from two parts. A pretrained vision-language model (VLM) reads the camera images and the instruction. An action head, often a diffusion or flow-matching transformer, turns what the VLM produced into motor commands. Between the two sits a design choice that gets surprisingly little discussion: **which layer of the VLM does the action head read?**

The models people actually use disagree.

- [GR00T N1](https://arxiv.org/abs/2503.14734) freezes its VLM and reads layer 12. The authors report that this middle layer gave both faster inference and a higher success rate than the final layer.
- [ABot-M0](https://arxiv.org/abs/2602.11236) compares layers on a VLM that was pretrained on robot data, and reaches the opposite conclusion: its action expert reads the final layer.
- [π0](https://arxiv.org/abs/2410.24164) never makes the choice at all. Its action expert attends to every layer of the VLM.

So the same question gets three answers. This post tries to work out why. The plan:

1. Lay out who reads which layer, and on what evidence.
2. Review three explanations for why the final layer is often not the best one.
3. Look at a recent unified picture, *Mix–Compress–Refine*, which ties middle-layer behavior to a single high-norm token.
4. Report a few cheap measurements of my own on three VLMs and LIBERO data. They test whether that picture can actually tell us which layer to read.
5. Collect the open questions.

The short version of the answer: the best layer depends on the backbone, the benchmark, and which tokens you read. The quantities that look like they should predict it, matrix entropy and linear probes, mostly don't. A recurring reason is that both can be dominated by things that have little to do with the scene in front of the robot.

Along the way I mark a few places with **"A question worth asking"**. These are points where, as far as I can tell, the literature stops short.

## Preliminaries

### The latent interface

Write the VLM's language model as a stack of \(D\) transformer blocks. The input is a sequence of \(n\) tokens: a few chat-template tokens, the image tokens, and the instruction tokens. After block \(l\), the hidden state is a matrix

$$
H^{(l)} \in \mathbb{R}^{n \times d}, \qquad l = 0, 1, \dots, D,
$$

where row \(i\), written \(h_i^{(l)}\), is the representation of token \(i\), and \(l=0\) is the token embedding. The action head reads some function of these matrices. Following [Liu et al. (2026)](https://arxiv.org/abs/2609.36118), I call that function the **latent interface**. The common designs:

| Interface | What the action head reads | Examples |
| --- | --- | --- |
| Single layer | The full sequence \(H^{(l)}\) at one chosen \(l\) | GR00T N1 (\(l=12\)), GR00T N1.7, ABot-M0 (\(l=D\)) |
| Layer fusion | A learned combination of several \(H^{(l)}\) | VLA-Adapter |
| Per-layer attention | Each action-expert layer attends to the matching VLM layer | π0, π0.5 |
| First part of the stack | Only the first \(k < D\) blocks are run at all | SmolVLA |

A single-layer interface has one practical bonus: the blocks after \(l\) never need to run. That is part of why "which layer" matters for latency too, not just for accuracy.

I use **relative depth** \(l/D\) when comparing models of different depth, and plain layer numbers when talking about one model.

### Two ways to measure a layer

Two tools come up repeatedly below.

**Matrix entropy.** Take the hidden states of one input, \(H \in \mathbb{R}^{n\times d}\). Subtract the mean over tokens from every row, normalize each row to unit length, and form the Gram matrix \(G = \hat H \hat H^\top\). Let \(\lambda_k\) be its eigenvalues and \(p_k = \lambda_k / \sum_j \lambda_j\). The matrix entropy is

$$
S(H) = -\sum_k p_k \log p_k .
$$

It is large when the token representations spread over many directions, and close to zero when they all point the same way. \(e^{S}\) is often read as an "effective dimension". A layer where \(S\) dips is said to be in a **compression valley**.

**Linear probe.** Fit a ridge regression from some pooled feature of \(H^{(l)}\) to a target, here the robot's next 16 actions, and report held-out \(R^2\). A high \(R^2\) means the target is linearly decodable from that layer.

Both are cheap. Neither trains an action head. Whether either one predicts which layer an action head *should* read is the question for the second half of the post.

## Who reads which layer, and why

Here is what the papers report, and what the evidence was.

| Model | Backbone | Layer read | Evidence given |
| --- | --- | --- | --- |
| [GR00T N1](https://arxiv.org/abs/2503.14734) | Eagle-2 (frozen) | 12 | Middle layer beat final layer on speed and success |
| [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T/blob/main/FAQ.md) | Cosmos-Reason2-2B | 16 of 28 | "Empirically tuned for the backbone" |
| [ABot-M0](https://arxiv.org/abs/2602.11236) | Qwen3-VL-4B, robot-pretrained | final | Compared final, ~70% depth, and all layers concatenated |
| [VLA-Adapter](https://arxiv.org/abs/2509.09372) | Qwen2.5-0.5B, no robot pretraining | all, fused | Fusion beat every single layer; among single layers, middle beat deep |
| [SmolVLA](https://arxiv.org/abs/2506.01844) | SmolVLM-2 | first half | Half the layers gave a good trade-off between speed and success |
| [π0](https://arxiv.org/abs/2410.24164) | PaliGemma | every layer | By construction |

The most careful study I know of is [*The Layer Mystery of VLA*](https://arxiv.org/abs/2609.36118) (Liu, Yang, Xie, Ames, Yue, 2026). They freeze three backbones, attach the same flow-matching action head to each layer in turn, and measure closed-loop success on LIBERO and CALVIN with three seeds per configuration. Their best layers:

| Backbone | Layers | Best on LIBERO | Best on CALVIN |
| --- | --- | --- | --- |
| Cosmos-Reason2-2B | 28 | 15 | 11 |
| Qwen3-VL-2B-Instruct | 28 | 3 | 16 |
| ABot-Pretrain VLM | 36 | 31 | 12 |

Two things stand out. First, the best layer is never the deepest one, and it moves a lot between backbones. Second, **it moves between benchmarks for the same backbone**. Qwen3-VL-2B wants layer 3 for LIBERO and layer 16 for CALVIN. Keep that in mind; it will matter later.

They also find that fusing layers rarely helps: 47 of 54 fusion configurations did worse than the best single layer. And picking the deepest layer by default costs about 18 points of success rate on average, relative to the best layer.

> **A question worth asking.** GR00T N1 and ABot-M0 reach opposite conclusions, and the most visible difference is that ABot's backbone was pretrained on robot data. If robot pretraining makes the final layer usable, *what* does it change in the upper layers? One guess is that it repurposes them away from next-token prediction. Another is that it simply adds action-relevant information everywhere and the final layer happens to benefit most. These predict different things for a backbone fine-tuned on robot data with a frozen language head, and I have not seen anyone test them.

## Why the last layer is often not the best

There are three explanations in the literature. They are not competing; each accounts for a different part of the picture.

### Explanation 1: the last layers serve next-token prediction

The oldest explanation comes from language models, not robots. [Skean et al. (2025)](https://arxiv.org/abs/2502.02013) measured embedding quality layer by layer on 32 text tasks. Intermediate layers consistently beat the final layer, across transformers and state-space models. Their reading: the last layers become specialized for the pretraining objective. They are shaping a distribution over the next token, and some of the general-purpose information is gone by then.

[Lad et al. (2025)](https://arxiv.org/abs/2406.19384) reach a similar picture from a different direction. They delete or swap individual layers of a language model and see how much the output changes. Deleting early or late layers hurts a lot, while the model is remarkably robust to losing middle layers. From this they propose four stages: detokenization, feature engineering, prediction ensembling, and residual sharpening. The last two stages are about turning features into a next-token prediction.

If this is the whole story, an action head should read from somewhere before the "prediction" stages begin. It also explains why a robot-pretrained backbone might differ: once the upper layers are trained toward something other than text, they are no longer specialized for text.

### Explanation 2: an information bottleneck

[Liu et al. (2026)](https://arxiv.org/abs/2609.36118) give the most formal account. A good interface \(Z\) should keep information about the expert action \(A\) and drop information about the input \(X\) that is irrelevant to the action. Written roughly in information-bottleneck form:

$$
\max_{l}\; I(A; Z_l) - \beta\, I(X; Z_l \mid A).
$$

The key step is the data processing inequality. The full hidden state at layer \(l+1\) is a deterministic function of the full hidden state at layer \(l\), so

$$
I(A; H^{(l+1)}) \;\le\; I(A; H^{(l)}).
$$

Depth can never *add* information about the action. It can only rearrange it, and possibly let more irrelevant detail stay around. So the best trade-off can sit in the middle. Under their assumptions, the same argument shows that a fused set of layers carries the same action information as its shallowest member. That is one way to read their finding that fusion rarely helps.

They then test four cheap proxies for layer quality: InfoNCE, DiME, prompt-level matrix entropy, and dataset-level matrix entropy. InfoNCE agrees best with closed-loop success. Picking the layer with the highest InfoNCE score loses only about 3.7 points relative to the best layer, versus about 18 points for the deepest layer.

> **A note on what the inequality does not say.** The inequality is about the *whole* sequence \(H^{(l)}\). It says nothing about any single token, or about a pooled summary. One token at layer \(l+1\) can know much more about the action than the same token at layer \(l\), because attention has brought information in from other tokens. This is not a loophole in the theory; it is how transformers work. But it matters in practice. Most interfaces do not read the whole sequence losslessly: they pool, or they read a few query tokens, or they pass everything through a small head with limited capacity. For those, "deeper means less information" does not have to hold. We will see a clean example of this in the probe results below.

### Explanation 3: deep layers stop looking at the image

The third explanation is specific to vision. [DeepVision-VLA](https://arxiv.org/abs/2603.15618) (Luo et al., 2026) analyzes several VLAs during action generation and finds that the model's sensitivity to visual tokens drops in deeper layers. Attention to task-relevant image regions is sharp in shallow layers and fades higher up. Their fix is to inject features from a separate vision model into the deep layers.

[Kachaev et al. (2025)](https://arxiv.org/abs/2510.25616) add a related observation. When a VLM is fine-tuned into a VLA, its attention maps get worse: a pretrained VLM attends to the right object, while the fine-tuned VLA's attention becomes diffuse or misplaced, especially out of distribution. They also note that the most object-aligned attention in the base VLM tends to appear in the middle layers.

For manipulation, which needs precise spatial information, a layer that has stopped looking at the image is a poor interface no matter how good its language features are.

### What the three explanations share

All three say the final layer is not special. None of them says *which* layer to read. Explanation 1 says "before the prediction stages", but does not locate them. Explanation 2 says "where the trade-off is best", which is exactly what we want to know. Explanation 3 says "while the image is still being attended to", which again depends on the model.

It would help to have a single, measurable quantity that marks where the useful middle is. That is what the next section is about.

## A unified picture: Mix–Compress–Refine

[Queipo-de-Llano et al. (ICLR 2026)](https://arxiv.org/abs/2510.06477) connect two phenomena that had been studied separately.

- **Attention sinks** ([Xiao et al., 2024](https://arxiv.org/abs/2309.17453)): many attention heads put most of their weight on the first token, even though it carries no meaning.
- **Compression valleys** ([Skean et al., 2025](https://arxiv.org/abs/2502.02013)): the matrix entropy of the hidden states dips in the middle layers.

Their claim is that both come from one source: **massive activations**. These are a few activation values, usually on the first token, that are thousands of times larger than everything else ([Sun et al., 2024](https://arxiv.org/abs/2402.17762)). Sun et al. found that massive activations appear abruptly after a single layer, stay roughly constant regardless of the input, and fade in the last few layers. They act like fixed bias terms.

Queipo-de-Llano et al. prove that when one token's norm dominates the others, the representation matrix necessarily has one dominant singular value, so its entropy must be low. They then propose a three-phase picture of depth:

1. **Mix** (roughly the first 20% of depth): attention is diffuse, and tokens exchange information broadly.
2. **Compress** (roughly 20% to 85%): massive activations appear. The representation collapses toward one direction, and attention sinks limit further mixing.
3. **Refine** (the last 15%): the massive activations disappear, norms even out, and sharp, selective heads finish the prediction.

The phase boundaries are marked by the appearance and later disappearance of massive activations. The paper uses this to explain why embedding tasks do best at intermediate layers, while generation needs the full depth.

For a VLA, reading features for an action head is closer to an embedding task than to generation. So this picture makes a tempting prediction: **the best layer is around where compression begins.** If that were true, we could find the best layer from a forward pass over a few hundred frames, without training any action heads.

Two cautions before testing it. First, [Sun, Canziani, LeCun & Zhu (2026)](https://arxiv.org/abs/2603.05498) show that massive activations and attention sinks can be separated: changing the normalization setup can remove the massive activations while keeping the sinks. So "two sides of the same coin" may hold for standard pre-norm decoders without being a law of transformers. Second, compression is not the only geometric story about the middle layers. [Cheng et al. (ICLR 2025)](https://arxiv.org/abs/2405.15471) measure the *intrinsic dimension* of the representations and find a *peak*, not a valley, in the middle layers, which they tie to abstract linguistic processing. The two measurements are of different things: one is about how the tokens of one input spread out, the other about the shape of the data manifold across inputs. They are not necessarily in conflict, but they warn against reading "compression" as "the model is throwing information away".

## Measurements: what the valley and the probes can tell us

I ran a small set of measurements to test the prediction above. Everything here is a forward pass over frozen backbones plus some linear algebra. There is no closed-loop evaluation.

**Setup.**

- **Backbones**: Qwen3-VL-2B-Instruct (28 layers) and Cosmos-Reason2-2B (28 layers), the two public backbones from the Layer Mystery study, plus Qwen2.5-VL-3B-Instruct (36 layers) as a different architecture.
- **Data**: 4,096 frames from LIBERO, spread evenly over its 40 tasks. Each frame comes with the instruction and the next 16 actions (7-D each). One 256×256 camera image per frame.
- **Entropy**: computed per input with the prompt-level protocol from the Layer Mystery appendix, on 512 frames.
- **Probes**: ridge regression to the 16×7 action chunk, 3-fold cross-validation split by episode so that near-duplicate frames never sit on both sides.

### Finding 1: the valley is one token

Here is matrix entropy, layer by layer, for the three backbones.

![Removing a single token removes the compression valley.](figures/fig1_entropy.png)

*Matrix entropy per layer. Green: the standard protocol, all tokens. Red: the same with the first token removed. Blue dashed: the same with the largest-norm token removed. Gray lines mark the best layers reported by Layer Mystery.*

In both Qwen3-architecture models (Qwen3-VL-2B and Cosmos, which is built on it), the entropy falls off a cliff at layer 3, from about 3.2 to 0.4 nats. That is an effective dimension going from about 24 to about 1.5. It stays low until about layer 10 and then slowly recovers. This is the compression valley, and it is large.

Now remove **one row**, the first token, before computing the entropy. The valley disappears. The red curve is smooth and mostly rising. Removing the 3 or 10 largest-norm tokens instead gives the same curve.

What happens at layer 3 is easy to see in the norms. The first token's norm jumps from about 130 to about 17,500 in a single layer, a factor of about 130. From then until the last block it is the largest token in every input. Its norm is also almost the same for every input: across all 7,102 frames, its coefficient of variation is under 0.5%. In other words, it is a massive activation in exactly the sense of Sun et al.: abrupt, input-independent, and huge.

(In Qwen-family chat templates the first token is `<|im_start|>`, not a BOS token. It plays the same role.)

Qwen2.5-VL-3B behaves differently. Its first token also grows, but only to about 3,500, and the entropy dips by only about 12%. There is no valley worth the name. So this is a property of the Qwen3 architecture, not of every Qwen model.

There is one more feature in the Qwen2.5 panel: a sharp dip at layer 31 that removing the first token does **not** fix. Here the norms tell the story again. At layer 31 the first token's norm drops from about 4,000 to about 200, and a *different* token takes over with a norm of about 6,000. Removing the largest-norm token instead of the first one removes most of that dip (entropy goes from 2.96 back to 3.79). Same mechanism, different token.

### A short derivation: when does one token collapse everything?

It is worth asking why one token out of about 85 can drag the entropy of the whole matrix down to nearly zero. Removing one row out of 85 should barely matter, unless that row affects all the others. It does, through the mean.

Let the first token be \(h_0 = s\,u\) with \(\lVert u \rVert = 1\) and \(s\) large, and let the other \(n-1\) tokens have norms around \(r\). The entropy protocol first subtracts the mean over tokens:

$$
\mu = \frac{1}{n}\sum_{j} h_j = \frac{s}{n}\,u + \mu', \qquad \mu' = \frac{1}{n}\sum_{j\ge 1} h_j .
$$

For every other token \(i \ge 1\), the centered row is

$$
h_i - \mu = \underbrace{(h_i - \mu')}_{\text{size} \,\sim\, r} \;-\; \underbrace{\frac{s}{n}\,u}_{\text{size}\, s/n} .
$$

Every centered row now contains the **same** vector \(-\tfrac{s}{n}u\). If that shared part is larger than each row's own part, then after each row is normalized to unit length, all rows point roughly along \(-u\). The first token's own centered row points along \(+u\). The Gram matrix becomes close to rank one, and the entropy goes to zero.

So the quantity that controls the collapse is not \(s\) alone, but

$$
\rho \;=\; \frac{s/n}{r},
$$

the shared contamination divided by the typical size of a token. Collapse needs \(\rho \gtrsim 1\). Without the centering step, the large row would just be one unusual row among 85, and the entropy would barely move.

This is checkable. Take \(s\) as the largest token norm (the first token, except in the last few layers of Qwen2.5-VL), \(r\) as the median token norm, and \(n\) as the sequence length, all measured directly:

![The ratio rho predicts the entropy across all three backbones.](figures/fig2_ratio.png)

*Left: in Qwen3-VL-2B the first token's norm is flat from layer 3 to layer 27, while the median token norm grows about 25 times. Where the dashed line crosses the gray one, \(\rho = 1\). Right: matrix entropy against \(\rho\) for every layer of all three backbones.*

The points from all three backbones fall on roughly one curve. Entropy is high while \(\rho\) is small and collapses once \(\rho\) passes about 1. Within each Qwen3-architecture model, the rank correlation between \(\rho\) and the entropy drop is 0.91–0.92. The rank correlation with the first token's norm alone is about zero, because that norm is flat.

The derivation also explains two things that looked odd.

- **Why Qwen2.5-VL has no valley.** Its \(\rho\) never gets above about 0.5. The massive activation exists, but it is not large enough relative to the other tokens.
- **Why the valley ends early.** In Qwen3-VL-2B the massive activation persists until the very last block, yet the entropy has mostly recovered by layer 20. The first token did not shrink; **every other token grew**. The median norm goes from about 70 at layer 3 to about 1,800 at layer 27. \(\rho\) drops below 1 around layer 17, which is exactly where the entropy climbs back.

> **A question worth asking.** In Mix–Compress–Refine, the end of the compress phase is marked by the *disappearance* of massive activations. In these VLMs, the entropy valley ends roughly ten layers before that happens, because the rest of the residual stream catches up in norm. So which boundary is the real one? If "compression" is defined by entropy, it ends when \(\rho\) falls below 1. If it is defined by attention sinks or by massive activations, it ends much later. These are different events, and a theory of depth-wise phases should probably say which one it means.

### Finding 2: the valley cannot track the best layer

Now the prediction. Does the start of the valley line up with the best layer?

| Backbone | Valley starts | Best on LIBERO | Best on CALVIN |
| --- | --- | --- | --- |
| Qwen3-VL-2B | 3 | **3** | 16 |
| Cosmos-Reason2-2B | 3 | 15 | 11 |
| Qwen2.5-VL-3B | no valley | — | — |

One match out of four. And the match is the kind that should make us suspicious, not happy. Here is why.

The valley is caused by a token whose norm is the same for every input. So the valley's location is a property of the **weights**, not of the data. Feeding CALVIN frames instead of LIBERO frames would not move it. But the best layer for Qwen3-VL-2B moves from 3 to 16 when the benchmark changes. A quantity that cannot depend on the task cannot predict an optimum that does. At best, it can coincide with it on one task.

This is consistent with what Layer Mystery reports from the closed-loop side: among their four proxies, both prompt-level and dataset-level matrix entropy did worse than InfoNCE. The derivation above suggests one reason. Their action head applies a LayerNorm to each token separately before reading anything, as most transformer heads do. In what the head actually sees, a single huge token does not contaminate the others. The entropy protocol's centering step does exactly that contamination.

The practical takeaway is narrow but useful: **before reading anything into an entropy curve, remove the largest few tokens and see if the shape survives.** In these backbones it does not.

### Finding 3: linear probes saturate early, and the details depend on the ridge

The next candidate is the linear probe. If a layer's features let a linear map predict the next 16 actions well, perhaps that is the layer to read.

I probe two pooled features at every layer:

- **image tokens**: the mean over all image tokens;
- **last text token**: the hidden state of the final token of the prompt, which is the token a language model would use to predict what comes next.

As a baseline, a probe on the robot's 8-D proprioceptive state alone (no vision at all) reaches \(R^2 = 0.33\). Any claim that vision features "contain action information" should be read against that number.

![Probe R^2 per layer, with the ridge strength tuned per layer (solid) or fixed (dashed).](figures/fig3_probe.png)

*Linear probe from each layer to the 16×7 action chunk. Solid: ridge strength tuned per layer. Dashed: one fixed small ridge strength for all layers. Red: robot state only.*

Three observations.

**The image features saturate almost immediately.** In both Qwen3-architecture models, the image-token probe peaks around layers 4–6 at about \(R^2 = 0.55\), and is already near 0.48–0.50 at layer 1. Qwen2.5-VL is flat from layer 1 to layer 12. After the peak, image features slowly lose action information, ending around 0.39–0.46 at the last layer. Shallow layers being the most "visual" is in line with Explanation 3.

**The last text token gains information with depth.** At layer 0 it is just the embedding of a fixed template token and knows nothing (\(R^2 = 0.04\)). It then rises steadily, overtakes the image features around the middle of the stack (layer 14 in Qwen3-VL-2B, about 15 in Cosmos, about 13 in Qwen2.5-VL), and stays on a plateau to the end. This is the example promised earlier: the data processing inequality limits the whole sequence, but a single token can keep learning about the action as attention pulls information into it.

The two sources mostly overlap. In Qwen3-VL-2B, concatenating the best image layer with the best text layer raises \(R^2\) from about 0.55 to about 0.60. So most of what the text token gains is information that was already in the image tokens, moved to a new place.

**How you fit the probe changes the conclusion.** The dashed lines use one fixed, small ridge strength for every layer, which is a common default. With it, the image features seem to fall apart with depth: \(R^2\) drops to 0.31 in Qwen3-VL-2B and to 0.18 in Qwen2.5-VL. With the ridge tuned per layer, most of that drop disappears. The deep image features did not lose the information. They became harder to read without regularization: deep image features need a larger ridge strength than shallow ones (in Qwen2.5-VL, about three times larger or more). An under-regularized probe overfits to whatever action-irrelevant variation those layers carry, and reports that as "no information".

Put together, the probe curves are flat over wide ranges. In Qwen3-VL-2B, the image probe stays within 0.01 of its best value over four layers, and the text probe over seven. Those differences are about the size of the variation between folds. **Linear decodability from a single frame saturates too early and too broadly to choose a layer.** This fits Layer Mystery's preference for a contrastive proxy (InfoNCE), which is trained and scored differently from a regression probe.

> **A question worth asking.** If the image tokens are most informative at layer 5 and the text token at layer 15, then "the best layer" is not a property of the backbone alone. It is a property of the backbone *and of what the interface reads*. An interface that reads the full sequence, one that pools image tokens, and one that reads a few learned query tokens could each have a different best layer on the same backbone. This might explain part of the disagreement in the table at the top. In Layer Mystery, which reads the full sequence, Cosmos on LIBERO peaks at layer 15, right where the two probe curves cross here. But Qwen3-VL-2B on LIBERO peaks at layer 3, nowhere near its crossover. With four data points, this is a question, not a pattern.

### Limitations

These are measurements, not a method, and they have clear limits.

- **No closed-loop evaluation.** Every claim about "best layers" is borrowed from Layer Mystery.
- **Three backbones, one benchmark.** I could not include Eagle-2, which GR00T N1 uses, because its tokenizer is not publicly available. I also could not include π0's PaliGemma, which is the only backbone here whose first token is a true BOS token and the only one fine-tuned on large-scale robot data. That leaves the robot-pretraining question from the first section untested.
- **One camera.** Layer Mystery feeds two cameras (external and wrist). I used one.
- **Probe tuning.** The ridge strength for each layer was picked as the best on the held-out folds, which is slightly optimistic. The bias is the same at every layer, so the shapes of the curves are comparable, but the absolute numbers are a little high.

## Open questions

The questions raised along the way, in one place:

| Question | What existing work shows | What seems to be missing |
| --- | --- | --- |
| What does robot pretraining change in the upper layers? | A robot-pretrained backbone prefers the final layer ([ABot-M0](https://arxiv.org/abs/2602.11236)); general VLMs prefer the middle | A before/after comparison on the same backbone |
| What ends the "compress" phase? | Mix–Compress–Refine ties phase boundaries to massive activations | In these VLMs, entropy recovers ~10 layers before massive activations vanish |
| Is the best layer a property of the backbone, or of the backbone plus the interface? | Image and text tokens peak at very different depths | The same backbone and benchmark with several interfaces |
| What cheap signal predicts closed-loop success? | InfoNCE beats entropy-based proxies ([Layer Mystery](https://arxiv.org/abs/2609.36118)); linear probes saturate early | An account of *why* the contrastive proxy works when the others don't |

If I had to compress the post into a few practical rules:

1. **Do not default to the last layer.** On general-purpose VLMs it costs a lot. Sweep a few layers, or rank them with InfoNCE.
2. **Do not pick a layer from an entropy curve.** First check whether one token dominates it. In the backbones here, one token *is* the curve.
3. **When probing layers, tune the regularization per layer and report a state-only baseline.** Otherwise depth trends can be artifacts of the fit.
4. **Choose the layer and the tokens together.** Where the action information lives depends on which tokens you read.

## Citation

```bibtex
@article{zheng2026whichlayer,
  title   = {Which Layer Should a VLA Read? Middle Layers, Compression Valleys, and Probes},
  author  = {Zheng, Yuxi},
  journal = {yuxi1000.github.io},
  year    = {2026},
  month   = {Nov},
  url     = {https://yuxi1000.github.io/posts/which-layer-should-a-vla-read/}
}
```

## References

1. NVIDIA (2025). [GR00T N1: An Open Foundation Model for Generalist Humanoid Robots](https://arxiv.org/abs/2503.14734).
2. NVIDIA. [Isaac GR00T N1.7 FAQ](https://github.com/NVIDIA/Isaac-GR00T/blob/main/FAQ.md).
3. Yang, Y., et al. (2026). [ABot-M0: VLA Foundation Model for Robotic Manipulation with Action Manifold Learning](https://arxiv.org/abs/2602.11236).
4. Wang, Y., et al. (2025). [VLA-Adapter: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model](https://arxiv.org/abs/2509.09372). AAAI 2026.
5. Shukor, M., et al. (2025). [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844).
6. Black, K., et al. (2024). [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164).
7. Liu, Y., Yang, L., Xie, F., Ames, A., & Yue, Y. (2026). [The Layer Mystery of VLA: An Information-Theoretical Analysis of VLA Latent Interface](https://arxiv.org/abs/2609.36118).
8. Skean, O., et al. (2025). [Layer by Layer: Uncovering Hidden Representations in Language Models](https://arxiv.org/abs/2502.02013). ICML 2025.
9. Lad, V., Lee, J. H., Gurnee, W., & Tegmark, M. (2025). [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384). NeurIPS 2025.
10. Luo, Y., et al. (2026). [Look Before Acting: Enhancing Vision Foundation Representations for Vision-Language-Action Models](https://arxiv.org/abs/2603.15618).
11. Kachaev, N., et al. (2025). [Don't Blind Your VLA: Aligning Visual Representations for OOD Generalization](https://arxiv.org/abs/2510.25616). ICML 2026.
12. Queipo-de-Llano, E., Arroyo, Á., Barbero, F., Dong, X., Bronstein, M., LeCun, Y., & Shwartz-Ziv, R. (2026). [Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin](https://arxiv.org/abs/2510.06477). ICLR 2026.
13. Xiao, G., et al. (2024). [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). ICLR 2024.
14. Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762). COLM 2024.
15. Sun, S., Canziani, A., LeCun, Y., & Zhu, J. (2026). [The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks](https://arxiv.org/abs/2603.05498).
16. Cheng, E., et al. (2025). [Emergence of a High-Dimensional Abstraction Phase in Language Transformers](https://arxiv.org/abs/2405.15471). ICLR 2025.
