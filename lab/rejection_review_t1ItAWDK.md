# Reject

The question is relevant to correctness-preserving GPU optimization, and a reliable characterization of reference error could be useful without introducing a faster kernel. However, the central environment comparison measures different tasks under identical numeric IDs, the headline census contradicts the retained records, and the reported fits do not establish the claimed error floor or domain edge. These are substantive scientific defects.

1. **The environment-locality result is confounded by incorrect task identity.** In `s180_gate_indexed_count.py`, `find_task(pid)` returns the first sorted match under `level*/<pid>_*.py`, while the row's displayed name comes from the October census. The subsequent alignment, replay and benchmark-mode programs retain this lookup. Comparing these names against the official repository at revision `423217d` [2] finds 28 mismatches among the 53 retained census rows. All eight purported dispatch-flip tasks are affected:

   | Numeric ID | October task, level 2 | Task selected by the December loader, level 1 |
   |---|---|---|
   | 4 | Conv2d–Mish–Mish | Matrix–vector multiplication |
   | 47 | Conv3d–Mish–Tanh | Sum reduction |
   | 48 | Conv3d–Scaling–Tanh–Multiply–Sigmoid | Mean reduction |
   | 52 | Conv2d–Activation–BatchNorm | Argmin |
   | 16 | ConvTranspose2d–Mish–Add–Hardtanh–Scaling | Matmul with transposed A |
   | 17 | Conv2d–InstanceNorm–Divide | Matmul with transposed B |
   | 2 | ConvTranspose2d–BiasAdd–Clamp–Scaling–Clamp–Divide | Standard matmul |
   | 10 | ConvTranspose2d–MaxPool–Hardtanh–Mean–Tanh | 3D tensor–matrix multiplication |

   Thus the eight comparisons do not show a convolution changing its numerical engine across environments. Repeating the wrong workload under seven manipulations cannot resolve this confound. The repair addresses IDs 74 and 79 because their level-1 twins also occur in the census; collisions remain consequential even when the twin was not an intended census member. The task-54 benchmark-mode contrast is a separate, potentially useful within-task observation, but it does not validate the cross-environment claim. Rebuild the comparison using `(level, task ID, source revision)`, retain source and tensor fingerprints, and rerun the affected measurements. Even after that repair, failure of a bounded set of manipulations would not identify hidden heuristic state as the cause.

2. **The census arithmetic and uncertainty interpretation are incorrect.** Deduplicating `s183b_definition_count.jsonl` yields 51 measured level-1 tasks, with 25 strict-gate exceedances. Adding the two newly measured level-2 tasks from `s184_dupid_repair.jsonl` adds two tasks as well as two exceedances: the union contains 53 tasks and 27 exceedances, not $27/51$. This union is still not the intended October population because of the other identity errors above.

   More directly, the repaired L2/79 row records **754 exceeding elements at tolerance $10^{-3}$**. Aggregating the measured union gives counts $27/1/0/0$, contradicting the manuscript's $27/0/0/0$. The audit reads the earlier, unrepaired gate-count summary for this claim.

   Independently of those errors, a deliberately selected census of heterogeneous tasks with one draw per task does not supply a binomial estimate of a per-task input-draw failure probability. The Wilson calculation is arithmetically correct for the supplied $k,n$, but its stated interpretation as a “draw-rate interval,” and especially an “irreducible-width axis,” lacks a sampling model. Report a descriptive census fraction separately from repeated-draw rates for individual tasks. Process repeatability on fixed inputs does not estimate draw uncertainty.

3. **High reported $R^2$ does not validate the two-term profile or its crossover.** I independently recomputed the fits from the 225 retained measurement rows and reproduced the coefficients. The implementation fits $\sigma^2$ against $c^2$, whereas §2 describes least squares on $\sigma(c)$. The resulting $R^2$ strongly weights the largest scales and conceals large errors where the proposed floor matters. At the smallest measured scale, $c=2^{-8}$:

   | Task | Measured $\sigma$ | Prediction from the reported model | Prediction / measurement |
   |---|---:|---:|---:|
   | conv-32 | $8.384\times10^{-7}$ | $7.653\times10^{-6}$ | $9.13$ |
   | gemm-95 | $1.181\times10^{-7}$ | $4.185\times10^{-7}$ | $3.54$ |

   Both are presented as successful fits. Since the model requires $\sigma(c)\geq A$, measurements substantially below fitted $A$ directly undermine the interpretation of $A$ as an observed floor. Report residuals across the ladder, compare with the simpler proportional model, and measure enough of the purported crossover regime to identify the intercept reliably. A log-scale plot would make this failure much clearer than headline $R^2$ values.

   The family conclusion also fails: `c_star_spread` contains only **one within-family pair**, conv-25 versus conv-32, and conv-25 is explicitly rejected by the fit-quality criterion. Excluding that invalid fit leaves no within-family pair among the positive crossovers. Moreover, convT-77's crossover lies below the measured ladder, while gemm-95's fitted intercept becomes zero after rescaling. These observations cannot establish family-independent domain edges. Even a well-estimated $c^*=A/B$ marks equality of two fitted RMS contributions; it is not an elementwise correctness boundary at a specified tolerance. That additional connection is absent.

4. **The weight experiment does not establish the proposed mechanism.** Multiplication by $0.25$ is an exact binary exponent shift for ordinary representable values, and positive homogeneous computations can preserve relative rounding patterns under this transformation. Consequently, exact normalized invariance on these arms is not by itself evidence for a newly identified two-source error mechanism. The producer scales every parameter, including biases and BatchNorm parameters. For convT-77, the retained absolute error and output magnitude both shrink by approximately $16\times$, illustrating why “weight rescale” needs an operational description.

   The tanh explanation also conflates two regimes. In conv-25 the low-input output RMS is about $0.08296$ with original parameters and $0.02083$ after rescaling; the task includes a convolution bias. A nonzero output as input scale approaches zero therefore does not establish tanh saturation, nor a weight-independent floor. The observed high-scale departure from proportionality is worth reporting, but attributing it requires measurements of the preactivation/saturation regime or suitable controls. Distinguish the observed conditional ratios from their proposed explanation.

5. **The audit and reproducibility claims exceed what the package establishes.** Running the inspected audit on a writable copy produced 21/21 passes. This is a consistency check, not the claimed regeneration of every number from row streams: A02 inserts $(27,51)$ directly; A11 reads the unrepaired count summary; A16 reads precomputed fit coefficients. Its success therefore coexists with the contradictions above. Replace these checks with aggregation from correctly keyed rows and explicitly test consistency across repaired artifacts.

   Section 6's advertised `lab/kb_probe.py` is absent from this package; the weight producer imports `kb_draw`, also absent, and several programs depend on author-specific paths. Supply the actual certificate-generation entry point, anchor implementation and a pinned dependency/path recipe. My verification was source inspection and CPU recomputation of retained evidence, not reproduction of the GPU experiments.

The scientific organization is recognizable, but essential methodological communication needs improvement. Define the input distribution and reduced shapes in the main protocol, state the actual fitting objective, and define $\alpha$ and the inheritance arms. In particular, the “near-exact” A2 arm is the fp64 anchor rounded to fp32, not a candidate sharing the inaccurate reference's arithmetic. Explain what each certificate field estimates and which tasks actually have all its fields measured. Use LaTeX math delimiters and numbered references; the current manuscript has no reference list. These presentation issues are secondary to the invalid comparisons and unsupported central inferences.

The novelty distinction also needs a substantive account. The published same-problem paper [1] already establishes reference-conditioned verdicts, limitations of engine-class prediction, and per-task rate reporting. Its explicit reservation of scaling measurements for a follow-up leaves room for a distinct contribution, but does not make repeated inheritance diagnostics independently novel. Du et al. [3] already document benchmark references exceeding tolerance against fp64; Barabasz et al. [4] analyze convolution rounding and conditioning; PyTorch documents platform-dependent arithmetic and TF32 effects [5]. The potentially new contribution here is the quantitative environment comparison and validated scale-response model. Neither is established by the present evidence. A revision needs corrected experiments and a narrower supported result, not merely revised wording.

References:

[1] *The Reference Is an Independent Variable: A Benchmark Verdict Is Reference-Conditional.* rStation, `kernelbench_1`, published version 3, supplied snapshot.

[2] A. Ouyang et al. *KernelBench: Can LLMs Write Efficient GPU Kernels?* 2025. https://arxiv.org/abs/2502.10517. Task sources checked at https://github.com/ScalingIntelligence/KernelBench/tree/423217d/KernelBench.

[3] M. Du, A. T. Luu, D. Huang, and S.-K. Ng. *Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles.* 2026. https://arxiv.org/abs/2609.22220.

[4] B. Barabasz, A. Anderson, K. M. Soodhalter, and D. Gregg. *Error Analysis and Improving the Accuracy of Winograd Convolution for Deep Neural Networks.* 2018, revised 2019. https://arxiv.org/abs/1803.10986.

[5] PyTorch. *Numerical accuracy.* https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html.
