# Reject

The main-text corrections are appropriate: they repair the draw-band accounting, distinguish storage dtype from arithmetic precision, replace “exact arithmetic” with an FP64 accuracy anchor, clarify engine labels, and improve navigation and attribution. The accepted matched-reference intervention remains intact. Rejection concerns the newly added supplementary decision rule and its candidate-margin validation, not the previously accepted contribution.

**The new experiment does not implement the benchmark predicate it is meant to validate.** In `s155_c1_candidate_margin.py`, inside `kernels/producers_v7.tar.gz`, `verdict_flip_counts` tests

$$
|C-R_j|\leq g+g|R_j|.
$$

The benchmark predicate identified in §2.4 and the accepted review is candidate-scaled:

$$
|C-R_j|\leq g+g|C|.
$$

Both the element-level counts and whole-tensor verdicts in the new producer use the former. The accepted 2,016-cell orientation comparison concerns the old convolution population; §2.4 explicitly limits its certificate to that population. It does not validate these 16 new GEMM rows.

The distinction can hide precisely the event this experiment seeks. At $g=10^{-4}$, take $C=0$, $R_A=9.9999\times10^{-5}$ and $R_B=1.00001\times10^{-4}$. Both reference-scaled checks pass, whereas the candidate-scaled check passes against $R_A$ and fails against $R_B$. Both references are well inside the accuracy budget relative to $H=10^{-4}$, and their normalized separation is much smaller than one. The same pass/fail pattern survives rounding these references to FP32. Thus small reference separation and zero reference-scaled flips do not certify zero benchmark flips.

I independently recomputed the submitted summaries: all three arms have zero recorded element flips at both gates over 134,584,749 elements per arm; the maximum reported reference separation is 0.8138362232. These are consistent records of the implemented predicate. They do not establish the claimed benchmark-verdict result. The retained scoring fields contain counts and booleans, without the candidate-scaled margins needed to settle this question from those records. I am not asserting that benchmark flips actually occurred in these rows; their absence remains unverified. Recompute the new experiment with the benchmark's argument orientation, or explicitly restrict its result to a reference-scaled diagnostic and withdraw the benchmark-agreement interpretation.

**The new deliverables still mix descriptive evidence with unsupported decision language.** The withdrawal in `s156_summary.json` and `DISPOSITIONS.md` is welcome. Nevertheless, `s155_summary.json` still reports `C1_INVARIANCE_HOLDS`, and the producer selects that branch from separation at most one plus no flips among the tested arms. Neither condition establishes invariance for other candidates. Rename that outcome to describe the finite observation and distinguish the measured reference-separation statistic from a bound on candidate verdict changes. The instruction column should also state directly that switching C2/C3/C5 tasks to an accuracy anchor changes the evaluation contract; it is not a validated way to reproduce benchmark agreement.

The other new accounting is sound: the cards reproduce class counts 31/27/27/0/106, the C3 composition of two convolution, 24 transposed-convolution and one GEMM task, and 25 banded versus 166 unbanded cards. I inspected the producer and recomputed retained-data summaries; I did not rerun GPU experiments.

A focused revision can retain the main-text corrections and present the corrected candidate experiment as limited supporting evidence. Consolidate the class definitions, actual predicate, finite observation and contract limitation into one explanatory appendix; the cited `paper/ATLAS_A30.md` explanation is absent from the supplied supplement. Remove or clearly supersede conflicting instruction artifacts. These repairs do not require splitting the existing contribution into another paper.
