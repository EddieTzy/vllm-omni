# SM120 routed activation quantization in target verification

The main wheel's DeepGemmExperts.apply selects prefix-sum expert layout on eligible SM90/SM100 paths. SM120 takes the dense activation launch with expert_ends=None. The FC1 output passed to the activation has M_sum rows, including padding. The dense packed FP8 quantizer loops over that extent. Passing grouped_layout directly as expert_ends on SM120 would misinterpret the row-to-expert mapping as a table of expert ends.

In the stored rank-0 Arena trace all 1,134 packed quantizer launches used a grid of (1, 4096, 1). The 27 annotated C16 target windows each verified 48 positions, or 384 valid top-8 assignments. The grid is a count of CTAs, not a row count. Quantization was 5.87% of 710.98 ms summed target kernel durations, approximately 1.55 ms per window across layers. This is not recoverable wall time.

The inverse-permutation alternative was previously measured in ../deepgemm-alignment on ordinary decode, including a byte/scale match on all valid rows. Its C8 figures do not measure MTP C16. A service comparison should preserve the two GEMMs' layout and the activation's exact configured clamp and gate parameters, use inv_perm only for known valid local assignments, and check both the downstream expert output and HTTP measurements. No new GPU result for verification is available in this audit.
