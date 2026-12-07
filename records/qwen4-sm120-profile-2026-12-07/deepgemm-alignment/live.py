import torch
from vllm.triton_utils import tl, triton
@triton.jit
def _live_kernel(
    input_ptr,
    output_q_ptr,
    output_scale_ptr,
    live_ptr,
    M,
    input_stride_m,
    output_q_stride_m,
    output_scale_stride_k,
    clamp_limit,
    alpha,
    beta,
    N: tl.constexpr,
    GROUPS_PER_ROW: tl.constexpr,
    PACKS_PER_ROW: tl.constexpr,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PACKS_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
):
    GROUPS_PER_PACK: tl.constexpr = 4
    hidden_size: tl.constexpr = N // 2

    pack_tile = tl.program_id(0)
    row_start = tl.program_id(1).to(tl.int64) * BLOCK_M
    row_step = tl.num_programs(1).to(tl.int64) * BLOCK_M

    groups_per_cta: tl.constexpr = PACKS_PER_CTA * GROUPS_PER_PACK
    elems_per_cta: tl.constexpr = groups_per_cta * GROUP_SIZE
    col_start = pack_tile * elems_per_cta
    col_offsets = tl.arange(0, elems_per_cta)
    row_offsets = tl.arange(0, BLOCK_M)
    pack_offsets = tl.arange(0, PACKS_PER_CTA)

    col_mask = (col_start + col_offsets) < (GROUPS_PER_ROW * GROUP_SIZE)

    # persistent with grid_m-stride loop
    while row_start < M:
        rows = row_start + row_offsets
        row_mask = rows < M
        rows = tl.load(live_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        input_row_start = rows[:, None] * input_stride_m
        output_row_start = rows[:, None] * output_q_stride_m

        gate_flat = tl.load(
            input_ptr + input_row_start + col_start + col_offsets[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        up_flat = tl.load(
            input_ptr
            + input_row_start
            + hidden_size
            + col_start
            + col_offsets[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )

        gate = tl.reshape(gate_flat, (BLOCK_M, groups_per_cta, GROUP_SIZE)).to(
            tl.float32
        )
        up = tl.reshape(up_flat, (BLOCK_M, groups_per_cta, GROUP_SIZE)).to(tl.float32)

        if HAS_CLAMP:
            gate = tl.minimum(gate, clamp_limit)
            up = tl.clamp(up, -clamp_limit, clamp_limit)

        # Unified gated activation: silu == swigluoai with alpha=1, beta=0.
        #   glu = gate * sigmoid(alpha * gate); y = (up + beta) * glu
        glu = gate / (1.0 + tl.exp(-gate * alpha))
        y = (up + beta) * glu
        # Round through bf16 to match unfused precision path
        y = y.to(tl.bfloat16).to(tl.float32)

        absmax = tl.max(tl.abs(y), axis=2)
        scale_raw = tl.maximum(absmax / fp8_max, 1e-10)
        exponent = tl.ceil(tl.log2(scale_raw))
        scale = tl.math.exp2(exponent)

        y_q = tl.clamp(y / scale[:, :, None], fp8_min, fp8_max)

        y_q_flat = tl.reshape(y_q, (BLOCK_M, elems_per_cta))
        tl.store(
            output_q_ptr + output_row_start + col_start + col_offsets[None, :],
            y_q_flat.to(output_q_ptr.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )

        scale_byte = tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.int32)
        scale_bytes = tl.reshape(scale_byte, (BLOCK_M, PACKS_PER_CTA, GROUPS_PER_PACK))
        shifts = tl.arange(0, GROUPS_PER_PACK) * 8
        packed_scale = tl.sum(scale_bytes << shifts[None, None, :], axis=2)

        scale_pack = pack_tile * PACKS_PER_CTA + pack_offsets
        scale_ptrs = (
            output_scale_ptr
            + scale_pack[None, :] * output_scale_stride_k
            + rows[:, None]
        )
        tl.store(
            scale_ptrs,
            packed_scale,
            mask=row_mask[:, None] & (scale_pack[None, :] < PACKS_PER_ROW),
        )

        row_start += row_step



def live(x,out,scale,idx):
    rows=idx.numel()
    _live_kernel[(1,rows)](x,out,scale,idx,rows,x.stride(0),out.stride(0),scale.stride(1),
                          0.,1.,0.,x.shape[1],4,1,-448.,448.,128,1,1,False,0,num_warps=4)
