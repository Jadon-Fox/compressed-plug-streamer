# Project 6 — Compressed Plug Streamer (Mojo 1.0 Native Package).
# Reversible 0-ULP IEEE BF16/FP32 bitplane model compression, 3-Zone RAM-to-VRAM streaming
# topology, model-internal activation pointers, SafeTensors header reader, and max.gpu kernels.

from .causal_ledger import (
    CausalBitLedgerRecord64,
    CPS_M4_RECORD_BYTES,
    CPS_M4_SCHEMA_STR,
    compute_castagnoli_crc32c,
    fnv1a32_mechanism_id,
    parse_causal_bit_ledger_record64,
)
from .bitplane import (
    CPS_TIER0_BASE_4B,
    CPS_TIER1_PROG_8B,
    CPS_TIER2_EXACT_BF16,
    CPS_TIER3_EXACT_FP32,
    CompressedBitplaneMatrix,
    OutlierPatch8,
    decode_u32_matrix,
    encode_u32_matrix,
    inflate_inline_u32,
)
from .safetensors import (
    SafeTensorEntry,
    parse_safetensors_header_bytes,
)
from .topology_and_pointers import (
    ChannelPlanEntry,
    InteriorCalibEntry,
    RecencyBitsetW8,
    SrripArenaW16,
    reconcile_pointer_miss_delta,
    validate_interior_calib,
)
from .gpu_kernels import (
    CPS_GPU_BLOCK,
    gpu_gqa_causal_attention_kernel,
    gpu_htile_bitplane_gemv_kernel,
    gpu_pointer_rmsnorm_kernel,
    gpu_rope_inplace_kernel,
    gpu_swiglu_kernel,
)
