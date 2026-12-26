"""Zero-dependency closed-form GPU inference physical Roofline upper-bound calculator.

Computes exact parameter/KV-cache footprints (`EXACT`) and 100% hardware-peak
physical upper bounds (`BOUND`, R_ideal) with zero assumed engineering efficiency
factors. User-chosen target ratios (`target_ratio`, e.g. 0.80) apply directly to
the physical upper bound R_ideal so compute/HBM utilization, communication overlap,
and kernel/speculative-decoding gains stay inside the RSI optimization space.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

DTypeName = Literal["bf16", "fp16", "fp8", "int4"]
TrustLevel = Literal["EXACT", "BOUND"]

DTYPE_BYTES: dict[DTypeName, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True, slots=True)
class GpuSpec:
    """Single-GPU hardware specifications (dense Tensor Core peaks, no 2:4 sparsity)."""

    name: str
    vram_gb: float
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float
    default_hourly_usd: float

    def peak_flops(self, dtype: DTypeName) -> float:
        if dtype in ("fp8", "int4"):
            return self.fp8_tflops * 1e12
        return self.bf16_tflops * 1e12


GPU_SPECS: dict[str, GpuSpec] = {
    "H100_SXM": GpuSpec("H100_SXM", 80.0, 3.35, 989.0, 1979.0, 7.79),
    "H200_SXM": GpuSpec("H200_SXM", 141.0, 4.80, 989.0, 1979.0, 9.50),
    "B200_SXM": GpuSpec("B200_SXM", 192.0, 8.00, 2250.0, 4500.0, 14.00),
    "A100_SXM_80GB": GpuSpec("A100_SXM_80GB", 80.0, 2.04, 312.0, 312.0, 3.50),
}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Text-backbone architecture parameters parsed from HuggingFace config.json."""

    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool = False
    swiglu: bool = True
    num_full_attention_layers: int | None = None
    linear_num_key_heads: int = 0
    linear_key_head_dim: int = 0
    linear_num_value_heads: int = 0
    linear_value_head_dim: int = 0
    linear_state_bytes: int = 2
    num_experts: int = 1
    num_experts_per_tok: int = 1
    indexer_budget: int = 0
    indexer_compress_ratio: int = 1
    indexer_n_heads: int = 0
    indexer_head_dim: int = 0

    @property
    def full_attention_layers(self) -> int:
        return self.num_layers if self.num_full_attention_layers is None else self.num_full_attention_layers

    @property
    def linear_attention_layers(self) -> int:
        return max(0, self.num_layers - self.full_attention_layers)

    @classmethod
    def from_hf_config(cls, config: Mapping[str, object], name: str = "custom") -> ModelSpec:
        raw_tc = config.get("text_config")
        tc: Mapping[str, object] = raw_tc if isinstance(raw_tc, Mapping) else config

        def _int(key: str, default: int | None = None) -> int:
            val = tc.get(key)
            if isinstance(val, bool) or not isinstance(val, int):
                if default is not None:
                    return default
                raise ValueError(f"missing integer config field: {key}")
            return val

        num_layers = _int("num_hidden_layers")
        hidden_size = _int("hidden_size")
        num_heads = _int("num_attention_heads")
        num_kv_heads = _int("num_key_value_heads", num_heads)
        head_dim = _int("head_dim", hidden_size // num_heads)
        vocab_size = _int("vocab_size")
        num_experts = _int("num_local_experts", _int("num_experts", 1))
        experts_per_tok = _int("num_experts_per_tok", 1) if num_experts > 1 else 1
        inter_key = "moe_intermediate_size" if num_experts > 1 and "moe_intermediate_size" in tc else "intermediate_size"
        intermediate_size = _int(inter_key)

        layer_types = tc.get("layer_types")
        if isinstance(layer_types, list) and layer_types:
            num_full = sum(1 for item in layer_types if item == "full_attention")
        elif isinstance(tc.get("full_attention_interval"), int):
            interval = _int("full_attention_interval")
            num_full = num_layers // max(1, interval)
        else:
            num_full = num_layers

        tie_raw = tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
        return cls(
            name=name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            tie_word_embeddings=bool(tie_raw),
            num_full_attention_layers=num_full,
            linear_num_key_heads=_int("linear_num_key_heads", 0),
            linear_key_head_dim=_int("linear_key_head_dim", 0),
            linear_num_value_heads=_int("linear_num_value_heads", 0),
            linear_value_head_dim=_int("linear_value_head_dim", 0),
            linear_state_bytes=_int("linear_state_bytes", 2),
            num_experts=num_experts,
            num_experts_per_tok=experts_per_tok,
            indexer_budget=_int("indexer_budget", _int("index_topk", 0)),
            indexer_compress_ratio=_int("indexer_compress_ratio", 1),
            indexer_n_heads=_int("indexer_n_heads", _int("index_n_heads", 0)),
            indexer_head_dim=_int("indexer_head_dim", _int("index_head_dim", 0)),
        )


MODEL_PRESETS: dict[str, ModelSpec] = {
    "llama2-7b": ModelSpec(
        name="meta-llama/Llama-2-7b-hf",
        num_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=128,
        vocab_size=32000,
    ),
    "qwen38-27b": ModelSpec(
        name="Qwen/Qwen3.8-27B",
        num_layers=64,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        vocab_size=248320,
        num_full_attention_layers=16,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
    ),
    "qwen4-35b-a3b": ModelSpec(
        name="Qwen/Qwen4-35B-A3B",
        num_layers=40,
        hidden_size=2048,
        intermediate_size=512,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=248320,
        num_full_attention_layers=10,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        linear_state_bytes=4,
        num_experts=256,
        num_experts_per_tok=8,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_n_heads=4,
        indexer_head_dim=128,
    ),
}


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    """Serving deployment and request-shape parameters."""

    num_gpus: int = 1
    batch_size: int = 1
    prompt_len: int = 2048
    output_len: int = 1024
    weight_dtype: DTypeName = "bf16"
    kv_dtype: DTypeName = "bf16"
    attn_dtype: DTypeName = "bf16"
    mtp_speculative_tokens: int = 0
    cold_prefix_overlap: bool = False
    gpu_hourly_usd: float | None = None
    target_ratio: float = 0.80


@dataclass(frozen=True, slots=True)
class RooflineReport:
    """Pure physical Roofline upper bound (`EXACT` + `BOUND`, no engineering fudge factors)."""

    model_name: str
    gpu_name: str
    num_gpus: int
    hourly_cost_usd: float
    # EXACT accounting
    backbone_active_params: int
    backbone_total_params: int
    embedding_params: int
    lm_head_params: int
    total_text_params: int
    weights_gb: float
    kv_cache_gb: float
    vram_capacity_gb: float
    fits_vram: bool
    decode_flops_per_step: float
    decode_bytes_per_step: float
    decode_arithmetic_intensity: float
    decode_bottleneck: Literal["memory_bandwidth", "compute"]
    # BOUND: 100% hardware-peak physical upper bounds (R_ideal, zero assumed efficiency loss)
    prefill_time_bound_sec: float | None
    decode_step_time_bound_ms: float | None
    decode_tps_bound: float | None
    eval_window_bound_sec: float | None
    ideal_tps_total: float | None
    ideal_tps_per_gpu: float | None
    ideal_tps_per_gpu_dollar: float | None
    # User-selected target ratio applied directly to R_ideal (target = target_ratio * R_ideal)
    target_ratio: float
    target_tps_total: float | None
    target_tps_per_gpu: float | None
    target_tps_per_gpu_dollar: float | None
    metric_unit: str
    formula: str
    acceptance_explanation: str
    trust_levels: dict[str, TrustLevel]

    def check_target(
        self,
        requested_tps_per_gpu_dollar: float,
    ) -> Literal["oom_infeasible", "physically_unreachable", "feasible"]:
        if not self.fits_vram or self.ideal_tps_per_gpu_dollar is None:
            return "oom_infeasible"
        if requested_tps_per_gpu_dollar > self.ideal_tps_per_gpu_dollar:
            return "physically_unreachable"
        return "feasible"

    def to_acceptance_basis(
        self,
        workload_summary: str | None = None,
        iter_budget_usd: float | None = None,
        total_budget_usd: float | None = None,
        wall_clock_budget_sec: float | None = None,
        override_reason: str | None = None,
    ) -> dict[str, object]:
        """Build the canonical cross-repo `objective.acceptance_basis` object (pure physical bound)."""
        if iter_budget_usd is not None and (not math.isfinite(iter_budget_usd) or iter_budget_usd < 0.0):
            raise ValueError("iter_budget_usd must be finite and non-negative")
        if total_budget_usd is not None and (not math.isfinite(total_budget_usd) or total_budget_usd < 0.0):
            raise ValueError("total_budget_usd must be finite and non-negative")
        if wall_clock_budget_sec is not None and (not math.isfinite(wall_clock_budget_sec) or wall_clock_budget_sec <= 0.0):
            raise ValueError("wall_clock_budget_sec must be finite and positive")

        def _round_pos(value: float) -> float:
            rounded = round(value, 4)
            return rounded if rounded > 0.0 else value

        gpu_hourly_usd = _round_pos(self.hourly_cost_usd / self.num_gpus)
        hourly_cost_usd = _round_pos(self.hourly_cost_usd)

        hardware: dict[str, object] = {
            "gpu_type": self.gpu_name,
            "num_gpus": self.num_gpus,
            "gpu_hourly_usd": gpu_hourly_usd,
            "hourly_cost_usd": hourly_cost_usd,
        }

        timing: dict[str, object] = {}
        if self.prefill_time_bound_sec is not None:
            timing["prefill_time_bound_sec"] = round(self.prefill_time_bound_sec, 4)
        if self.decode_step_time_bound_ms is not None:
            timing["decode_step_time_bound_ms"] = round(self.decode_step_time_bound_ms, 4)
        if self.eval_window_bound_sec is not None:
            timing["eval_window_bound_sec"] = round(self.eval_window_bound_sec, 4)
        if wall_clock_budget_sec is not None:
            timing["wall_clock_budget_sec"] = _round_pos(wall_clock_budget_sec)

        cost: dict[str, object] = {
            "hourly_cost_usd": hourly_cost_usd,
        }
        if iter_budget_usd is not None:
            cost["iter_budget_usd"] = round(iter_budget_usd, 4)
        if total_budget_usd is not None:
            cost["total_budget_usd"] = round(total_budget_usd, 4)

        roofline: dict[str, object] = {
            "model": self.model_name,
        }
        if workload_summary is not None and workload_summary.strip():
            roofline["workload"] = workload_summary.strip()
        if self.ideal_tps_per_gpu_dollar is not None:
            roofline["ideal_ceiling"] = _round_pos(self.ideal_tps_per_gpu_dollar)
        if self.target_tps_per_gpu_dollar is not None:
            roofline["target"] = _round_pos(self.target_tps_per_gpu_dollar)
        roofline["target_ratio"] = self.target_ratio
        roofline["bottleneck"] = self.decode_bottleneck
        roofline["fits_vram"] = self.fits_vram
        roofline["weights_gb"] = round(self.weights_gb, 4)
        roofline["kv_cache_gb"] = round(self.kv_cache_gb, 4)
        roofline["vram_capacity_gb"] = _round_pos(self.vram_capacity_gb)
        roofline["trust_levels"] = dict(self.trust_levels)

        basis: dict[str, object] = {
            "kind": "roofline",
            "unit": "TPS/($/hr)",
            "summary": self.acceptance_explanation,
            "formula": self.formula,
            "hardware": hardware,
        }
        if timing:
            basis["timing"] = timing
        basis["cost"] = cost
        basis["roofline"] = roofline
        if override_reason is not None and override_reason.strip():
            basis["override_reason"] = override_reason.strip()
        return basis

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate(model: ModelSpec, gpu: GpuSpec, workload: WorkloadSpec) -> None:
    if model.num_layers <= 0 or model.hidden_size <= 0 or model.intermediate_size <= 0:
        raise ValueError("model dimensions must be positive")
    if (
        model.indexer_budget < 0
        or model.indexer_compress_ratio <= 0
        or model.indexer_n_heads < 0
        or model.indexer_head_dim < 0
    ):
        raise ValueError("indexer parameters must be non-negative with compress_ratio >= 1")
    if workload.num_gpus <= 0 or workload.batch_size <= 0 or workload.prompt_len <= 0 or workload.output_len < 0:
        raise ValueError("workload sizes must be positive (output_len >= 0)")
    if workload.mtp_speculative_tokens < 0:
        raise ValueError("mtp_speculative_tokens must be >= 0")
    if not 0.0 < workload.target_ratio <= 1.0:
        raise ValueError("target_ratio must be in (0, 1]")
    if gpu.vram_gb <= 0 or gpu.hbm_bw_tb_s <= 0 or gpu.bf16_tflops <= 0 or gpu.fp8_tflops <= 0:
        raise ValueError("gpu specifications must be positive")
    hourly_unit = gpu.default_hourly_usd if workload.gpu_hourly_usd is None else workload.gpu_hourly_usd
    if not math.isfinite(hourly_unit) or hourly_unit <= 0.0:
        raise ValueError("gpu_hourly_usd must be positive")


def analyze_roofline(
    model: ModelSpec,
    gpu: GpuSpec,
    workload: WorkloadSpec,
) -> RooflineReport:
    """Compute exact VRAM fit and 100% hardware physical Roofline upper bounds (R_ideal)."""
    _validate(model, gpu, workload)

    h = model.hidden_size
    q_dim = model.num_attention_heads * model.head_dim
    kv_dim = model.num_key_value_heads * model.head_dim
    full_layers = model.full_attention_layers
    lin_layers = model.linear_attention_layers

    # Exact linear parameter counts
    attn_proj_full = h * (q_dim + 2 * kv_dim + q_dim)
    lin_k_dim = model.linear_num_key_heads * model.linear_key_head_dim
    lin_v_dim = model.linear_num_value_heads * model.linear_value_head_dim
    attn_proj_lin = h * (2 * lin_k_dim + 3 * lin_v_dim) if lin_v_dim > 0 else 4 * h * h
    ffn_mats = 3 if model.swiglu else 2
    ffn_one_expert = ffn_mats * h * model.intermediate_size

    attn_params_total = full_layers * attn_proj_full + lin_layers * attn_proj_lin
    backbone_active_params = attn_params_total + model.num_layers * ffn_one_expert * model.num_experts_per_tok
    backbone_total_params = attn_params_total + model.num_layers * ffn_one_expert * model.num_experts
    embed_params = model.vocab_size * h
    lm_head_compute_params = model.vocab_size * h
    lm_head_stored_params = 0 if model.tie_word_embeddings else lm_head_compute_params
    total_text_params = backbone_total_params + embed_params + lm_head_stored_params

    # Exact weight & KV/state memory footprint (pure physical VRAM capacity check)
    w_bytes = DTYPE_BYTES[workload.weight_dtype]
    kv_bytes = DTYPE_BYTES[workload.kv_dtype]
    weights_gb = (total_text_params * w_bytes) / 1e9
    kv_bytes_per_tok = full_layers * 2 * kv_dim * kv_bytes
    lin_state_bytes_per_seq = (
        lin_layers
        * (model.linear_num_value_heads * model.linear_key_head_dim * model.linear_value_head_dim)
        * model.linear_state_bytes
    )
    max_seq = workload.prompt_len + workload.output_len

    sparse_enabled = model.indexer_budget > 0
    indexer_compress = max(1, model.indexer_compress_ratio)
    indexer_dim = model.indexer_n_heads * model.indexer_head_dim
    indexer_bytes_per_slot = full_layers * indexer_dim * kv_bytes
    if sparse_enabled:
        indexer_cache_bytes_per_seq = (max_seq / indexer_compress) * indexer_bytes_per_slot
    else:
        indexer_cache_bytes_per_seq = 0.0

    kv_cache_gb = (
        workload.batch_size * (max_seq * kv_bytes_per_tok + indexer_cache_bytes_per_seq + lin_state_bytes_per_seq)
    ) / 1e9
    vram_capacity_gb = gpu.vram_gb * workload.num_gpus
    fits_vram = (weights_gb + kv_cache_gb) <= vram_capacity_gb

    # Decode step arithmetic & bytes (average KV length across decode window)
    b = workload.batch_size
    s_mid = workload.prompt_len + workload.output_len / 2.0
    if model.num_experts > 1:
        e_tot, e_k = model.num_experts, model.num_experts_per_tok
        expected_experts = e_tot * (1.0 - (1.0 - e_k / e_tot) ** b)
    else:
        expected_experts = 1.0
    step_weight_params = attn_params_total + model.num_layers * ffn_one_expert * expected_experts + lm_head_compute_params

    if sparse_enabled:
        s_attn_decode = min(s_mid, float(model.indexer_budget))
        s_idx_decode = s_mid / indexer_compress
        decode_flops = (
            2.0 * b * backbone_active_params
            + 4.0 * b * full_layers * q_dim * s_attn_decode
            + 2.0 * b * full_layers * indexer_dim * s_idx_decode
            + 2.0 * b * lm_head_compute_params
        )
        decode_bytes = step_weight_params * w_bytes + b * (
            s_attn_decode * kv_bytes_per_tok
            + s_idx_decode * indexer_bytes_per_slot
            + lin_state_bytes_per_seq
        )
    else:
        decode_flops = (
            2.0 * b * backbone_active_params
            + 4.0 * b * full_layers * q_dim * s_mid
            + 2.0 * b * lm_head_compute_params
        )
        decode_bytes = step_weight_params * w_bytes + b * (s_mid * kv_bytes_per_tok + lin_state_bytes_per_seq)
    ai = decode_flops / decode_bytes

    total_linear_flops = gpu.peak_flops(workload.weight_dtype) * workload.num_gpus
    total_attn_flops = gpu.peak_flops(workload.attn_dtype) * workload.num_gpus
    total_hbm_bw = gpu.hbm_bw_tb_s * 1e12 * workload.num_gpus
    t_decode_compute_s = decode_flops / total_linear_flops
    t_decode_mem_s = decode_bytes / total_hbm_bw
    bottleneck: Literal["memory_bandwidth", "compute"] = (
        "memory_bandwidth" if t_decode_mem_s >= t_decode_compute_s else "compute"
    )
    hourly_unit = gpu.default_hourly_usd if workload.gpu_hourly_usd is None else workload.gpu_hourly_usd
    hourly_cost_usd = hourly_unit * workload.num_gpus

    primary_formula = "TPS/($/hr) = aggregate_output_tps / (num_gpus × gpu_hourly_usd)"
    bottleneck_expr = (
        "decode_bytes / (num_gpus × HBM_BW)"
        if bottleneck == "memory_bandwidth"
        else "decode_flops / (num_gpus × peak_FLOPS)"
    )

    trust: dict[str, TrustLevel] = {
        "params_and_memory": "EXACT",
        "decode_flops_and_bytes": "EXACT",
        "ideal_bounds": "BOUND",
        "target_from_ideal": "BOUND",
    }

    if not fits_vram:
        oom_formula = (
            f"{primary_formula}; "
            f"VRAM infeasible: weights_gb + kv_cache_gb > num_gpus × vram_gb; "
            f"Roofline ({bottleneck}-bound): t_step >= {bottleneck_expr}"
        )
        return RooflineReport(
            model_name=model.name,
            gpu_name=gpu.name,
            num_gpus=workload.num_gpus,
            hourly_cost_usd=hourly_cost_usd,
            backbone_active_params=backbone_active_params,
            backbone_total_params=backbone_total_params,
            embedding_params=embed_params,
            lm_head_params=lm_head_stored_params,
            total_text_params=total_text_params,
            weights_gb=weights_gb,
            kv_cache_gb=kv_cache_gb,
            vram_capacity_gb=vram_capacity_gb,
            fits_vram=False,
            decode_flops_per_step=decode_flops,
            decode_bytes_per_step=decode_bytes,
            decode_arithmetic_intensity=ai,
            decode_bottleneck=bottleneck,
            prefill_time_bound_sec=None,
            decode_step_time_bound_ms=None,
            decode_tps_bound=None,
            eval_window_bound_sec=None,
            ideal_tps_total=None,
            ideal_tps_per_gpu=None,
            ideal_tps_per_gpu_dollar=None,
            target_ratio=workload.target_ratio,
            target_tps_total=None,
            target_tps_per_gpu=None,
            target_tps_per_gpu_dollar=None,
            metric_unit="TPS / ($/hr)",
            formula=oom_formula,
            acceptance_explanation=(
                f"OOM infeasible on {workload.num_gpus}x {gpu.name}: weights {weights_gb:.1f} GB + "
                f"KV/state {kv_cache_gb:.1f} GB exceeds {vram_capacity_gb:.1f} GB VRAM."
            ),
            trust_levels=trust,
        )

    # Pure 100% hardware-peak physical upper bounds (BOUND, R_ideal)
    t_step_bound_s = max(t_decode_compute_s, t_decode_mem_s)
    decode_tps_bound = b / t_step_bound_s
    prefill_linear_flops = 2.0 * b * workload.prompt_len * backbone_active_params
    if sparse_enabled:
        p_len = float(workload.prompt_len)
        k_eff = min(p_len, float(model.indexer_budget))
        prefill_attn_flops = (
            4.0 * b * full_layers * q_dim * k_eff * (p_len - 0.5 * k_eff)
            + b * full_layers * indexer_dim * (p_len * p_len) / indexer_compress
        )
        prefill_bytes = step_weight_params * w_bytes + b * (
            k_eff * kv_bytes_per_tok
            + (p_len / indexer_compress) * indexer_bytes_per_slot
            + lin_state_bytes_per_seq
        )
        prefill_t_bound_s = max(
            prefill_linear_flops / total_linear_flops + prefill_attn_flops / total_attn_flops,
            prefill_bytes / total_hbm_bw,
        )
    else:
        prefill_attn_flops = 2.0 * b * full_layers * q_dim * (float(workload.prompt_len) ** 2)
        prefill_t_bound_s = prefill_linear_flops / total_linear_flops + prefill_attn_flops / total_attn_flops

    mtp_ideal_factor = float(1 + workload.mtp_speculative_tokens)
    overlap_frac = (b - 1.0) / b if (workload.cold_prefix_overlap and b > 1) else 0.0
    if workload.cold_prefix_overlap and workload.output_len > 0:
        total_out = float(b * workload.output_len)
        ideal_window_s = overlap_frac * prefill_t_bound_s + total_out / (decode_tps_bound * mtp_ideal_factor)
        ideal_tps_total = total_out / ideal_window_s
        eval_window_bound_sec = ideal_window_s if b > 1 else (prefill_t_bound_s + total_out / (decode_tps_bound * mtp_ideal_factor))
        formula = (
            f"{primary_formula}; "
            f"Roofline ({bottleneck}-bound): t_step >= {bottleneck_expr}; "
            f"R_ideal = (B × out) / (overlap × t_prefill_bound + (B × out) / (decode_tps_bound × mtp_max))"
        )
    else:
        ideal_tps_total = decode_tps_bound * mtp_ideal_factor
        decode_window_bound_s = (float(b * workload.output_len) / ideal_tps_total) if workload.output_len > 0 else 0.0
        eval_window_bound_sec = prefill_t_bound_s + decode_window_bound_s
        formula = (
            f"{primary_formula}; "
            f"Roofline ({bottleneck}-bound): t_step >= {bottleneck_expr}; "
            f"R_ideal <= (B / t_step) × mtp_max"
        )
    ideal_tps_per_gpu = ideal_tps_total / workload.num_gpus
    ideal_tps_per_gpu_dollar = ideal_tps_total / hourly_cost_usd

    target_tps_total = workload.target_ratio * ideal_tps_total
    target_tps_per_gpu = target_tps_total / workload.num_gpus
    target_tps_per_gpu_dollar = target_tps_total / hourly_cost_usd
    pct = round(workload.target_ratio * 100.0, 1)
    explanation = (
        f"单位：TPS / ($/hr)（每花费 1 美元/小时 GPU 成本获得的 decode 吞吐）。"
        f"在 {workload.num_gpus}× {gpu.name}（${hourly_cost_usd:.2f}/hr，单卡 ${hourly_unit:.2f}/hr）上，"
        f"100% 硬件物理上限 R_ideal 为 {ideal_tps_per_gpu_dollar:.1f} TPS/($/hr)"
        f"（整机 {ideal_tps_total:.1f} TPS，单卡 {ideal_tps_per_gpu:.1f} TPS/卡）；"
        f"按物理上限 {pct:g}% 设定目标为 ≥ {target_tps_per_gpu_dollar:.1f} TPS/($/hr)，"
        f"对应整机 ≥ {target_tps_total:.1f} TPS（单卡 ≥ {target_tps_per_gpu:.1f} TPS/卡）。"
    )

    return RooflineReport(
        model_name=model.name,
        gpu_name=gpu.name,
        num_gpus=workload.num_gpus,
        hourly_cost_usd=hourly_cost_usd,
        backbone_active_params=backbone_active_params,
        backbone_total_params=backbone_total_params,
        embedding_params=embed_params,
        lm_head_params=lm_head_stored_params,
        total_text_params=total_text_params,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        vram_capacity_gb=vram_capacity_gb,
        fits_vram=True,
        decode_flops_per_step=decode_flops,
        decode_bytes_per_step=decode_bytes,
        decode_arithmetic_intensity=ai,
        decode_bottleneck=bottleneck,
        prefill_time_bound_sec=prefill_t_bound_s,
        decode_step_time_bound_ms=t_step_bound_s * 1e3,
        decode_tps_bound=decode_tps_bound,
        eval_window_bound_sec=eval_window_bound_sec,
        ideal_tps_total=ideal_tps_total,
        ideal_tps_per_gpu=ideal_tps_per_gpu,
        ideal_tps_per_gpu_dollar=ideal_tps_per_gpu_dollar,
        target_ratio=workload.target_ratio,
        target_tps_total=target_tps_total,
        target_tps_per_gpu=target_tps_per_gpu,
        target_tps_per_gpu_dollar=target_tps_per_gpu_dollar,
        metric_unit="TPS / ($/hr)",
        formula=formula,
        acceptance_explanation=explanation,
        trust_levels=trust,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Closed-form GPU inference physical Roofline upper-bound calculator")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", choices=sorted(MODEL_PRESETS), help="Built-in model preset")
    src.add_argument("--config", type=Path, help="Path to HuggingFace config.json")
    parser.add_argument("--gpu", choices=sorted(GPU_SPECS), default="H100_SXM")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--gpu-hourly-usd", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=2048)
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--weight-dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    parser.add_argument("--kv-dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    parser.add_argument("--attn-dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    parser.add_argument("--mtp", type=int, default=0, help="MTP speculative token count (0 = pure autoregressive bound)")
    parser.add_argument("--cold-prefix-overlap", action="store_true")
    parser.add_argument("--target-ratio", type=float, default=0.80, help="Target fraction of R_ideal physical upper bound")
    parser.add_argument("--acceptance-basis", action="store_true", help="Emit canonical objective.acceptance_basis JSON")
    parser.add_argument("--workload-summary", type=str, default=None, help="Optional workload summary for acceptance_basis")
    parser.add_argument("--iter-budget-usd", type=float, default=None, help="Optional per-iteration USD budget")
    parser.add_argument("--total-budget-usd", type=float, default=None, help="Optional total loop USD budget")
    parser.add_argument("--wall-clock-budget-sec", type=float, default=None, help="Optional evaluation wall-clock budget in seconds")
    parser.add_argument("--override-reason", type=str, default=None, help="Optional override reason when exceeding physical ceiling or VRAM")
    args = parser.parse_args(argv)

    if args.preset is not None:
        model = MODEL_PRESETS[args.preset]
    else:
        loaded = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise SystemExit("config.json must be a JSON object")
        model = ModelSpec.from_hf_config(loaded, name=args.config.stem)

    report = analyze_roofline(
        model=model,
        gpu=GPU_SPECS[args.gpu],
        workload=WorkloadSpec(
            num_gpus=args.num_gpus,
            batch_size=args.batch_size,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            weight_dtype=args.weight_dtype,
            kv_dtype=args.kv_dtype,
            attn_dtype=args.attn_dtype,
            mtp_speculative_tokens=args.mtp,
            cold_prefix_overlap=args.cold_prefix_overlap,
            gpu_hourly_usd=args.gpu_hourly_usd,
            target_ratio=args.target_ratio,
        ),
    )
    if args.acceptance_basis:
        parts = [
            f"batch={args.batch_size}",
            f"prompt={args.prompt_len}",
            f"output={args.output_len}",
            f"weights={args.weight_dtype}",
            f"kv={args.kv_dtype}",
        ]
        if args.attn_dtype != args.weight_dtype:
            parts.append(f"attn={args.attn_dtype}")
        if args.mtp > 0:
            parts.append(f"mtp={args.mtp}")
        if args.cold_prefix_overlap:
            parts.append("cold_prefix_overlap")
        workload_summary = args.workload_summary if args.workload_summary is not None else ", ".join(parts)
        payload = report.to_acceptance_basis(
            workload_summary=workload_summary,
            iter_budget_usd=args.iter_budget_usd,
            total_budget_usd=args.total_budget_usd,
            wall_clock_budget_sec=args.wall_clock_budget_sec,
            override_reason=args.override_reason,
        )
    else:
        payload = report.to_dict()
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if report.fits_vram else 2


if __name__ == "__main__":
    raise SystemExit(main())
