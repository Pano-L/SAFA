from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, BitsAndBytesConfig

from ..safr_stage1.constants import FACTOR_DESCRIPTIONS, FACTORS
from ..safr_stage1.model import FactorEncoding, SAFRStage1Model
from .constants import (
    LEVEL_CENTERS,
    SCORE_NORMALIZATION_MIN,
    SCORE_NORMALIZATION_RANGE,
)


class FactorEvidenceReaderV2(nn.Module):
    """Slot-free implementation of q_k and h_ui^k from the v2 formulation."""

    def __init__(self, hidden_size: int, num_factors: int):
        super().__init__()
        self.query_delta = nn.Parameter(torch.zeros(num_factors, hidden_size))
        self.factor_bias = nn.Parameter(torch.zeros(num_factors, hidden_size))
        self.register_buffer(
            "query_base",
            torch.zeros(num_factors, hidden_size),
            persistent=True,
        )
        self.w_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.scale = hidden_size**-0.5

    def set_query_base(self, query_base: torch.Tensor) -> None:
        if query_base.shape != self.query_base.shape:
            raise ValueError(
                f"query_base shape mismatch: {query_base.shape} != {self.query_base.shape}"
            )
        self.query_base.copy_(
            query_base.to(self.query_base.device, self.query_base.dtype)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = hidden_states.size(0)
        # q_k = Enc(d_k) + Delta q_k. Linear projections are used only by attention.
        queries = self.query_base + self.query_delta
        q = self.w_q(queries).unsqueeze(0).expand(batch_size, -1, -1)
        k = self.w_k(hidden_states)
        v = self.w_v(hidden_states)
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        scores = scores.masked_fill(
            ~attention_mask.bool().unsqueeze(1),
            torch.finfo(scores.dtype).min,
        )
        attention = F.softmax(scores.float(), dim=-1).to(v.dtype)
        evidence_states = torch.bmm(attention, v)
        # h_ui^k = LN(e_ui^k + p_k), with one trainable p_k per factor.
        factor_states = self.norm(evidence_states + self.factor_bias.unsqueeze(0))
        return factor_states, attention


class SAFRV2Model(SAFRStage1Model):
    """SAFR Stage-1 v2 without factor slots or slot/evidence gating."""

    def __init__(
        self,
        base_model: str,
        tokenizer,
        torch_dtype: torch.dtype,
        attn_div_threshold: float = 0.35,
        ser_pos_weight: float = 1.0,
        use_lora: bool = True,
        load_in_4bit: bool = True,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        adapter_path: Path | None = None,
        device_map=None,
    ):
        nn.Module.__init__(self)
        if load_in_4bit and not use_lora:
            raise ValueError("4-bit training requires LoRA/QLoRA; pass --use_lora.")
        self.tokenizer = tokenizer
        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        model_kwargs = {"torch_dtype": torch_dtype, "trust_remote_code": True}
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
        else:
            model_kwargs["device_map"] = device_map
        self.backbone = AutoModel.from_pretrained(base_model, **model_kwargs)

        if use_lora:
            try:
                from peft import (
                    LoraConfig,
                    PeftModel,
                    TaskType,
                    get_peft_model,
                    prepare_model_for_kbit_training,
                )
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "QLoRA requires peft and bitsandbytes. Install requirements.txt."
                ) from exc
            if load_in_4bit:
                self.backbone = prepare_model_for_kbit_training(self.backbone)
            if adapter_path is not None:
                self.backbone = PeftModel.from_pretrained(
                    self.backbone,
                    str(adapter_path),
                    is_trainable=True,
                )
            else:
                lora_config = LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    bias="none",
                )
                self.backbone = get_peft_model(self.backbone, lora_config)

        hidden_size = self.backbone.config.hidden_size
        self.factor_reader = FactorEvidenceReaderV2(hidden_size, len(FACTORS))
        self.level_heads = nn.ModuleList(
            [nn.Linear(hidden_size, 5) for _ in FACTORS]
        )
        self.factor_proj = nn.Linear(hidden_size, hidden_size)
        self.factor_gate = nn.Linear(hidden_size, 1)
        self.ser_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
        )
        self.attn_div_threshold = attn_div_threshold
        self.register_buffer(
            "relation_matrix",
            torch.eye(len(FACTORS), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "level_values",
            torch.tensor(LEVEL_CENTERS, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "ser_pos_weight",
            torch.tensor(float(ser_pos_weight), dtype=torch.float32),
            persistent=True,
        )
        if load_in_4bit:
            self.is_loaded_in_4bit = True
            self.hf_device_map = getattr(self.backbone, "hf_device_map", None)
            task_device = self.backbone.get_input_embeddings().weight.device
            for module in (
                self.factor_reader,
                self.level_heads,
                self.factor_proj,
                self.factor_gate,
                self.ser_head,
            ):
                module.to(task_device)
            self.relation_matrix = self.relation_matrix.to(task_device)
            self.level_values = self.level_values.to(task_device)
            self.ser_pos_weight = self.ser_pos_weight.to(task_device)

    @torch.no_grad()
    def initialize_semantic_queries(self) -> None:
        """Set Enc(d_k) from contextualized, mean-pooled description states."""
        device = self.backbone.get_input_embeddings().weight.device
        was_training = self.backbone.training
        self.backbone.eval()
        bases = []
        for factor in FACTORS:
            encoded = self.tokenizer(
                FACTOR_DESCRIPTIONS[factor],
                add_special_tokens=True,
                return_tensors="pt",
            ).to(device)
            output = self.backbone(
                **encoded,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            mask = encoded["attention_mask"].unsqueeze(-1).to(
                output.last_hidden_state.dtype
            )
            base = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp_min(1)
            bases.append(base.squeeze(0))
        self.factor_reader.set_query_base(torch.stack(bases))
        self.backbone.train(was_training)

    def encode_factors(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> FactorEncoding:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        )
        factor_states, attention_weights = self.factor_reader(
            outputs.last_hidden_state,
            attention_mask,
        )
        level_logits = torch.stack(
            [
                head(factor_states[:, index])
                for index, head in enumerate(self.level_heads)
            ],
            dim=1,
        )
        probabilities = F.softmax(level_logits.float(), dim=-1)
        midpoint_expectation = torch.sum(
            probabilities * self.level_values.to(probabilities.device),
            dim=-1,
        )
        factor_scores = (
            midpoint_expectation - SCORE_NORMALIZATION_MIN
        ) / SCORE_NORMALIZATION_RANGE
        projected = torch.tanh(self.factor_proj(factor_states))
        contributions = F.softmax(
            self.factor_gate(projected).squeeze(-1),
            dim=-1,
        )
        ser_state = torch.sum(
            projected * contributions.unsqueeze(-1),
            dim=1,
        )
        ser_logits = self.ser_head(ser_state).squeeze(-1)
        return FactorEncoding(
            level_logits=level_logits,
            factor_scores=factor_scores,
            factor_states=factor_states,
            attention_weights=attention_weights,
            ser_logits=ser_logits,
            factor_contributions=contributions,
        )


__all__ = ["FactorEvidenceReaderV2", "SAFRV2Model"]
