from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, BitsAndBytesConfig

from .constants import (
    FACTOR_DESCRIPTIONS,
    FACTOR_TOKENS,
    FACTORS,
    LEVEL_VALUES,
    SOFT_RELATION_MATRIX,
)


@dataclass
class FactorEncoding:
    level_logits: torch.Tensor | None
    factor_scores: torch.Tensor
    factor_states: torch.Tensor
    attention_weights: torch.Tensor
    ser_logits: torch.Tensor
    factor_contributions: torch.Tensor


class FactorEvidenceReader(nn.Module):
    def __init__(self, hidden_size: int, num_factors: int):
        super().__init__()
        self.query_delta = nn.Parameter(torch.zeros(num_factors, hidden_size))
        self.register_buffer(
            "query_base",
            torch.zeros(num_factors, hidden_size),
            persistent=True,
        )
        self.w_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.slot_gate = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_size)
        self.scale = hidden_size**-0.5

    def set_query_base(self, query_base: torch.Tensor) -> None:
        if query_base.shape != self.query_base.shape:
            raise ValueError(f"query_base shape mismatch: {query_base.shape} != {self.query_base.shape}")
        self.query_base.copy_(query_base.to(self.query_base.device, self.query_base.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        slot_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, hidden_size = hidden_states.shape
        q = self.w_q(self.query_base + self.query_delta).unsqueeze(0).expand(batch_size, -1, -1)
        k = self.w_k(hidden_states)
        v = self.w_v(hidden_states)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        context_mask = attention_mask.bool().clone()
        first_slot = slot_positions.min(dim=1).values
        positions = torch.arange(hidden_states.size(1), device=hidden_states.device).unsqueeze(0)
        context_mask &= positions < first_slot.unsqueeze(1)
        scores = scores.masked_fill(~context_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        attention = F.softmax(scores.float(), dim=-1).to(v.dtype)
        evidence_states = torch.bmm(attention, v)

        gather_index = slot_positions.unsqueeze(-1).expand(-1, -1, hidden_size)
        slot_states = torch.gather(hidden_states, dim=1, index=gather_index)
        gate = self.slot_gate(torch.cat([slot_states, evidence_states], dim=-1))
        factor_states = self.norm(slot_states + gate * evidence_states)
        return factor_states, attention


class SAFRStage1Model(nn.Module):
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
        super().__init__()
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

        model_kwargs = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": True,
        }

        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
        else:
            model_kwargs["device_map"] = device_map

        self.backbone = AutoModel.from_pretrained(
            base_model,
            **model_kwargs,
        )

        self.backbone.resize_token_embeddings(len(tokenizer))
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
        self.factor_reader = FactorEvidenceReader(hidden_size, len(FACTORS))
        self.level_heads = nn.ModuleList([nn.Linear(hidden_size, 5) for _ in FACTORS])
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
            torch.tensor(SOFT_RELATION_MATRIX, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "level_values",
            torch.tensor(LEVEL_VALUES, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "ser_pos_weight",
            torch.tensor(float(ser_pos_weight), dtype=torch.float32),
            persistent=True,
        )
        token_ids = [tokenizer.convert_tokens_to_ids(FACTOR_TOKENS[factor]) for factor in FACTORS]
        if any(token_id == tokenizer.unk_token_id for token_id in token_ids):
            raise ValueError("One or more factor tokens are missing from the tokenizer.")
        self.register_buffer(
            "factor_token_ids",
            torch.tensor(token_ids, dtype=torch.long),
            persistent=True,
        )
        if load_in_4bit:
            self.is_loaded_in_4bit = True
            self.hf_device_map = getattr(self.backbone, "hf_device_map", None)
            task_device = self.backbone.get_input_embeddings().weight.device
            self.factor_reader.to(task_device)
            self.level_heads.to(task_device)
            self.factor_proj.to(task_device)
            self.factor_gate.to(task_device)
            self.ser_head.to(task_device)
            self.relation_matrix = self.relation_matrix.to(task_device)
            self.level_values = self.level_values.to(task_device)
            self.ser_pos_weight = self.ser_pos_weight.to(task_device)
            self.factor_token_ids = self.factor_token_ids.to(task_device)

    @property
    def config(self):
        return self.backbone.config

    def gradient_checkpointing_enable(self) -> None:
        self.backbone.gradient_checkpointing_enable()
        self.backbone.config.use_cache = False

    @torch.no_grad()
    def initialize_semantic_queries(self) -> None:
        embeddings = self.backbone.get_input_embeddings()
        device = embeddings.weight.device
        bases = []
        for factor_index, factor in enumerate(FACTORS):
            encoded = self.tokenizer(
                FACTOR_DESCRIPTIONS[factor],
                add_special_tokens=False,
                return_tensors="pt",
            ).to(device)
            vectors = embeddings(encoded["input_ids"]).squeeze(0)
            base = vectors.mean(dim=0)
            bases.append(base)
            token_id = int(self.factor_token_ids[factor_index].item())
            embeddings.weight[token_id].copy_(
                base.to(embeddings.weight.dtype)
            )
        self.factor_reader.set_query_base(torch.stack(bases))

    def task_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu()
            for key, value in self.state_dict().items()
            if not key.startswith("backbone.")
        }

    def load_task_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        incompatible = self.load_state_dict(state_dict, strict=False)
        unexpected = [
            key for key in incompatible.unexpected_keys
            if not key.startswith("backbone.")
        ]
        missing = [
            key for key in incompatible.missing_keys
            if not key.startswith("backbone.")
        ]
        if unexpected or missing:
            raise RuntimeError(
                f"Invalid Stage1 task state; missing={missing}, unexpected={unexpected}"
            )

    def _slot_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = []
        for token_id in self.factor_token_ids.to(input_ids.device):
            matches = input_ids.eq(token_id)
            present = matches.any(dim=1)
            if not present.all():
                rows = (~present).nonzero(as_tuple=False).flatten().tolist()
                raise ValueError(f"Missing factor token {int(token_id)} in rows {rows[:5]}")
            positions.append(matches.float().argmax(dim=1))
        return torch.stack(positions, dim=1).long()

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
        hidden_states = outputs.last_hidden_state
        slot_positions = self._slot_positions(input_ids)
        factor_states, attention_weights = self.factor_reader(
            hidden_states,
            attention_mask,
            slot_positions,
        )
        level_logits = torch.stack(
            [head(factor_states[:, index]) for index, head in enumerate(self.level_heads)],
            dim=1,
        )
        probabilities = F.softmax(level_logits.float(), dim=-1)
        factor_scores = torch.sum(
            probabilities * self.level_values.to(probabilities.device),
            dim=-1,
        )

        projected = torch.tanh(self.factor_proj(factor_states))
        contributions = F.softmax(self.factor_gate(projected).squeeze(-1), dim=-1)
        ser_state = torch.sum(projected * contributions.unsqueeze(-1), dim=1)
        ser_logits = self.ser_head(ser_state).squeeze(-1)
        return FactorEncoding(
            level_logits=level_logits,
            factor_scores=factor_scores,
            factor_states=factor_states,
            attention_weights=attention_weights,
            ser_logits=ser_logits,
            factor_contributions=contributions,
        )

    def pointwise_losses(
        self,
        encoding: FactorEncoding,
        soft_levels: torch.Tensor,
        factor_confidences: torch.Tensor,
        ser_label: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        log_probabilities = F.log_softmax(encoding.level_logits.float(), dim=-1)
        point_ce = -(soft_levels.float() * log_probabilities).sum(dim=-1)
        point_loss = (
            (point_ce * factor_confidences.float()).sum()
            / factor_confidences.float().sum().clamp_min(1.0)
        )
        ser_loss = F.binary_cross_entropy_with_logits(
            encoding.ser_logits.float(),
            ser_label.float(),
            pos_weight=self.ser_pos_weight.float(),
        )
        normalized_states = F.normalize(encoding.factor_states.float(), p=2, dim=-1)
        state_similarity = torch.bmm(normalized_states, normalized_states.transpose(1, 2))
        relation_target = self.relation_matrix.to(state_similarity.device).unsqueeze(0)
        orth_loss = torch.mean((state_similarity - relation_target) ** 2)

        normalized_attention = F.normalize(encoding.attention_weights.float(), p=2, dim=-1)
        attention_similarity = torch.bmm(
            normalized_attention,
            normalized_attention.transpose(1, 2),
        )
        upper_triangle = torch.triu(
            torch.ones_like(attention_similarity, dtype=torch.bool),
            diagonal=1,
        )
        excess = F.relu(attention_similarity - self.attn_div_threshold)
        attn_div_loss = excess[upper_triangle].pow(2).mean()
        return {
            "point_loss": point_loss,
            "ser_loss": ser_loss,
            "orth_loss": orth_loss,
            "attn_div_loss": attn_div_loss,
        }

    def pairwise_loss(
        self,
        encoding_a: FactorEncoding,
        encoding_b: FactorEncoding,
        factor_index: torch.Tensor,
        direction: torch.Tensor,
        pair_weight: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected_a = encoding_a.factor_scores.gather(1, factor_index.unsqueeze(1)).squeeze(1)
        selected_b = encoding_b.factor_scores.gather(1, factor_index.unsqueeze(1)).squeeze(1)
        signed_difference = direction.float() * (selected_a - selected_b)
        losses = F.softplus(-signed_difference / max(float(temperature), 1e-8))
        loss = (losses * pair_weight.float()).sum() / pair_weight.float().sum().clamp_min(1.0)
        return loss, signed_difference

    def forward(
        self,
        task: str,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        soft_levels: torch.Tensor | None = None,
        factor_confidences: torch.Tensor | None = None,
        ser_label: torch.Tensor | None = None,
        input_ids_a: torch.Tensor | None = None,
        attention_mask_a: torch.Tensor | None = None,
        input_ids_b: torch.Tensor | None = None,
        attention_mask_b: torch.Tensor | None = None,
        factor_index: torch.Tensor | None = None,
        direction: torch.Tensor | None = None,
        pair_weight: torch.Tensor | None = None,
        pair_temperature: float = 0.1,
    ):
        if task == "encode":
            return self.encode_factors(input_ids, attention_mask)
        if task == "pointwise":
            encoding = self.encode_factors(input_ids, attention_mask)
            losses = self.pointwise_losses(
                encoding,
                soft_levels,
                factor_confidences,
                ser_label,
            )
            return {"encoding": encoding, "losses": losses}
        if task == "pairwise":
            encoding_a = self.encode_factors(input_ids_a, attention_mask_a)
            encoding_b = self.encode_factors(input_ids_b, attention_mask_b)
            loss, signed_difference = self.pairwise_loss(
                encoding_a,
                encoding_b,
                factor_index,
                direction,
                pair_weight,
                pair_temperature,
            )
            return {
                "encoding_a": encoding_a,
                "encoding_b": encoding_b,
                "loss": loss,
                "signed_difference": signed_difference,
            }
        raise ValueError(f"Unsupported task: {task}")
