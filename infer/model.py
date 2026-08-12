# pyright: reportMissingImports=false
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import ModelOutput

from configuration_moss_audio import MossAudioConfig
from modeling_moss_audio import MossAudioModel


@dataclass
class MuseCriticOutput(ModelOutput):
    loss: Optional[torch.Tensor] = None
    rewards: Optional[torch.Tensor] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    generated_ids: Optional[torch.Tensor] = None


class MuseCriticConfig(PretrainedConfig):
    model_type = "muse_critic"

    def __init__(
        self,
        backbone_model_name_or_path: str = "MOSS-Audio-8B-Instruct",
        backbone_config: Optional[Dict[str, Any]] = None,
        reward_dims: int = 5,
        score_min: float = 1.0,
        score_max: float = 5.0,
        lora_rank: int = 0,
        lora_alpha: int = 0,
        lora_on_audio_encoder: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.backbone_model_name_or_path = backbone_model_name_or_path
        self.backbone_config = backbone_config
        self.reward_dims = int(reward_dims)
        self.score_min = float(score_min)
        self.score_max = float(score_max)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = int(lora_alpha)
        self.lora_on_audio_encoder = bool(lora_on_audio_encoder)
        self.architectures = ["MuseCritic"]


def build_lora_target_pattern(lora_on_audio_encoder: bool) -> str:
    target = (
        r"language_model\.layers\.\d+\.(self_attn|mlp)\."
        r"(q_proj|k_proj|v_proj|o_proj|up_proj|gate_proj|down_proj)"
    )
    if lora_on_audio_encoder:
        target += r"|audio_encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)"
    return target


class RewardHead(nn.Module):
    """Map the final valid token representation to ``reward_dims`` scores."""

    def __init__(self, hidden_size: int, reward_dims: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.down_proj = nn.Linear(hidden_size, reward_dims)

    def forward(self, last_token: torch.Tensor) -> torch.Tensor:
        x = last_token
        x = self.dropout(x)
        x = self.down_proj(x)
        x = torch.sigmoid(x) * 4.0 + 1.0
        return x


class MuseCritic(PreTrainedModel):
    config_class = MuseCriticConfig
    base_model_prefix = "backbone_model"
    main_input_name = "input_ids"

    def __init__(self, config: MuseCriticConfig) -> None:
        super().__init__(config)
        if config.backbone_config is None:
            self.backbone_model = MossAudioModel.from_pretrained(
                config.backbone_model_name_or_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
        else:
            self.backbone_model = MossAudioModel(
                MossAudioConfig(**config.backbone_config)
            )
            if config.lora_rank > 0:
                self.backbone_model = get_peft_model(
                    self.backbone_model,
                    LoraConfig(
                        r=config.lora_rank,
                        lora_alpha=config.lora_alpha,
                        target_modules=build_lora_target_pattern(
                            config.lora_on_audio_encoder
                        ),
                        lora_dropout=0.0,
                        task_type="FEATURE_EXTRACTION",
                    ),
                )
        hidden_size = int(self.backbone_model.config.language_config.hidden_size)
        self.reward_head = RewardHead(
            hidden_size=hidden_size,
            reward_dims=config.reward_dims,
        )
        # Freeze the backbone by default; the training script controls strategies such as LoRA.
        self.backbone_model.requires_grad_(False)
        self.reward_head.requires_grad_(True)

    @classmethod
    def from_backbone_pretrained(
        cls,
        backbone_model_name_or_path: str,
        reward_dims: int = 5,
    ) -> "MuseCritic":
        cfg = MuseCriticConfig(
            backbone_model_name_or_path=backbone_model_name_or_path,
            reward_dims=reward_dims,
        )
        return cls(cfg)

    def _last_token_pool(
        self,
        last_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if attention_mask is None:
            return last_hidden[:, -1, :]
        lengths = attention_mask.to(torch.long).sum(dim=-1).clamp(min=1)
        idx = lengths - 1
        b_idx = torch.arange(last_hidden.shape[0], device=last_hidden.device)
        return last_hidden[b_idx, idx]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        audio_data: Optional[torch.Tensor] = None,
        audio_data_seqlens: Optional[torch.Tensor] = None,
        audio_input_mask: Optional[torch.Tensor] = None,
        expert_score: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> MuseCriticOutput:
        output = self.backbone_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_data=audio_data,
            audio_data_seqlens=audio_data_seqlens,
            audio_input_mask=audio_input_mask,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
        hidden = output.hidden_states[-1]
        last_pooled = self._last_token_pool(hidden, attention_mask)
        rewards = self.reward_head(last_pooled)

        loss = None
        if expert_score is not None:
            loss = torch.mean((rewards.float() - expert_score.float()) ** 2)

        return MuseCriticOutput(
            loss=loss,
            rewards=rewards,
            hidden_states=output.hidden_states,
        )

    @torch.no_grad()
    def predict_critic_reward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        audio_data: Optional[torch.Tensor] = None,
        audio_data_seqlens: Optional[torch.Tensor] = None,
        audio_input_mask: Optional[torch.Tensor] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)

        gen_kwargs = dict(generation_kwargs or {})
        generated = self.backbone_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_data=audio_data,
            audio_data_seqlens=audio_data_seqlens,
            audio_input_mask=audio_input_mask,
            **gen_kwargs,
        )
        if isinstance(generated, (tuple, list)):
            generated_ids = generated[0]
        elif hasattr(generated, "sequences"):
            generated_ids = generated.sequences
        else:
            generated_ids = generated

        old_len = input_ids.shape[-1]
        new_len = generated_ids.shape[-1]
        extend_len = max(0, new_len - old_len)

        full_attention_mask = torch.ones_like(generated_ids, dtype=torch.long, device=generated_ids.device)
        full_audio_input_mask = audio_input_mask
        if full_audio_input_mask is not None and extend_len > 0:
            pad = torch.zeros(
                (full_audio_input_mask.shape[0], extend_len),
                dtype=full_audio_input_mask.dtype,
                device=full_audio_input_mask.device,
            )
            full_audio_input_mask = torch.cat([full_audio_input_mask, pad], dim=-1)

        outputs = self.forward(
            input_ids=generated_ids,
            attention_mask=full_attention_mask,
            audio_data=audio_data,
            audio_data_seqlens=audio_data_seqlens,
            audio_input_mask=full_audio_input_mask,
            **gen_kwargs,
        )
        return {
            "generated_ids": generated_ids,
            "rewards": outputs.rewards,
        }
