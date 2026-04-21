# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import copy
import random
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf
from peft import PeftModel
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    loss_parallel,
    parallelize_module,
)
from transformers import DynamicCache

from nemo.collections.audio.parts.utils.resampling import resample
from nemo.collections.common.tokenizers import AutoTokenizer
from nemo.collections.nlp.parts.nlp_overrides import NLPSaveRestoreConnector
from nemo.collections.speechlm2.data.utils import get_pad_id
from nemo.collections.speechlm2.models.duplex_s2s_model import tokens_to_str
from nemo.collections.speechlm2.parts.augmentation import AudioAugmenter, DEFAULT_CODEC_SETTINGS
from nemo.collections.speechlm2.parts.fusion import create_fusion_module
from nemo.collections.speechlm2.parts.hf_hub import HFHubMixin
from nemo.collections.speechlm2.parts.label_prep import prepare_labels
from nemo.collections.speechlm2.parts.lora import maybe_install_lora
from nemo.collections.speechlm2.parts.metrics.bleu import BLEU
from nemo.collections.speechlm2.parts.metrics.text_wer import TextWER
from nemo.collections.speechlm2.parts.metrics.results_logger import ResultsLogger
from nemo.collections.speechlm2.parts.metrics.token_accuracy import TurnTakingMetrics, FCAccMetrics, FCFalsePositiveMetric
from nemo.collections.speechlm2.parts.metrics.empty_text import EmptyTextMetric
from nemo.collections.speechlm2.parts.optim_setup import configure_optimizers, is_frozen
from nemo.collections.speechlm2.parts.pretrained import (
    load_pretrained_hf,
    set_model_dict_for_partial_init,
    setup_speech_encoder,
)
from nemo.core.neural_types import AudioSignal, LabelsType, LengthsType, NeuralType
from nemo.utils import logging


class ChannelEmbeddings(nn.Module):
    """
    Module for adding channel-specific embeddings to differentiate agent vs user text.
    The addition is done INSIDE forward() so FSDP can properly handle the computation.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        # Zero-initialized learnable embeddings for each channel
        self.agent_embed = nn.Parameter(torch.zeros(hidden_dim))
        self.user_embed = nn.Parameter(torch.zeros(hidden_dim))
    
    def forward(self, agent_embeds: torch.Tensor, user_embeds: torch.Tensor = None):
        """
        Add channel embeddings to input embeddings.
        
        Args:
            agent_embeds: Agent/LLM text embeddings [batch, seq, hidden]
            user_embeds: User/ASR text embeddings [batch, seq, hidden], optional
        
        Returns:
            Tuple of (agent_embeds + agent_channel, user_embeds + user_channel)
        """
        agent_embeds = agent_embeds + self.agent_embed
        if user_embeds is not None:
            user_embeds = user_embeds + self.user_embed
        return agent_embeds, user_embeds


class DuplexSTTModel(LightningModule, HFHubMixin):
    def __init__(self, cfg: dict) -> None:
        assert isinstance(cfg, dict), (
            "You must pass the config to DuplexS2SModel as a Python dict to support hyperparameter serialization "
            f"in PTL checkpoints (we got: '{type(cfg)=}')."
        )
        super().__init__()
        self.save_hyperparameters()

        cfg = DictConfig(cfg)
        self.cfg = cfg.model
        self.target_sample_rate = cfg.data.target_sample_rate
        self.source_sample_rate = cfg.data.source_sample_rate
        self.validation_save_path = os.path.join(cfg.exp_manager.explicit_log_dir, "validation_logs")

        self.advance_text_channel_by = self.cfg.get("advance_text_channel_by", None)
        self.predict_user_text = self.cfg.get("predict_user_text", False)
        self.predict_user_text_prob = self.cfg.get("predict_user_text_prob", 1.0)
        
        # Embedding variants for differentiating agent vs user text channels
        # These are mutually exclusive with each other, and are bypassed for gated fusion methods
        self.tie_and_roll_embed = self.cfg.get("tie_and_roll_embed", False)
        self.roll_shift = self.cfg.get("roll_shift", 100)
        self.use_channel_embeds = self.cfg.get("use_channel_embeds", False)
        
        # Fusion method for combining multi-modal embeddings
        # Options: "add", "concat", "gated_simple", "gated_gmu"
        self.fuse_method = self.cfg.get("fuse_method", "add")
        
        # For gated methods, bypass channel embeddings and tie_and_roll
        self._use_learned_gating = self.fuse_method in ("gated_simple", "gated_gmu")
        if self._use_learned_gating:
            if self.tie_and_roll_embed:
                logging.warning("fuse_method='%s' overrides tie_and_roll_embed. "
                                "Gating mechanism will handle channel differentiation.", self.fuse_method)
                self.tie_and_roll_embed = False
            if self.use_channel_embeds:
                logging.warning("fuse_method='%s' overrides use_channel_embeds. "
                                "Gating mechanism will handle channel differentiation.", self.fuse_method)
                self.use_channel_embeds = False
        
        if self.tie_and_roll_embed and self.use_channel_embeds:
            raise ValueError("tie_and_roll_embed and channel_embeds are mutually exclusive")

        # Load LLM first
        llm = load_pretrained_hf(self.cfg.pretrained_llm, pretrained_weights=self.cfg.pretrained_weights).train()

        # Handle different model types with all their specific configurations
        if 'Nemotron' in self.cfg.pretrained_llm:
            # ====== NEMOTRON-SPECIFIC HANDLING ======
            self.tokenizer = AutoTokenizer(self.cfg.pretrained_llm, use_fast=True)
            self.tokenizer.bos_token = '<s>'
            self.tokenizer.eos_token = '</s>'
            self.tokenizer.pad_token = '<SPECIAL_12>'
            # self.user_bos_id = self.tokenizer.text_to_ids('<SPECIAL_13>')[0]
            # self.user_eos_id = self.tokenizer.text_to_ids('<SPECIAL_14>')[0]
            self.user_bos_id = self.tokenizer.text_to_ids('^')[0]
            self.user_eos_id = self.tokenizer.text_to_ids('$')[0]

            self.llm = getattr(llm, self.cfg.get("base_model_name", "backbone"))
            self.lm_head = llm.lm_head
            embed_tokens_name = self.cfg.get("embed_tokens_name", "embeddings")
            self.embed_tokens = getattr(self.llm, embed_tokens_name)

            delattr(self.llm, embed_tokens_name)
        elif 'Qwen2.5' in self.cfg.pretrained_llm:
            # ====== QWEN2.5-SPECIFIC HANDLING ======
            self.tokenizer = AutoTokenizer(self.cfg.pretrained_llm, use_fast=True)
            logging.warning("Tokenizer does not have a `bos_token`. Setting it to '<|im_start|>'.")
            self.tokenizer.bos_token = '<|im_start|>'
            self.tokenizer.eos_token = '<|im_end|>'
            self.user_bos_id = self.tokenizer.text_to_ids('^')[0]
            self.user_eos_id = self.tokenizer.text_to_ids('$')[0]

            if self.cfg.get("use_extra_id_for_pad", False):
                self.tokenizer.pad_token = '<|extra_1|>'

            self.llm = llm.model
            self.lm_head = llm.lm_head
            self.embed_tokens = self.llm.embed_tokens

            del self.llm.embed_tokens
        else:
            self.tokenizer = AutoTokenizer(self.cfg.pretrained_llm, use_fast=True)
            self.llm = llm.model
            self.lm_head = llm.lm_head
            self.embed_tokens = self.llm.embed_tokens
            del self.llm.embed_tokens
            self.user_bos_id = self.tokenizer.text_to_ids('^')[0]
            self.user_eos_id = self.tokenizer.text_to_ids('$')[0]

        # Resolve FC token IDs (mirrors dataset logic in s2s_dataset.py)
        if 'Nemotron' in self.cfg.pretrained_llm:
            default_fc_bos_token, default_fc_eos_token = '<SPECIAL_13>', '<SPECIAL_14>'
        elif 'Qwen2.5' in self.cfg.pretrained_llm:
            default_fc_bos_token, default_fc_eos_token = '<tool_call>', '</tool_call>'
        else:
            default_fc_bos_token, default_fc_eos_token = None, None

        fc_bos_token = self.cfg.get("agent_fc_bos_token", default_fc_bos_token)
        fc_eos_token = self.cfg.get("agent_fc_eos_token", default_fc_eos_token)
        self.agent_fc_bos_id = self.tokenizer.text_to_ids(fc_bos_token)[0] if fc_bos_token else self.text_bos_id
        self.agent_fc_eos_id = self.tokenizer.text_to_ids(fc_eos_token)[0] if fc_eos_token else self.text_eos_id
        logging.info(
            f"[FC tokens] agent_fc_bos_id={self.agent_fc_bos_id} ('{fc_bos_token}'), "
            f"agent_fc_eos_id={self.agent_fc_eos_id} ('{fc_eos_token}')"
        )

        # Resolve prefill tokens for post-FC response prefill
        # Import helper used by dataset side as well
        from nemo.collections.speechlm2.data.function_call import resolve_prefill_tokens as _resolve_prefill
        # Build a minimal model_cfg-like dict so the resolver picks the right defaults
        _model_cfg = {"pretrained_llm": self.cfg.pretrained_llm}
        self.prefill_start_id, self.prefill_end_id = _resolve_prefill(
            self.cfg, _model_cfg, self.tokenizer
        )

        if self.predict_user_text:
            self.asr_head = copy.deepcopy(self.lm_head)

            if self.tie_and_roll_embed:
                # Tie ASR embedding to LLM embedding (will apply roll during forward)
                self.embed_asr_tokens = self.embed_tokens
                logging.info(f"Tied embed_asr_tokens to embed_tokens with roll_shift={self.roll_shift}")
            else:
                # Default: deep copy for separate ASR embeddings
                self.embed_asr_tokens = copy.deepcopy(self.embed_tokens)
        
        # Channel embeddings for differentiating agent vs user text
        if self.use_channel_embeds:
            # Get hidden dimension from embed_tokens
            hidden_dim = self.embed_tokens.weight.shape[1]
            # Wrap in nn.Module so it can be FSDP-sharded (avoids DTensor/Tensor mixing)
            self.channel_embed_module = ChannelEmbeddings(hidden_dim)
            logging.info(f"Created channel embeddings with hidden_dim={hidden_dim}")

        # Create fusion module for combining multi-modal embeddings
        hidden_dim = self.embed_tokens.weight.shape[1]
        self.fusion_module = create_fusion_module(
            fuse_method=self.fuse_method,
            hidden_dim=hidden_dim,
            agent_text_weight=self.cfg.get("duplex_text_channel_weight", 1.0),
            user_audio_weight=self.cfg.get("duplex_user_channel_weight", 1.0),
            user_text_weight=self.cfg.get("duplex_asr_text_weight", 1.0),
        )

        maybe_install_lora(self)

        # Load the pretrained streaming ASR model
        setup_speech_encoder(self)

        if self.cfg.get("pretrained_perception_from_s2s", None):
            self.init_perception_from_another_s2s_checkpoint(self.cfg.pretrained_perception_from_s2s)

        if self.cfg.get("pretrained_s2s_model", None):
            logging.info(f"Loading pretrained s2s model from {self.cfg.pretrained_s2s_model}")
            if os.path.isdir(self.cfg.pretrained_s2s_model) and self.cfg.get("incremental_loading", False):
                # Hugging Face format
                from safetensors import safe_open
                import gc
                
                # Load tensors incrementally to avoid OOM
                model_state_dict = self.state_dict()
                loaded_keys = []
                missing_keys = []
                
                with safe_open(os.path.join(self.cfg.pretrained_s2s_model, "model.safetensors"), framework="pt", device="cpu") as f:
                    available_keys = f.keys()
                    for key in available_keys:
                        if key in model_state_dict:
                            # Load tensor and copy to model parameter
                            tensor = f.get_tensor(key)
                            model_state_dict[key].copy_(tensor)
                            loaded_keys.append(key)
                            del tensor  # Free memory immediately
                        else:
                            missing_keys.append(key)
                        
                        # Periodic garbage collection for very large models
                        if len(loaded_keys) % 100 == 0:
                            gc.collect()
                
                logging.info(f"Loaded {len(loaded_keys)} tensors from pretrained model")
                if missing_keys:
                    logging.warning(f"Keys in checkpoint but not in model: {len(missing_keys)} keys")
                
                del model_state_dict
                gc.collect()
            else:
                self.init_from_model_from_ckpt(self.cfg.pretrained_s2s_model)

        self._use_fsdp = False
        self._use_tp = False

        # Initialize audio augmenter if any augmentation is enabled
        if (self.cfg.get('use_old_noise_aug', None) or 
            self.cfg.get('use_room_ir_aug', None) or 
            self.cfg.get('use_mic_ir_aug', None) or 
            self.cfg.get('use_codec_aug', None)):
            self.audio_augmenter = AudioAugmenter(sample_rate=self.source_sample_rate)

        # Early interruption augmentation counters for cumulative logging
        self.early_interruption_total = 0
        self.early_interruption_attempted = 0
        self.early_interruption_successful = 0

        # ASR loss inclusion counters for cumulative logging
        self.asr_loss_batches_total = 0
        self.asr_loss_batches_included = 0

        # MCQ delay counters for cumulative logging
        self.mcq_delay_total_cuts = 0
        self.mcq_delay_total_actual = 0

    def init_perception_from_another_s2s_checkpoint(self, checkpoint_path):
        if checkpoint_path is not None:
            if '.nemo' in checkpoint_path:
                with tempfile.TemporaryDirectory() as tmpdir:
                    NLPSaveRestoreConnector._unpack_nemo_file(checkpoint_path, tmpdir)
                    checkpoint_path = f"{tmpdir}/model_weights.ckpt"
                    checkpoint_state = torch.load(checkpoint_path, map_location='cpu')
            elif os.path.isdir(checkpoint_path):
                logging.info(f"Loading from HuggingFace format directory: {checkpoint_path}")
                from safetensors import safe_open

                target_state = self.perception.state_dict()
                loaded_keys = []
                skipped_keys = []

                with safe_open(os.path.join(checkpoint_path, "model.safetensors"), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if not key.startswith("perception."):
                            continue
                        target_key = key.replace("perception.", "", 1)
                        if target_key in target_state:
                            tensor = f.get_tensor(key)
                            if target_state[target_key].shape == tensor.shape:
                                target_state[target_key].copy_(tensor)
                                loaded_keys.append(target_key)
                            else:
                                skipped_keys.append(target_key)
                            del tensor
                        else:
                            skipped_keys.append(target_key)

                logging.info(
                    f"Loaded {len(loaded_keys)} perception tensors from HuggingFace checkpoint directory"
                )
                if skipped_keys:
                    logging.warning(
                        f"Skipped {len(skipped_keys)} perception tensors due to missing keys or shape mismatch"
                    )
                return
            else:
                checkpoint_state = torch.load(checkpoint_path, weights_only=False, map_location='cpu')['state_dict']

            checkpoint_state = {
                k.replace("perception.", ""): v for k, v in checkpoint_state.items() if "perception." in k
            }
            checkpoint_state = set_model_dict_for_partial_init(checkpoint_state, self.perception.state_dict())
            self.perception.load_state_dict(checkpoint_state, strict=True)

    def init_from_model_from_ckpt(self, checkpoint_path):
        if checkpoint_path is not None:
            if '.nemo' in checkpoint_path:
                with tempfile.TemporaryDirectory() as tmpdir:
                    NLPSaveRestoreConnector._unpack_nemo_file(checkpoint_path, tmpdir)
                    checkpoint_path = f"{tmpdir}/model_weights.ckpt"
                    checkpoint_state = torch.load(checkpoint_path, map_location='cpu')
            elif os.path.isdir(checkpoint_path):
                logging.info(f"Loading from HuggingFace format directory: {checkpoint_path}")
                from safetensors import safe_open

                model_state_dict = self.state_dict()
                loaded_keys = []
                skipped_keys = []

                with safe_open(os.path.join(checkpoint_path, "model.safetensors"), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if key in model_state_dict:
                            tensor = f.get_tensor(key)
                            if model_state_dict[key].shape == tensor.shape:
                                model_state_dict[key].copy_(tensor)
                                loaded_keys.append(key)
                            else:
                                skipped_keys.append(key)
                            del tensor
                        else:
                            skipped_keys.append(key)

                logging.info(
                    f"Loaded {len(loaded_keys)} tensors from HuggingFace checkpoint directory without recursive from_pretrained()"
                )
                if skipped_keys:
                    logging.warning(
                        f"Skipped {len(skipped_keys)} tensors due to missing keys or shape mismatch"
                    )
                return
            else:
                checkpoint_state = torch.load(checkpoint_path, weights_only=False, map_location='cpu')['state_dict']

            checkpoint_state = set_model_dict_for_partial_init(checkpoint_state, self.state_dict())
            self.load_state_dict(checkpoint_state, strict=True)

    @property
    def text_vocab_size(self):
        """Return the size of the text tokenizer."""
        return self.tokenizer.vocab_size

    @property
    def text_bos_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def text_eos_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def text_pad_id(self) -> int:
        """
        Text pad ID is used as a 'blank' for frames when the model is not speaking
        and for frames where the model is speaking but has already predicted the
        entire text channel's content.

        Example:

            flow:         |---user---||-------assistant--------||-user-|
            text channel:  0000000000  1xxxxxxx0000000000000002  000000

        Where 0 indicates PAD ID, 1 indicates BOS ID, 2 indacates EOS ID,
        and x indicates tokens corresponding to actual text

        """
        return get_pad_id(self.tokenizer)

    def forward(
            self,
            input_embeds: Tensor,
            cache=None,
            input_audio_tokens=None,
            seq_mask=None,
            target_text_tokens=None,
            compute_asr=None,
    ) -> dict[str, Tensor]:
        """
        Text prediction only (audio_loss_weight=0).
        """
        # Determine whether to compute ASR logits (defaults to self.predict_user_text if not specified)
        if compute_asr is None:
            compute_asr = self.predict_user_text

        # Handle different cache parameter names for different models
        if 'Nemotron' in self.cfg.pretrained_llm:
            kwargs = {
                "inputs_embeds": input_embeds,
                "return_dict": True,
                "use_cache": cache is not None,
            }
            if cache is not None:
                kwargs['use_cache'] = True
                kwargs[self.cfg.get("cache_key", "past_key_values")] = cache
            out = self.llm(**kwargs)
        else:
            out = self.llm(
                inputs_embeds=input_embeds, past_key_values=cache, use_cache=cache is not None, return_dict=True
            )

        B, T = input_embeds.shape[:2]
        text_logits = self.lm_head(out['last_hidden_state'])

        if compute_asr:
            asr_in = out['last_hidden_state']
            asr_logits = self.asr_head(asr_in)  # (B, T, asr_vocab_size)

        if not self.training:
            if self.cfg.get("inference_pad_boost", None):
                text_logits[:, :, self.text_pad_id] += self.cfg.inference_pad_boost
            if self.cfg.get("inference_bos_boost", None):
                text_logits[:, :, self.text_bos_id] += self.cfg.inference_bos_boost
            if self.cfg.get("inference_eos_boost", None):
                text_logits[:, :, self.text_eos_id] += self.cfg.inference_eos_boost
            
            if compute_asr:
                if self.cfg.get("inference_user_pad_boost", None):
                    asr_logits[:, :, self.text_pad_id] += self.cfg.inference_user_pad_boost
                if self.cfg.get("inference_user_bos_boost", None):
                    asr_logits[:, :, self.user_bos_id] += self.cfg.inference_user_bos_boost
                if self.cfg.get("inference_user_eos_boost", None):
                    asr_logits[:, :, self.text_eos_id] += self.cfg.inference_user_eos_boost

        ans = {"text_logits": text_logits}
        if compute_asr:
            ans["asr_logits"] = asr_logits

        if cache is not None:
            if 'Nemotron' in self.cfg.pretrained_llm:
                cache_key = self.cfg.get("cache_key", "cache_params")
                ans["cache"] = getattr(out, cache_key, out.get(cache_key))
            else:
                ans["cache"] = out["past_key_values"]

        return ans

    def _is_noise_augmentation_dataset(self, formatter: str) -> bool:
        if self.cfg.get('force_use_noise_augmentation', False):
            return True
        return formatter != 's2s_duplex_overlap_as_s2s_duplex' and formatter != 'nemo_tarred_to_duplex'

    def _maybe_zero_out_scale_for_asr(self, loss_scale: torch.Tensor, text_labels: torch.Tensor,
                                      batch: dict) -> torch.Tensor:
        """
        Zero out the loss scale after text_bos_id token for ASR datasets.
        When filler responses have been injected, skip zeroing so that
        the normal token-level loss weights apply (only pad regions masked).
        """
        if batch['formatter'][0] == 'nemo_tarred_to_duplex':
            if batch.get('has_filler_response', False):
                return loss_scale
            for i in range(text_labels.shape[0]):
                bos_indices = (text_labels[i] == self.text_bos_id).nonzero(as_tuple=True)
                if bos_indices[0].numel() > 0:
                    bos_idx = bos_indices[0][0].item()
                    loss_scale[i, bos_idx + 1:, :] = 0
        return loss_scale

    def _convert_pad_to_sil(self, target_tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Convert pad tokens to sil tokens when agent is in listening state.
        """
        if 'Nemotron' in self.cfg.pretrained_llm:
            sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<SPECIAL_11>')
        elif 'Qwen2.5' in self.cfg.pretrained_llm:
            sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<|object_ref_start|>')
        else:
            logging.warning("Model type not supported for sil_token conversion, skipping conversion")
            return target_tokens, None

        if sil_id is None:
            logging.warning("sil_token not found in tokenizer vocabulary, skipping conversion")
            return target_tokens, None

        target_tokens = target_tokens.clone()
        B, T = target_tokens.shape

        for b in range(B):
            inside_speech = False

            for t in range(T):
                token = target_tokens[b, t].item()

                if token == self.text_bos_id:
                    inside_speech = True
                elif token == self.text_eos_id:
                    inside_speech = False
                elif token == self.text_pad_id and not inside_speech:
                    target_tokens[b, t] = sil_id

        return target_tokens, sil_id

    def prepare_inputs(self, batch: dict, include_asr_loss: bool = True):     


        # Apply augmentations in order: noise -> room IR -> mic IR -> codec
        # Each augmentation has its own independent condition and flag
        
        # 1. Noise augmentation (controlled by use_old_noise_aug flag)
        if self.cfg.get('use_old_noise_aug', None) and self.training and self._is_noise_augmentation_dataset(batch["formatter"][0]):
            noise_prob = self.cfg.get('old_noise_prob', 0.99)
            noise_min_snr = self.cfg.get('old_noise_min_snr', 20)
            noise_max_snr = self.cfg.get('old_noise_max_snr', 50)
            noise_path = self.cfg.get('old_noise_aug_path', None)
            noise_path_name = "*"
            
            if noise_prob and random.random() < noise_prob and noise_path:
                import os
                batch["source_audio"] = self.audio_augmenter.add_noise_to_batch(
                    batch["source_audio"],
                    os.path.join(noise_path, noise_path_name),
                    snr_db=random.randint(noise_min_snr, noise_max_snr),
                    noise_prob_scale_user=self.cfg.get('noise_prob_scale_user', 0.3),
                    noise_prob_scale_user_min_snr=self.cfg.get('noise_prob_scale_user_min_snr', -15),
                    noise_prob_scale_user_max_snr=self.cfg.get('noise_prob_scale_user_max_snr', 24),
                    snr_measure_dur=self.cfg.get('snr_measure_dur', 0.0),
                    noise_resample=self.cfg.get('noise_resample', True),
                    noise_prob_low_pass=self.cfg.get('noise_prob_low_pass', 0.1),
                )
        
        # 2. Room impulse response augmentation
        if self.cfg.get('use_room_ir_aug', None) and self.training and self._is_noise_augmentation_dataset(batch["formatter"][0]):
            roomir_prob = self.cfg.get('roomir_prob', 0.0)
            roomir_path = self.cfg.get('roomir_aug_path', None)
            
            if roomir_prob > 0 and roomir_path and random.random() < roomir_prob:
                batch["source_audio"] = self.audio_augmenter.add_room_ir_to_batch(
                    batch["source_audio"],
                    batch["source_audio_lens"],
                    roomir_path,
                    use_loudness_norm=self.cfg.get('roomir_use_loudness_norm', True),
                )
        
        # 3. Microphone impulse response augmentation
        if self.cfg.get('use_mic_ir_aug', None) and self.training and self._is_noise_augmentation_dataset(batch["formatter"][0]):
            micir_prob = self.cfg.get('micir_prob', 0.0)
            micir_path = self.cfg.get('micir_aug_path', None)
            
            if micir_prob > 0 and micir_path and random.random() < micir_prob:
                batch["source_audio"] = self.audio_augmenter.add_mic_ir_to_batch(
                    batch["source_audio"],
                    batch["source_audio_lens"],
                    micir_path,
                    use_loudness_norm=self.cfg.get('micir_use_loudness_norm', True),
                )
        
        # 4. Codec augmentation
        if self.cfg.get('use_codec_aug', None) and self.training and self._is_noise_augmentation_dataset(batch["formatter"][0]):
            codec_prob = self.cfg.get('codec_prob', 0.0)
            codec_settings = self.cfg.get('codec_settings', None)
            
            if codec_prob > 0 and random.random() < codec_prob:
                # Use custom codec settings if provided, otherwise use defaults
                if codec_settings is None:
                    codec_settings = DEFAULT_CODEC_SETTINGS
                batch["source_audio"] = self.audio_augmenter.add_codec_to_batch(
                    batch["source_audio"],
                    batch["source_audio_lens"],
                    codec_settings,
                )


        
        source_encoded, source_encoded_lens, asr_emb = self.perception(
            input_signal=batch["source_audio"],
            input_signal_length=batch["source_audio_lens"],
            return_encoder_emb=True,
        )

        target_tokens = batch["target_tokens"]

        if "prompt_tokens" in batch:
            prompt_embedded = self.embed_tokens(batch["prompt_tokens"])
            B, max_prompt_len, H = prompt_embedded.shape
            T_src = source_encoded.shape[1]
            T_tgt = target_tokens.shape[1]

            new_source_encoded = torch.zeros(B, max_prompt_len + T_src, H,
                                             dtype=source_encoded.dtype, device=source_encoded.device)
            new_target_tokens = torch.full((B, max_prompt_len + T_tgt), self.text_pad_id, dtype=target_tokens.dtype, device=target_tokens.device)
            # If source_tokens are present (used by ASR head for user text prediction),
            # prepend PADs to align ASR labels with the prompt span as well.
            if "source_tokens" in batch:
                source_tokens = batch["source_tokens"]
                T_src_tok = source_tokens.shape[1]
                new_source_tokens = torch.full(
                    (B, max_prompt_len + T_src_tok),
                    self.text_pad_id,
                    dtype=source_tokens.dtype,
                    device=source_tokens.device,
                )

            # For each item, insert prompt and original data at correct offsets
            for i, prompt_len in enumerate(batch["prompt_token_lens"]):
                prompt_len = prompt_len.item()

                if prompt_len > 0:
                    new_source_encoded[i, :prompt_len, :] = prompt_embedded[i, :prompt_len, :]

                src_len = source_encoded_lens[i].item()
                new_source_encoded[i, prompt_len:prompt_len + src_len, :] = source_encoded[i, :src_len, :]

                tgt_len = batch["target_token_lens"][i].item()
                new_target_tokens[i, prompt_len:prompt_len + tgt_len] = target_tokens[i, :tgt_len]

                source_encoded_lens[i] = prompt_len + src_len
                batch["target_token_lens"][i] = prompt_len + tgt_len
                
                # If source_tokens exist, copy them after the prompt and update lengths
                if "source_tokens" in batch:
                    src_len = batch["source_token_lens"][i].item()
                    new_source_tokens[i, prompt_len:prompt_len + src_len] = source_tokens[i, :src_len]
                    batch["source_token_lens"][i] = prompt_len + src_len
            
            source_encoded = new_source_encoded
            target_tokens = new_target_tokens
            if "source_tokens" in batch:
                batch["source_tokens"] = new_source_tokens

        if (diff := target_tokens.shape[1] - source_encoded.shape[1]) < 0:
            target_tokens = torch.cat([
                target_tokens,
                (torch.ones(source_encoded.shape[0], abs(diff), device=source_encoded.device) * self.text_pad_id).to(
                    torch.long),
            ], dim=-1)
        elif diff > 0:
            target_tokens = target_tokens[:, : source_encoded.shape[1]]

        # Optional: convert pad tokens to sil tokens
        sil_id = None
        if self.cfg.get("use_sil_token", False):
            target_tokens, sil_id = self._convert_pad_to_sil(target_tokens)

        # Determine if ASR-related computation should be done for this batch
        compute_asr_for_batch = self.predict_user_text and include_asr_loss

        inputs = prepare_labels(
            batch=batch,
            target_tokens=target_tokens,
            source_encoded=source_encoded,
            cfg=self.cfg,
            predict_user_text=compute_asr_for_batch,
            user_bos_id=self.user_bos_id,
            user_eos_id=self.user_eos_id,
            text_pad_id=self.text_pad_id,
            text_bos_id=self.text_bos_id,
            text_eos_id=self.text_eos_id,
            advance_text_channel_by=self.advance_text_channel_by,
            use_tp=self._use_tp,
            device_mesh=self.device_mesh if self._use_tp else None,
        )

        source_encoded = inputs["source_encoded"]
        text_inputs = inputs["text_inputs"]
        text_labels = inputs["text_labels"]
        if compute_asr_for_batch:
            asr_inputs = inputs["asr_inputs"]
            asr_labels = inputs["asr_labels"]

        # Embed agent text (LLM output channel)
        # Note: For gated fusion, weights are handled by the fusion module
        agent_text_embeds = self.embed_tokens(text_inputs)
        
        # Embed user text (ASR channel) if needed
        user_text_embeds = None
        if compute_asr_for_batch:
            user_text_embeds = self.embed_asr_tokens(asr_inputs)
        
        # Apply tie_and_roll and channel_embeds transformations (skipped for gated fusion)
        agent_text_embeds, user_text_embeds = self._apply_embedding_transformations(agent_text_embeds, user_text_embeds)
        
        # User audio channel (note: source_encoded[:, :-1] to align with text inputs)
        user_audio_embeds = source_encoded[:, :-1]
        
        # Fuse all modalities using the configured fusion method
        input_embeds = self.fusion_module(
            agent_text_embeds=agent_text_embeds,
            user_audio_embeds=user_audio_embeds,
            user_text_embeds=user_text_embeds,
        )

        seq_mask = torch.ones_like(text_labels.unsqueeze(-1), device=self.device, dtype=torch.bool)

        if self.cfg.get("mask_sequence_loss", True):
            for i in range(batch["target_token_lens"].size(0)):
                speech_end_idx = batch["target_token_lens"][i]
                seq_mask[i, speech_end_idx:, :] = 0

        loss_scale = seq_mask.clone().float()
        asr_loss_scale = seq_mask.clone().float()
        if self.cfg.get("token_loss_weight"):
            token_weights = self.cfg.token_loss_weight
            pad_weight = token_weights.get("pad", 1.0)
            bos_weight = token_weights.get("bos", 1.0)
            eos_weight = token_weights.get("eos", 1.0)
            text_weight = token_weights.get("text", 1.0)
            sil_weight = token_weights.get("sil", 1.0)
            fc_bos_weight = token_weights.get("fc_bos", None)
            fc_eos_weight = token_weights.get("fc_eos", None)

            # Build the innermost fallback (text_weight), then wrap with FC checks if configured
            if sil_id is not None:
                base_weight = torch.where(
                    text_labels.unsqueeze(-1) == sil_id, sil_weight, text_weight
                )
            else:
                base_weight = torch.full_like(text_labels.unsqueeze(-1), text_weight, dtype=torch.float)

            # Layer FC BOS/EOS weights on top of base
            if fc_bos_weight is not None:
                base_weight = torch.where(
                    text_labels.unsqueeze(-1) == self.agent_fc_bos_id, fc_bos_weight, base_weight
                )
            if fc_eos_weight is not None:
                base_weight = torch.where(
                    text_labels.unsqueeze(-1) == self.agent_fc_eos_id, fc_eos_weight, base_weight
                )

            # Standard BOS/EOS/PAD layers (outermost = highest priority)
            loss_scale = torch.where(
                text_labels.unsqueeze(-1) == self.text_pad_id, pad_weight,
                torch.where(
                    text_labels.unsqueeze(-1) == self.text_bos_id, bos_weight,
                    torch.where(
                        text_labels.unsqueeze(-1) == self.text_eos_id, eos_weight,
                        base_weight
                    )
                )
            )
            loss_scale = self._maybe_zero_out_scale_for_asr(loss_scale, text_labels, batch)
            # Re-apply seq_mask to ensure positions beyond target_token_lens are zeroed
            # (token_loss_weight torch.where overwrites the original seq_mask zeroing)
            loss_scale = loss_scale * seq_mask.float()

            # Debug: log FC token loss weights (once per 100 steps to avoid spam)
            if fc_bos_weight is not None or fc_eos_weight is not None:
                step = getattr(self, 'global_step', 0)
                if step % 100 == 0:
                    fc_bos_mask = (text_labels == self.agent_fc_bos_id)
                    fc_eos_mask = (text_labels == self.agent_fc_eos_id)
                    n_fc_bos = fc_bos_mask.sum().item()
                    n_fc_eos = fc_eos_mask.sum().item()
                    if n_fc_bos > 0 or n_fc_eos > 0:
                        fc_bos_scales = loss_scale[fc_bos_mask.unsqueeze(-1).expand_as(loss_scale)].tolist() if n_fc_bos > 0 else []
                        fc_eos_scales = loss_scale[fc_eos_mask.unsqueeze(-1).expand_as(loss_scale)].tolist() if n_fc_eos > 0 else []
                        logging.info(
                            f"[FC loss_scale] step={step}: "
                            f"fc_bos(id={self.agent_fc_bos_id}): count={n_fc_bos}, weights={fc_bos_scales[:4]}, "
                            f"fc_eos(id={self.agent_fc_eos_id}): count={n_fc_eos}, weights={fc_eos_scales[:4]}"
                        )

            # Zero out loss for prefill region (PREFILL_START ... PREFILL_END inclusive)
            if self.cfg.get("prefill_post_fc_response", False):
                for i in range(text_labels.size(0)):
                    pf_starts = (text_labels[i] == self.prefill_start_id).nonzero(as_tuple=True)[0].tolist()
                    pf_ends = (text_labels[i] == self.prefill_end_id).nonzero(as_tuple=True)[0].tolist()
                    for ps in pf_starts:
                        pe = next((p for p in pf_ends if p > ps), None)
                        if pe is not None:
                            loss_scale[i, ps:pe + 1, :] = 0.0

                step = getattr(self, 'global_step', 0)
                if step % 100 == 0:
                    from nemo.collections.speechlm2.models.debug import log_prefill_and_repeat_regions
                    log_prefill_and_repeat_regions(
                        text_labels=text_labels,
                        loss_scale=loss_scale,
                        tokenizer=self.tokenizer,
                        prefill_start_id=self.prefill_start_id,
                        prefill_end_id=self.prefill_end_id,
                        text_bos_id=self.text_bos_id,
                        text_eos_id=self.text_eos_id,
                        text_pad_id=self.text_pad_id,
                        text_weight=text_weight,
                    )

            if compute_asr_for_batch:
                asr_loss_scale = torch.where(
                    asr_labels.unsqueeze(-1) == self.text_pad_id, pad_weight,
                    torch.where(
                        asr_labels.unsqueeze(-1) == self.user_bos_id, bos_weight,
                        torch.where(
                            asr_labels.unsqueeze(-1) == self.user_eos_id, eos_weight,
                            text_weight
                        )
                        )
                )

        effective_io_lens = source_encoded_lens - 1
        fc_max_total_tokens = self.cfg.get("max_fc_total_tokens", None) if "agent_fc_bos_id" in batch else None
        if fc_max_total_tokens is not None:
            fc_max_total_tokens = int(fc_max_total_tokens)
            if fc_max_total_tokens > 0 and input_embeds.shape[1] > fc_max_total_tokens:
                input_embeds = input_embeds[:, :fc_max_total_tokens, :]
                text_labels = text_labels[:, :fc_max_total_tokens]
                loss_scale = loss_scale[:, :fc_max_total_tokens, :]
                seq_mask = seq_mask[:, :fc_max_total_tokens, :]
                effective_io_lens = torch.clamp(effective_io_lens, max=fc_max_total_tokens)
                if compute_asr_for_batch:
                    asr_labels = asr_labels[:, :fc_max_total_tokens]
                    asr_loss_scale = asr_loss_scale[:, :fc_max_total_tokens, :]

        ans = {
            "input_embeds": input_embeds,
            "input_lens": effective_io_lens,
            "output_lens": effective_io_lens,
            "text_labels": text_labels,
            "loss_scale": loss_scale,
            "seq_mask": seq_mask,
            "compute_asr": compute_asr_for_batch,
        }
        if compute_asr_for_batch:
            ans["asr_labels"] = asr_labels
            ans["asr_loss_scale"] = asr_loss_scale
        return ans

    def training_step(self, batch: dict, batch_idx: int):
        for m in (self.perception.preprocessor, self.perception.encoder, self.llm):
            if is_frozen(m):
                m.eval()

        res = {"learning_rate": torch.as_tensor(
            self.trainer.optimizers[0].param_groups[0]['lr'] if self._trainer is not None else 0)}

        if batch["audio_data"] is not None:
            is_fc_batch = "agent_fc_bos_id" in batch["audio_data"]
            # Determine whether to include ASR loss for this batch
            # ASR data (nemo_tarred_to_duplex) always includes ASR loss
            # Other data includes ASR loss with probability predict_user_text_prob
            # NOTE: The random decision MUST be synchronized across all ranks to avoid
            # FSDP collective operation misalignment (which causes NCCL timeouts)
            is_asr_data = batch["audio_data"]["formatter"][0] == 'nemo_tarred_to_duplex'
            
            if is_asr_data:
                include_asr_loss = True
            else:
                # Synchronize random decision across all ranks
                if dist.is_available() and dist.is_initialized():
                    # Rank 0 makes the decision and broadcasts to all other ranks
                    random_val = torch.tensor([random.random()], device=self.device)
                    dist.broadcast(random_val, src=0)
                    include_asr_loss = random_val.item() < self.predict_user_text_prob
                else:
                    include_asr_loss = random.random() < self.predict_user_text_prob
            
            # Track ASR loss inclusion stats
            if self.predict_user_text:
                self.asr_loss_batches_total += 1
                if include_asr_loss:
                    self.asr_loss_batches_included += 1

            inputs = self.prepare_inputs(batch["audio_data"], include_asr_loss=include_asr_loss)
            
            # Pass compute_asr flag to forward
            forward_outputs = self(inputs["input_embeds"], compute_asr=inputs["compute_asr"])

            num_frames = inputs["input_lens"].sum()
            compute_asr = inputs["compute_asr"]

            with loss_parallel():
                text_logits = forward_outputs["text_logits"]
                if compute_asr:
                    asr_logits = forward_outputs["asr_logits"]

                # if self.cfg.get("mask_sequence_loss", True):
                #     text_logits = text_logits * inputs["seq_mask"][:, :, 0].unsqueeze(-1)

                text_loss = (torch.nn.functional.cross_entropy(
                                        text_logits.flatten(0, 1),
                                        inputs["text_labels"].flatten(0, 1),
                                        reduction="none",
                                    )
                                    * inputs["loss_scale"][:, :, 0].flatten(0, 1)
                            ).sum(-1) / num_frames

                if compute_asr:
                    asr_loss = (
                        torch.nn.functional.cross_entropy(
                            asr_logits.flatten(0, 1),
                            inputs["asr_labels"].flatten(0, 1),
                            reduction="none",
                        )
                        * inputs["asr_loss_scale"][:, :, 0].flatten(0, 1)
                    ).sum(-1) / num_frames
                    if self.cfg.get("debug", False):
                        batch_idx = 0
                        stacked = torch.stack([inputs["asr_labels"][batch_idx], inputs["asr_loss_scale"][batch_idx, :, 0].int()], dim=1)
                        stacked = stacked * (stacked != self.text_pad_id)
                        print("Stacked asr_labels and asr_loss_scale for first batch (up to 500 steps):")
                        print(stacked[:500].int())
                        import pdb; pdb.set_trace()

                with torch.no_grad():
                    predicted_tokens = torch.argmax(text_logits, dim=-1)  # (B, T)
                    target_tokens = inputs["text_labels"]  # (B, T)
                    valid_mask = (target_tokens != self.text_pad_id)

                    correct_predictions = (predicted_tokens == target_tokens) & valid_mask

                    if valid_mask.sum() > 0:
                        token_accuracy = correct_predictions.sum().float() / valid_mask.sum().float()
                    else:
                        token_accuracy = torch.tensor(0.0, device=text_logits.device)

                loss = self.cfg.text_loss_weight * text_loss
    
                if compute_asr:
                    loss = loss + self.cfg.get('asr_loss_weight', 1.0) * asr_loss

                B, T = inputs["input_embeds"].shape[:2]
                ans = {
                    "audio_loss": loss,
                    "audio_to_text_loss": text_loss,
                    "batch": B,
                    "length": T,
                    "token_accuracy": token_accuracy,
                }
                if compute_asr:
                    ans["asr_loss"] = asr_loss

                res.update(ans)

        if batch["text_data"] is not None:
            text_input_ids = batch["text_data"]["text_tokens"][:, :-1]
            text_target = batch["text_data"]["text_tokens"][:, 1:]

            text_out = self.llm(
                inputs_embeds=self.embed_tokens(text_input_ids),
                past_key_values=None,
                use_cache=False,
                return_dict=True,
            )
            text_logits = self.lm_head(text_out['last_hidden_state'])  # (B, T, Vt)

            text_loss = torch.nn.functional.cross_entropy(
                text_logits.flatten(0, 1),  # (B, T, Vt) -> (*, Vt)
                text_target.flatten(0, 1),
                ignore_index=self.text_pad_id,
            )
            res.update(
                {
                    "text_to_text_loss": text_loss,
                }
            )

        res["loss"] = (1. - self.cfg.get('text_to_text_loss_weight', 0.0)) * res.get("audio_loss", 0.0) + \
                      self.cfg.get('text_to_text_loss_weight', 0.0) * res.get("text_to_text_loss", 0.0)

        # Track early interruption augmentation stats
        early_interruption_stats = batch.get("early_interruption_stats")
        if early_interruption_stats is not None:
            self.early_interruption_total += early_interruption_stats["batch_total"]
            self.early_interruption_attempted += early_interruption_stats["batch_attempted"]
            self.early_interruption_successful += early_interruption_stats["batch_successful"]
            
            if self.early_interruption_total > 0:
                # self.log("early_interruption_attempted_ratio", 
                #          self.early_interruption_attempted / self.early_interruption_total,
                #          on_step=True, sync_dist=True)
                self.log("early_interruption_successful_ratio", 
                         self.early_interruption_successful / self.early_interruption_total,
                         on_step=True, sync_dist=True)

        # Track MCQ delay stats
        mcq_delay_stats = batch.get("mcq_delay_stats")
        if mcq_delay_stats is not None:
            self.mcq_delay_total_cuts += mcq_delay_stats["total_mcq_cuts"]
            self.mcq_delay_total_actual += mcq_delay_stats["total_actual_delay"]
            
            if self.mcq_delay_total_cuts > 0:
                # Log average actual delay per MCQ cut
                self.log("mcq_avg_actual_delay", 
                         self.mcq_delay_total_actual / self.mcq_delay_total_cuts,
                         on_step=True, sync_dist=True)

        # Track ASR loss inclusion stats
        if self.predict_user_text and self.asr_loss_batches_total > 0:
            self.log("asr_loss_inclusion_ratio", 
                     self.asr_loss_batches_included / self.asr_loss_batches_total,
                     on_step=True, sync_dist=True)

        self.log_dict(res, on_step=True)

        return res

    def on_train_epoch_start(self) -> None:
        pass

    def _should_log_val_bleu_metrics(self) -> bool:
        return self.cfg.get("log_val_bleu_metrics", True)

    def _should_log_val_turn_taking_metrics(self) -> bool:
        return self.cfg.get("log_val_turn_taking_metrics", True)

    def _should_log_val_src_text_metrics(self) -> bool:
        return self.predict_user_text and self.cfg.get("log_val_src_text_metrics", True)

    def on_validation_epoch_start(self) -> None:
        self.results_logger = ResultsLogger(self.validation_save_path).reset()
        self.bleu = BLEU().reset() if self._should_log_val_bleu_metrics() else None

        self.turn_taking_metrics = None
        if self._should_log_val_turn_taking_metrics():
            self.turn_taking_metrics = TurnTakingMetrics(
                eos_token_id=self.tokenizer.text_to_ids('$')[0],
                bos_token_id=self.text_bos_id,
                tolerance=13,
                latency_multiplier=0.08
            ).reset()

        self.src_bleu = None
        self.src_wer = None
        self.empty_user_text = None
        if self._should_log_val_src_text_metrics():
            self.src_bleu = BLEU().reset()
            self.src_wer = TextWER().reset()
            self.empty_user_text = EmptyTextMetric().reset()

        self.fc_acc = FCAccMetrics(
            fc_bos_id=self.agent_fc_bos_id,
            fc_eos_id=self.agent_fc_eos_id,
        ).reset()
        self.fc_fp = FCFalsePositiveMetric(
            fc_bos_id=self.agent_fc_bos_id,
            fc_eos_id=self.agent_fc_eos_id,
        ).reset()

    def _expected_fc_validation_dataset_names(self) -> list[str]:
        try:
            datasets = self.trainer.datamodule.cfg.validation_ds.datasets
        except Exception:
            return []

        names = []
        for name, dataset_cfg in datasets.items():
            if not hasattr(dataset_cfg, "get"):
                continue
            input_cfg = dataset_cfg.get("input_cfg")
            if input_cfg is None:
                continue
            if isinstance(input_cfg, dict):
                input_cfg = [input_cfg]
            elif not isinstance(input_cfg, (list, tuple)):
                try:
                    input_cfg = list(input_cfg)
                except Exception:
                    input_cfg = [input_cfg]
            for source_cfg in input_cfg:
                if not hasattr(source_cfg, "get"):
                    continue
                tags = source_cfg.get("tags") or {}
                if tags.get("s2s_duplex_function_calling", False):
                    names.append(name)
                    break
        return names

    def on_validation_epoch_end(self, prefix="val") -> None:
        if self.bleu is not None:
            bleu = self.bleu.compute()
            for k, m in bleu.items():
                if "qa" not in k and "mmsu" not in k:
                    self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)

        acc_metrics = self.results_logger.compute_and_save()

        for name, result_dict in acc_metrics.items():
            if 'acc' in result_dict:
                self.log(f"{prefix}_{name}_acc", result_dict['acc'].to(self.device), on_epoch=True, sync_dist=True)

            if 'mcq_acc' in result_dict:
                self.log(f"{prefix}_{name}_mcq_acc", result_dict['mcq_acc'].to(self.device), on_epoch=True,
                         sync_dist=True)

        if self.turn_taking_metrics is not None:
            turn_taking_metrics = self.turn_taking_metrics.compute()
            for k, m in turn_taking_metrics.items():
                self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)

        if self.src_bleu is not None:
            src_bleu = self.src_bleu.compute()
            for k, m in src_bleu.items():
                self.log(f"{prefix}_src_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
            src_wer = self.src_wer.compute()
            for k, m in src_wer.items():
                self.log(f"{prefix}_src_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
            empty_user_text = self.empty_user_text.compute()
            for k, m in empty_user_text.items():
                self.log(f"{prefix}_src_{k}", m.to(self.device), on_epoch=True, sync_dist=True)

        if hasattr(self, 'fc_acc') and self.fc_acc is not None:
            fc_metrics = self.fc_acc.compute()
            for name in self._expected_fc_validation_dataset_names():
                fc_metrics.setdefault(f"fc_acc_precision_{name}", torch.tensor(0.0))
                fc_metrics.setdefault(f"fc_acc_recall_{name}", torch.tensor(0.0))
            for k in sorted(fc_metrics.keys()):
                m = fc_metrics[k]
                self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
            logging.info(f"[FC metrics] {', '.join(f'{prefix}_{k}={m.item():.4f}' for k, m in fc_metrics.items())}")

        if hasattr(self, 'fc_fp') and self.fc_fp is not None:
            fc_fp_metrics = self.fc_fp.compute()
            for name in self._expected_fc_validation_dataset_names():
                fc_fp_metrics.setdefault(f"fc_fp_rate_{name}", torch.tensor(0.0))
                fc_fp_metrics.setdefault(f"fc_fp_acc_{name}", torch.tensor(0.0))
            for k in sorted(fc_fp_metrics.keys()):
                m = fc_fp_metrics[k]
                self.log(f"{prefix}_{k}", m.to(self.device), on_epoch=True, sync_dist=True)
            logging.info(f"[FC FP metrics] {', '.join(f'{prefix}_{k}={m.item():.4f}' for k, m in fc_fp_metrics.items())}")

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def _force_write_post_fc_response(self, results, dataset_batch):
        """Force-write ground truth post-FC response text into inference output.

        1. Find agent_fc_bos positions in both GT and predicted (for matching tool calls)
        2. Match predicted to GT fc_bos by nearest position within tolerance
        3. For each matched pair: find the predicted fc_eos after the matched fc_bos,
           then write [agent_bos, GT_text..., agent_eos] at pred_fc_eos + post_fc_res_delay
        """
        tokens_text = results["tokens_text"]         # [B, T]
        target_tokens = dataset_batch["target_tokens"]  # [B, T]
        fc_post_res_tokens = dataset_batch["fc_post_res_tokens"]  # [B, num_turns, max_len]
        fc_post_res_lens = dataset_batch["fc_post_res_lens"]      # [B, num_turns]
        # Use model's FC token IDs (resolved from pretrained_llm config) for both GT and pred
        agent_fc_bos_id = self.agent_fc_bos_id
        agent_fc_eos_id = self.agent_fc_eos_id
        post_fc_res_delay = dataset_batch["post_fc_res_delay"]
        bos_id = self.text_bos_id
        eos_id = self.text_eos_id
        tolerance = 13  # frames tolerance for matching

        B = tokens_text.shape[0]
        T = tokens_text.shape[1]
        T_gt = target_tokens.shape[1]

        for i in range(B):
            # Find GT and predicted fc_bos positions (used for matching tool calls)
            gt_fc_bos_positions = (target_tokens[i, :T_gt] == agent_fc_bos_id).nonzero(as_tuple=True)[0].tolist()
            pred_fc_bos_positions = (tokens_text[i, :T] == agent_fc_bos_id).nonzero(as_tuple=True)[0].tolist()

            # Find predicted fc_eos positions (used to determine where to write post-FC text)
            pred_fc_eos_positions = (tokens_text[i, :T] == agent_fc_eos_id).nonzero(as_tuple=True)[0].tolist()

            logging.info(
                f"[FC force-write] sample {i}: "
                f"gt_fc_bos_positions={gt_fc_bos_positions}, "
                f"pred_fc_bos_positions={pred_fc_bos_positions}, "
                f"pred_fc_eos_positions={pred_fc_eos_positions}"
            )

            if not gt_fc_bos_positions or not pred_fc_bos_positions:
                if not pred_fc_bos_positions and gt_fc_bos_positions:
                    logging.info(f"[FC force-write] sample {i}: model missed all {len(gt_fc_bos_positions)} tool calls (no pred fc_bos)")
                elif not gt_fc_bos_positions and pred_fc_bos_positions:
                    logging.info(f"[FC force-write] sample {i}: no GT tool calls but model predicted {len(pred_fc_bos_positions)} fc_bos")
                continue

            # Match predicted fc_bos -> GT fc_bos (greedy nearest within tolerance)
            used_gt = set()
            for pred_bos_pos in pred_fc_bos_positions:
                best_gt_idx = None
                best_dist = tolerance + 1
                for gt_idx, gt_bos_pos in enumerate(gt_fc_bos_positions):
                    if gt_idx not in used_gt:
                        dist = abs(pred_bos_pos - gt_bos_pos)
                        if dist <= tolerance and dist < best_dist:
                            best_gt_idx = gt_idx
                            best_dist = dist
                if best_gt_idx is None:
                    logging.info(
                        f"[FC force-write] sample {i}: pred fc_bos at {pred_bos_pos} has no GT match "
                        f"within tolerance={tolerance} (false positive)"
                    )
                    continue
                used_gt.add(best_gt_idx)

                # Find the first predicted fc_eos AFTER this pred fc_bos
                pred_eos_pos = None
                for eos_pos in pred_fc_eos_positions:
                    if eos_pos > pred_bos_pos:
                        pred_eos_pos = eos_pos
                        break

                if pred_eos_pos is None:
                    logging.info(
                        f"[FC force-write] sample {i}: pred fc_bos at {pred_bos_pos} matched GT idx={best_gt_idx}, "
                        f"but no pred fc_eos found after it"
                    )
                    continue

                logging.info(
                    f"[FC force-write] sample {i}: matched pred_fc_bos={pred_bos_pos} -> "
                    f"gt_fc_bos={gt_fc_bos_positions[best_gt_idx]} (gt_idx={best_gt_idx}, dist={best_dist}), "
                    f"pred_fc_eos={pred_eos_pos}"
                )

                # Get GT response text for the matched GT turn
                if best_gt_idx >= fc_post_res_tokens.shape[1]:
                    logging.info(f"[FC force-write] sample {i}: gt_idx={best_gt_idx} out of range for fc_post_res_tokens (shape={fc_post_res_tokens.shape})")
                    continue
                length = fc_post_res_lens[i, best_gt_idx].item()
                if length == 0:
                    logging.info(f"[FC force-write] sample {i}: gt_idx={best_gt_idx} has empty post-FC response, skipping")
                    continue

                # Write at predicted_fc_eos_pos + delay
                insert_pos = pred_eos_pos + post_fc_res_delay
                if insert_pos >= T:
                    logging.info(f"[FC force-write] sample {i}: insert_pos={insert_pos} >= T={T}, skipping")
                    continue
                turn_toks = fc_post_res_tokens[i, best_gt_idx, :length]
                full_turn = torch.cat([
                    torch.tensor([bos_id], device=tokens_text.device),
                    turn_toks.to(tokens_text.device),
                    torch.tensor([eos_id], device=tokens_text.device),
                ])
                available = T - insert_pos
                write_len = min(len(full_turn), available)
                tokens_text[i, insert_pos:insert_pos + write_len] = full_turn[:write_len]

                # Decode the written text for logging
                written_text = self.tokenizer.ids_to_text(turn_toks.tolist())
                logging.info(
                    f"[FC force-write] sample {i}: WROTE {write_len} tokens at pos {insert_pos} "
                    f"(pred_fc_eos={pred_eos_pos} + delay={post_fc_res_delay}), "
                    f"text='{written_text}'"
                )

            # Log unmatched GT positions (model missed these tool calls)
            unmatched_gt = [idx for idx in range(len(gt_fc_bos_positions)) if idx not in used_gt]
            if unmatched_gt:
                logging.info(
                    f"[FC force-write] sample {i}: {len(unmatched_gt)} unmatched GT tool calls "
                    f"(missed by model): gt_fc_bos_positions={[gt_fc_bos_positions[idx] for idx in unmatched_gt]}"
                )

        # Re-decode text
        results["text"] = tokens_to_str(
            tokens_text, results["tokens_len"],
            tokenizer=self.tokenizer, pad_id=self.text_pad_id,
            user_bos_id=self.user_bos_id,
            eval_text_turn_taking=self.cfg.get("eval_text_turn_taking", True),
            sil_id=getattr(self, '_sil_id', None),
            agent_fc_bos_id=self.agent_fc_bos_id,
            agent_fc_eos_id=self.agent_fc_eos_id,
        )

    def validation_step(self, batch: dict, batch_idx: int):
        for name, dataset_batch in batch.items():
            if dataset_batch is None:
                continue

            dataset_batch = dataset_batch["audio_data"]

            # For irrelevance datasets, enable early stopping on FC BOS detection
            # TEMPORARILY DISABLED — causes OverflowError in tokens_to_str due to
            # uninitialized tensor values after early stop
            # is_irrelevance = "irrelevance" in name.lower()
            # if is_irrelevance:
            #     self._val_early_stop_on_fc_bos = True
            # else:
            #     self._val_early_stop_on_fc_bos = False
            self._val_early_stop_on_fc_bos = False

            # Debug: log whether FC metadata is present in this validation batch
            has_fc_keys = "agent_fc_eos_id" in dataset_batch and "agent_fc_bos_id" in dataset_batch
            logging.info(
                f"[val_step] dataset={name}, batch_idx={batch_idx}, "
                f"has_fc_keys={has_fc_keys}, "
                f"keys={[k for k in dataset_batch.keys() if 'fc' in k.lower()]}"
            )

            prompt_tokens = dataset_batch.get("prompt_tokens", None)
            prompt_token_lens = dataset_batch.get("prompt_token_lens", None)

            # Choose between online and offline inference based on config
            use_online_inference = self.cfg.get("use_online_inference", False)
            
            if use_online_inference:
                logging.info(f"Using ONLINE inference for validation (window_size={self.cfg.get('online_window_size', 70)})")
                results = self.online_inference(
                    dataset_batch["source_audio"],
                    dataset_batch["source_audio_lens"],
                    prompt_tokens=prompt_tokens,
                    prompt_token_lens=prompt_token_lens,
                )
            else:
                # Build FC prefill data for inference if enabled
                fc_prefill_data = None
                if (self.cfg.get("prefill_post_fc_response", False)
                        and dataset_batch.get("fc_post_res_tokens") is not None
                        and dataset_batch.get("post_fc_res_delay") is not None):
                    fc_prefill_data = {
                        "fc_post_res_tokens": dataset_batch["fc_post_res_tokens"],
                        "fc_post_res_lens": dataset_batch["fc_post_res_lens"],
                        "post_fc_delay": dataset_batch["post_fc_res_delay"],
                    }

                # Teacher-force agent text for multi_turn evaluation
                tf_agent_text = None
                if self.cfg.get("teacher_force_agent_text", False) and dataset_batch.get("target_tokens") is not None:
                    tf_agent_text = dataset_batch["target_tokens"].to(self.device)
                    logging.info(f"[teacher_force] Enabling agent text teacher forcing (target_tokens shape={tf_agent_text.shape})")

                results = self.offline_inference(
                    dataset_batch["source_audio"],
                    dataset_batch["source_audio_lens"],
                    prompt_tokens=prompt_tokens,
                    prompt_token_lens=prompt_token_lens,
                    sample_id=dataset_batch.get("sample_id", None),
                    fc_prefill_data=fc_prefill_data,
                    teacher_force_agent_text=tf_agent_text,
                )

            # FC accuracy metrics BEFORE force-write (measures raw model predictions)
            if "agent_fc_eos_id" in dataset_batch and "agent_fc_bos_id" in dataset_batch and results["tokens_text"] is not None:
                self.fc_acc.update(
                    name=name,
                    target_tokens=dataset_batch["target_tokens"],
                    pred_tokens=results["tokens_text"],
                )
                self.fc_fp.update(
                    name=name,
                    target_tokens=dataset_batch["target_tokens"],
                    pred_tokens=results["tokens_text"],
                )

            # Force-write post-FC response text into inference output for BLEU (modifies tokens_text)
            if dataset_batch.get("include_post_fc_res", False) and dataset_batch.get("fc_post_res_tokens") is not None:
                self._force_write_post_fc_response(results, dataset_batch)

            if self.bleu is not None:
                self.bleu.update(name=name, refs=dataset_batch["target_texts"], hyps=results["text"])

            if self.turn_taking_metrics is not None and "source_tokens" in dataset_batch and results["tokens_text"] is not None:
                self.turn_taking_metrics.update(
                    name=name,
                    source_tokens=dataset_batch["source_tokens"],
                    pred_tokens=results["tokens_text"]
                )

            fake_pred_audio, fake_audio_len = self._generate_fake_audio_from_tokens(results["tokens_text"])

            pred_turns_list = self._split_agent_tokens_into_turns(results["tokens_text"])

            self.results_logger.update(
                name=name,
                refs=dataset_batch["target_texts"],
                hyps=results["text"],
                asr_hyps=None,
                samples_id=dataset_batch['sample_id'],
                pred_audio=fake_pred_audio,
                pred_audio_sr=self.target_sample_rate,
                user_audio=dataset_batch["source_audio"],
                user_audio_sr=self.source_sample_rate,
                src_refs=dataset_batch["source_texts"],
                src_hyps=results["src_text"],
                system_prompt=dataset_batch.get("system_prompt", None),
                tool_call=dataset_batch.get("fc_req_raw_text", None),
                source_turns=dataset_batch.get("source_turn_texts"),
                target_turns=dataset_batch.get("target_turn_texts"),
                pred_turns=pred_turns_list,
            )

            if self.cfg.get("eval_text_turn_taking", False):
                import re
                results["text"] = [re.sub(r"<\|.*?\|>", "", s).strip() for s in results["text"]]

            if self.src_bleu is not None and self.predict_user_text:
                src_text_clean = [s.replace("^", " ").replace("$", " ") for s in results["src_text"]]
                self.src_bleu.update(name=name, refs=dataset_batch["source_texts"], hyps=src_text_clean)
                self.src_wer.update(name=name, refs=dataset_batch["source_texts"], hyps=src_text_clean)
                self.empty_user_text.update(name=name, hyps=results["src_text"])

    def on_test_epoch_start(self) -> None:
        return self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        return self.on_validation_epoch_end(prefix="test")

    def test_step(self, *args, **kwargs):
        return self.validation_step(*args, **kwargs)

    def on_predict_epoch_start(self) -> None:
        return self.on_train_epoch_start()

    def predict_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        batch = batch["audio_data"]

        force_bos_positions = None
        force_bos_num_tokens_after_user_eos = self.cfg.prediction.get("force_bos_num_tokens_after_user_eos", None)
        if force_bos_num_tokens_after_user_eos is not None:
            force_bos_positions = []
            for cur_source_tokens in batch["source_tokens"]:
                tmp = torch.where(cur_source_tokens == self.text_eos_id)[0]
                if len(tmp) > 0:
                    force_bos_positions.append(tmp[0].item() + force_bos_num_tokens_after_user_eos)
                else:
                    force_bos_positions.append(None)

        prompt_tokens = batch.get("prompt_tokens", None)
        prompt_token_lens = batch.get("prompt_token_lens", None)

        prediction = self.offline_inference(
            batch["source_audio"],
            batch["source_audio_lens"],
            decode_audio=self.cfg.prediction.decode_audio,
            input_pad_len=self.cfg.prediction.max_new_seconds * self.cfg.prediction.input_sample_rate,
            force_bos_positions=force_bos_positions,
            prompt_tokens=prompt_tokens,
            prompt_token_lens=prompt_token_lens,
            sample_id=batch.get("sample_id", None),
        )
        prediction["sample_id"] = batch["sample_id"]
        return prediction

    def _get_bos_embedding(self) -> torch.Tensor:
        """Get BOS embedding for AR decoding."""
        text_bos = torch.full((1,), fill_value=self.text_pad_id, device=self.device)
        input_embeds = self.embed_tokens(text_bos)
        return input_embeds

    def _get_asr_bos_embedding(self) -> torch.Tensor:
        """Get ASR BOS embedding for AR decoding."""
        text_bos = torch.full((1,), fill_value=self.text_pad_id, device=self.device)
        input_embeds = self.embed_asr_tokens(text_bos)
        return input_embeds

    def _apply_embedding_transformations(
        self,
        agent_text_embeds: torch.Tensor,
        user_text_embeds: torch.Tensor = None,
    ) -> tuple:
        """
        Apply channel differentiation transformations to embeddings.
        
        This ensures consistency between training and inference by applying:
        - tie_and_roll_embed: Roll ASR embeddings to differentiate from agent text
        - use_channel_embeds: Add learned channel embeddings
        
        Args:
            agent_text_embeds: Agent text embeddings (B, T, D) or (B, 1, D)
            user_text_embeds: User text/ASR embeddings (B, T, D) or (B, 1, D), or None
        
        Returns:
            Tuple of (agent_text_embeds, user_text_embeds) with transformations applied
        """
        # Apply roll for tied embeddings to differentiate from agent text
        if user_text_embeds is not None and self.tie_and_roll_embed:
            user_text_embeds = torch.roll(user_text_embeds, shifts=self.roll_shift, dims=-1)
        
        # Add channel embeddings if enabled
        if self.use_channel_embeds:
            agent_text_embeds, user_text_embeds = self.channel_embed_module(
                agent_text_embeds, user_text_embeds
            )
        
        return agent_text_embeds, user_text_embeds

    def _remove_continuous_agent_bos_id(self, gen_text: torch.Tensor, bos_id: int,
                                        is_asr: bool = False) -> torch.Tensor:
        """Remove continuous appearance of bos_id."""
        if is_asr:
            cleaned_gen_text = gen_text.clone()
            for b in range(cleaned_gen_text.size(0)):
                in_bos = False
                for t in range(cleaned_gen_text.size(1)):
                    token = cleaned_gen_text[b, t]
                    if token == bos_id:
                        if in_bos:
                            cleaned_gen_text[b, t] = self.text_pad_id
                        else:
                            in_bos = True
                    elif token == self.text_pad_id:
                        continue
                    else:
                        in_bos = False
            gen_text = cleaned_gen_text
        return gen_text

    def _remove_last_turn_if_short(self, gen_text: torch.Tensor, bos_id: int, is_asr: bool = False) -> torch.Tensor:
        """If the last turn contains less than 5 non-pad tokens, set the last turn all to pad."""
        if is_asr:
            fixed_gen_text = gen_text.clone()

            for b in range(gen_text.size(0)):
                bos_indices = (gen_text[b] == bos_id).nonzero(as_tuple=True)[0]

                if len(bos_indices) > 0:
                    last_bos_idx = bos_indices[-1].item()
                    last_turn_tokens = gen_text[b, last_bos_idx:]
                    non_pad_count = (last_turn_tokens != self.text_pad_id).sum().item()

                    if non_pad_count < 5:
                        fixed_gen_text[b, last_bos_idx + 1:] = self.text_pad_id
            return fixed_gen_text
        else:
            return gen_text

    def _find_agent_bos(self, gen_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        agent_bos_id = self.text_bos_id
        agent_bos_indices = (gen_text == agent_bos_id).nonzero(as_tuple=True)
        return agent_bos_indices

    def _segment_alternating_user_agent_text(self, gen_text: torch.Tensor, is_asr: bool = False, user_eos_id=None) -> \
    tuple[torch.Tensor, torch.Tensor]:
        """Segment text into alternating user and agent text segments."""
        user_bos_id = self.user_bos_id
        agent_bos_id = self.text_bos_id

        if is_asr:
            gen_text_src = torch.where(gen_text == agent_bos_id, user_eos_id, gen_text)
            gen_text_tgt = gen_text.clone()
            return gen_text_src, gen_text_tgt

        user_mask = torch.zeros_like(gen_text, dtype=torch.bool)
        agent_mask = torch.zeros_like(gen_text, dtype=torch.bool)

        for b in range(gen_text.size(0)):
            user_bos_indices = (gen_text[b] == user_bos_id).nonzero(as_tuple=True)[0]
            agent_bos_indices = (gen_text[b] == agent_bos_id).nonzero(as_tuple=True)[0]

            all_bos_positions = []
            for idx in user_bos_indices:
                all_bos_positions.append((idx.item(), 'user'))
            for idx in agent_bos_indices:
                all_bos_positions.append((idx.item(), 'agent'))

            all_bos_positions.sort(key=lambda x: x[0])

            current_type = None
            segment_start = 0

            for pos, bos_type in all_bos_positions:
                if current_type is not None:
                    if current_type == 'user':
                        user_mask[b, segment_start:pos] = True
                    else:
                        agent_mask[b, segment_start:pos] = True

                current_type = bos_type
                segment_start = pos

            if current_type is not None:
                if current_type == 'user':
                    user_mask[b, segment_start:] = True
                else:
                    agent_mask[b, segment_start:] = True

        gen_text_src = gen_text.clone()
        gen_text_src[~user_mask] = self.text_pad_id

        gen_text_tgt = gen_text.clone()
        gen_text_tgt[~agent_mask] = self.text_pad_id

        return gen_text_src, gen_text_tgt

    def _split_agent_tokens_into_turns(self, tokens_text: torch.Tensor):
        """Split sequence of agent_tokens into turns as detected by text_bos_id and text_eos_id."""
        batch_size, seq_len = tokens_text.shape
        token_duration = 0.08

        turns_list = []

        for b in range(batch_size):
            current_tokens = tokens_text[b].cpu().numpy()

            in_turn = False
            current_turn_start = None
            current_turn_tokens = []
            batch_turns = []

            def _save_current_turn(turn_start, turn_tokens, end_token_idx, is_complete=True):
                if turn_start is None:
                    return

                start_time = turn_start * token_duration
                end_time = (end_token_idx + 1) * token_duration
                duration = end_time - start_time

                if len(turn_tokens) > 0:
                    turn_tokens_filtered = [t for t in turn_tokens if t != self.text_pad_id]
                    text = self.tokenizer.ids_to_text(turn_tokens_filtered)
                else:
                    text = ""

                turn = {
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": duration,
                    "text": text,
                    "token_ids": turn_tokens.copy(),
                    "start_token_idx": turn_start,
                    "end_token_idx": end_token_idx,
                    "num_tokens": len(turn_tokens),
                    "is_complete": is_complete,
                }
                batch_turns.append(turn)

            for t in range(seq_len):
                token_id = current_tokens[t]

                if token_id == self.text_bos_id:
                    if in_turn and current_turn_start is not None:
                        logging.debug(
                            f"Batch {b}: Found BOS at position {t} while already in a turn "
                            f"(started at {current_turn_start}). Saving incomplete turn."
                        )
                        _save_current_turn(current_turn_start, current_turn_tokens, end_token_idx=t - 1,
                                           is_complete=False)

                    in_turn = True
                    current_turn_start = t
                    current_turn_tokens = []

                elif token_id == self.text_eos_id:
                    if in_turn:
                        _save_current_turn(current_turn_start, current_turn_tokens, end_token_idx=t, is_complete=True)

                        current_turn_start = None
                        current_turn_tokens = []
                        in_turn = False

                elif token_id == self.text_pad_id:
                    if in_turn:
                        current_turn_tokens.append(token_id)
                else:
                    if in_turn:
                        current_turn_tokens.append(token_id)

            if in_turn and current_turn_start is not None:
                logging.debug(
                    f"Batch {b}: Sequence ended while in a turn (started at {current_turn_start}). "
                    f"Saving incomplete turn."
                )
                _save_current_turn(current_turn_start, current_turn_tokens, end_token_idx=seq_len - 1,
                                   is_complete=False)

            turns_list.append(batch_turns)

        return turns_list

    def _generate_fake_audio_from_tokens(self, tokens_text: torch.Tensor):
        """Generate fake audio based on text tokens for analysis."""
        batch_size, seq_len = tokens_text.shape
        token_duration = 0.08
        samples_per_token = int(token_duration * self.target_sample_rate)
        audio_len = seq_len * samples_per_token

        sil_id = None
        if self.cfg.get("use_sil_token", False):
            if 'Nemotron' in self.cfg.pretrained_llm:
                sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<SPECIAL_11>')
            elif 'Qwen2.5' in self.cfg.pretrained_llm:
                sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<|object_ref_start|>')

        fake_audio = torch.zeros(batch_size, audio_len, device=tokens_text.device, dtype=torch.float32)
        audio_lengths = torch.full((batch_size,), audio_len, device=tokens_text.device, dtype=torch.long)

        for b in range(batch_size):
            current_tokens = tokens_text[b].cpu().numpy()
            audio_values = torch.zeros(seq_len, device=tokens_text.device, dtype=torch.float32)

            in_speech = False

            for t in range(seq_len):
                token_id = int(current_tokens[t])

                if token_id == self.text_bos_id:
                    in_speech = True
                    audio_values[t] = 1.0
                elif token_id == self.text_eos_id:
                    in_speech = False
                    audio_values[t] = 0.0
                elif sil_id is not None and token_id == sil_id:
                    audio_values[t] = 0.2
                elif token_id == self.text_pad_id:
                    if in_speech:
                        audio_values[t] = 0.5
                    else:
                        audio_values[t] = 0.0
                else:
                    if in_speech:
                        audio_values[t] = 1.0
                    else:
                        audio_values[t] = 0.0

            for t in range(seq_len):
                start_sample = t * samples_per_token
                end_sample = min((t + 1) * samples_per_token, audio_len)
                fake_audio[b, start_sample:end_sample] = audio_values[t]

        return fake_audio, audio_lengths

    def _write_debug_info(self, input_signal: torch.Tensor, source_encoded: torch.Tensor, sample_id=None):
        """Write debug information for input_signal and source_encoded to file."""
        import os
        
        debug_dir = "/lustre/fsw/portfolios/convai/users/kevinhu/debug"
        os.makedirs(debug_dir, exist_ok=True)
        
        # Extract filename from sample_id or use a default
        if sample_id is not None:
            if isinstance(sample_id, (list, tuple)):
                filename_base = str(sample_id[0]) if len(sample_id) > 0 else "unknown"
            else:
                filename_base = str(sample_id)
            # Remove path separators and file extensions
            filename_base = os.path.basename(filename_base).replace('.', '_')
        else:
            filename_base = "unknown"
        
        # Save both tensors to a single .pt file
        # input_signal shape: [B, T] where T is time
        # source_encoded shape: [B, T, H] where T is time, H is hidden dim
        offline_file = os.path.join(debug_dir, f"offline_{filename_base}.pt")
        
        torch.save({
            'input_signal': input_signal.detach().cpu(),
            'source_encoded': source_encoded.detach().cpu()
        }, offline_file)
        
        print(f"Debug info written to {debug_dir}:")
        print(f"  - offline_{filename_base}.pt")
        print(f"    input_signal shape: {input_signal.shape}")
        print(f"    source_encoded shape: {source_encoded.shape}")

    def _init_inference(
            self,
            input_signal: torch.Tensor,
            input_signal_lens: torch.Tensor,
            input_pad_len: int,
            force_bos_positions,
            prompt_tokens: torch.Tensor,
            prompt_token_lens: torch.Tensor,
            sample_id=None,
    ):
        """Initialize inference resources and prepare inputs."""
        sil_id = None
        if 'Nemotron' in self.cfg.pretrained_llm:
            sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<SPECIAL_11>')
        elif 'Qwen2.5' in self.cfg.pretrained_llm:
            sil_id = self.tokenizer.tokenizer._tokenizer.token_to_id('<|object_ref_start|>')

        if self.cfg.get("custom_sample_inference", None):
            device = input_signal.device
            input_signal, sr = torchaudio.load(self.cfg.custom_sample_inference)
            input_signal = input_signal.to(device)[:1, :]
            input_signal = resample(input_signal, sr, self.source_sample_rate)
            input_signal_lens = torch.tensor([input_signal.size(-1)]).to(device)

        if force_bos_positions is not None:
            assert input_signal.shape[0] == len(
                force_bos_positions), "force_bos_positions must have the same length as batch size"

        if input_pad_len > 0:
            input_signal = torch.nn.functional.pad(input_signal, (0, input_pad_len), mode='constant', value=0)
            input_signal_lens = input_signal_lens + input_pad_len

        source_encoded, lengths, asr_emb = self.perception(
            input_signal=input_signal, input_signal_length=input_signal_lens, return_encoder_emb=True, sample_id=sample_id
        )
        
        # Write debug information
        # self._write_debug_info(input_signal, source_encoded, sample_id)
        # import pdb; pdb.set_trace()

        B, T_local, H = source_encoded.shape

        if prompt_tokens is not None and prompt_token_lens is not None:
            prompt_embedded = self.embed_tokens(prompt_tokens)
            B_prompt, max_prompt_len, H_prompt = prompt_embedded.shape

            assert B == B_prompt, f"Batch size mismatch: source={B}, prompt={B_prompt}"
            assert H == H_prompt, f"Hidden size mismatch: source={H}, prompt={H_prompt}"

            new_source_encoded = torch.zeros(B, max_prompt_len + T_local, H,
                                             dtype=source_encoded.dtype, device=source_encoded.device)

            for i, prompt_len in enumerate(prompt_token_lens):
                prompt_len = prompt_len.item()

                if prompt_len > 0:
                    new_source_encoded[i, :prompt_len, :] = prompt_embedded[i, :prompt_len, :]

                src_len = lengths[i].item()
                new_source_encoded[i, prompt_len:prompt_len + src_len, :] = source_encoded[i, :src_len, :]

                lengths[i] = prompt_len + src_len

            source_encoded = new_source_encoded
            T_local = source_encoded.shape[1]

        B, T_local, H = source_encoded.shape

        if self._use_fsdp:
            T_tensor = torch.tensor([T_local], device=source_encoded.device)
            dist.all_reduce(T_tensor, op=dist.ReduceOp.MAX)
            T = int(T_tensor.item())
            if T > T_local:
                last_frame_source = source_encoded[:, T_local - 1: T_local, :]
                pad_source = last_frame_source.repeat(1, T - T_local, 1)
                source_encoded = torch.cat([source_encoded, pad_source], dim=1)
                last_frame_asr = asr_emb[:, T_local - 1: T_local, :]
                pad_asr = last_frame_asr.repeat(1, T - T_local, 1)
                asr_emb = torch.cat([asr_emb, pad_asr], dim=1)
        else:
            T = T_local

        # Store audio embeddings separately for use with fusion module
        audio_embeds = source_encoded.clone()
        
        # Initialize input_embeds - will be populated using fusion
        input_embeds = torch.zeros_like(audio_embeds)

        use_cache = True
        if 'Nemotron' in self.cfg.pretrained_llm:
            cache = None
            use_cache = False
            logging.info("Using no-cache mode for Nemotron (full history each step)")
        else:
            cache = DynamicCache()
            use_cache = True

        gen_text = torch.empty(B, T, device=self.device, dtype=torch.long)
        if self.predict_user_text:
            gen_asr = torch.empty(B, T, device=self.device, dtype=torch.long)
        else:
            gen_asr = None

        if prompt_tokens is not None and prompt_token_lens is not None:
            for i, prompt_len in enumerate(prompt_token_lens):
                prompt_len = prompt_len.item()
                if prompt_len > 0:
                    gen_text[i, :prompt_len] = self.text_pad_id
                    if self.predict_user_text:
                        gen_asr[i, :prompt_len] = self.text_pad_id    

        # Get BOS embeddings
        bos_embed = self._get_bos_embedding()  # (1, D)
        asr_bos_embed = None
        if self.predict_user_text:
            asr_bos_embed = self._get_asr_bos_embedding()  # (1, D)
        
        # Apply tie_and_roll and channel_embeds transformations (skipped for gated fusion)
        bos_embed, asr_bos_embed = self._apply_embedding_transformations(bos_embed, asr_bos_embed)
        
        # Apply fusion at position 0
        input_embeds[:, 0:1] = self.fusion_module(
            agent_text_embeds=bos_embed.unsqueeze(0).expand(B, 1, -1),
            user_audio_embeds=audio_embeds[:, 0:1],
            user_text_embeds=asr_bos_embed.unsqueeze(0).expand(B, 1, -1) if asr_bos_embed is not None else None,
        )

        start_gen_pos = 0
        if prompt_token_lens is not None:
            max_prompt_len = prompt_token_lens.max().item()
            start_gen_pos = max_prompt_len

        is_prompt_position_mask = torch.zeros(B, T, dtype=torch.bool, device=self.device)
        if prompt_token_lens is not None:
            for i, prompt_len in enumerate(prompt_token_lens):
                prompt_len_val = prompt_len.item()
                if prompt_len_val > 0:
                    is_prompt_position_mask[i, :prompt_len_val] = True

        return {
            "sil_id": sil_id,
            "input_signal": input_signal,
            "input_signal_lens": input_signal_lens,
            "asr_emb": asr_emb,
            "audio_embeds": audio_embeds,  # Store audio separately for fusion
            "lengths": lengths,
            "B": B,
            "T": T,
            "T_local": T_local,
            "input_embeds": input_embeds,
            "cache": cache,
            "use_cache": use_cache,
            "gen_text": gen_text,
            "gen_asr": gen_asr,
            "start_gen_pos": start_gen_pos,
            "is_prompt_position_mask": is_prompt_position_mask,
            "sample_id": sample_id,
        }

    def _step_zero(self, inference_state):
        """Perform inference for the first step (position 0)."""
        ans = self(
            inference_state["input_embeds"][:, :1],
            cache=inference_state["cache"],
            input_audio_tokens=None,
            seq_mask=None,
            target_text_tokens=None,
        )

        if inference_state["start_gen_pos"] > 0:
            pass
        else:
            inference_state["gen_text"][:, 0] = ans["text_logits"][:, -1].argmax(dim=-1)
            if self.predict_user_text:
                inference_state["gen_asr"][:, 0] = ans["asr_logits"][:, -1].argmax(dim=-1)

        return ans, inference_state

    def _maybe_apply_forced_turn_taking(self, t, inference_state, is_prompt_position):
        """Apply forced turn-taking rules based on ASR channel tokens."""
        if not self.cfg.get("force_turn_taking", False):
            return
        
        threshold = self.cfg.get("force_turn_taking_threshold", 40)
        pad_window_steps = self.cfg.get("force_turn_taking_pad_window", 25)
        
        for batch_idx in range(inference_state["B"]):
            if is_prompt_position[batch_idx]:
                continue
            
            lookback_start = max(0, t - threshold)
            agent_text_window = inference_state["gen_text"][batch_idx, lookback_start:t]
            current_asr_token = inference_state["gen_asr"][batch_idx, t]
            
            # ASR EOS or ~1 sec of pad tokens → insert agent BOS if not present in window
            # Skip if we don't have enough tokens at the beginning
            if t < pad_window_steps:
                continue
            
            pad_lookback_start = t - pad_window_steps
            asr_recent_tokens = inference_state["gen_asr"][batch_idx, pad_lookback_start:t]
            has_pad_window = (asr_recent_tokens == self.text_pad_id).all() if len(asr_recent_tokens) > 0 else False
            
            # Require that the pad window starts after a non-pad token
            if has_pad_window and pad_lookback_start > 0:
                token_before_window = inference_state["gen_asr"][batch_idx, pad_lookback_start - 1]
                has_pad_window = (token_before_window != self.text_pad_id) and (token_before_window != self.user_bos_id)
            elif has_pad_window and pad_lookback_start == 0:
                # If the pad window starts at position 0, it doesn't meet the requirement
                has_pad_window = False
            
            if has_pad_window:
                if not (agent_text_window == self.text_bos_id).any():
                    inference_state["gen_text"][batch_idx, t] = self.text_bos_id
            
            # ASR BOS → insert agent EOS if not present in window
            elif current_asr_token == self.user_bos_id:
                if not (agent_text_window == self.text_eos_id).any():
                    inference_state["gen_text"][batch_idx, t] = self.text_eos_id

    def _step_inference(self, t, inference_state, ans, force_bos_positions):
        """Perform inference for one step t in the autoregressive loop."""
        B = inference_state["B"]
        
        # Get agent text embedding for the previous token
        agent_text_emb = self.embed_tokens(inference_state["gen_text"][:, t - 1]).unsqueeze(1)  # (B, 1, D)
        
        # Handle force_bos_positions (override agent embedding if needed)
        if force_bos_positions is not None:
            for batch_idx in range(B):
                if force_bos_positions[batch_idx] == t and not (inference_state["gen_text"][batch_idx, :t] == self.text_bos_id).any():
                    agent_text_emb[batch_idx] = self.embed_tokens(
                        torch.full((1,), fill_value=self.text_bos_id, device=self.device))
        
        # Get user text (ASR) embedding for the previous token
        user_text_emb = None
        if self.predict_user_text:
            user_text_emb = self.embed_asr_tokens(inference_state["gen_asr"][:, t - 1]).unsqueeze(1)  # (B, 1, D)
        
        # Apply tie_and_roll and channel_embeds transformations (skipped for gated fusion)
        agent_text_emb, user_text_emb = self._apply_embedding_transformations(agent_text_emb, user_text_emb)
        
        # Get user audio embedding for current position
        user_audio_emb = inference_state["audio_embeds"][:, t:t+1]  # (B, 1, D)
        
        # Apply fusion
        fused_emb = self.fusion_module(
            agent_text_embeds=agent_text_emb,
            user_audio_embeds=user_audio_emb,
            user_text_embeds=user_text_emb,
        )
        
        inference_state["input_embeds"][:, t:t+1] = fused_emb

        is_prompt_position = inference_state["is_prompt_position_mask"][:, t]

        if inference_state["use_cache"]:
            ans = self(
                inference_state["input_embeds"][:, t: t + 1],
                cache=ans["cache"],
                input_audio_tokens=None,
                seq_mask=None,
                target_text_tokens=None,
            )
            if not is_prompt_position.all():
                generated_tokens = ans["text_logits"][:, -1].argmax(dim=-1)
                inference_state["gen_text"][:, t] = torch.where(is_prompt_position, inference_state["gen_text"][:, t], generated_tokens)
        else:
            ans = self(
                inference_state["input_embeds"][:, :t + 1],
                cache=None,
                input_audio_tokens=None,
                seq_mask=None,
                target_text_tokens=None,
            )
            if not is_prompt_position.all():
                generated_tokens = ans["text_logits"][:, -1].argmax(dim=-1)
                inference_state["gen_text"][:, t] = torch.where(is_prompt_position, inference_state["gen_text"][:, t], generated_tokens)

        # Log when model predicts fc_bos or fc_eos, and force fc_eos if missing
        gen_at_t = inference_state["gen_text"][:, t]
        fc_eos_timeout = round(1.0 / 0.08)  # 1 sec = 13 frames
        if "pending_fc_bos" not in inference_state:
            inference_state["pending_fc_bos"] = {}  # batch_idx -> fc_bos step
        for batch_idx in range(inference_state["B"]):
            tok = gen_at_t[batch_idx].item()
            if tok == self.agent_fc_bos_id:
                logging.info(f"[FC infer] sample {batch_idx}: predicted fc_bos at step {t}")
                inference_state["pending_fc_bos"][batch_idx] = t
            elif tok == self.agent_fc_eos_id:
                logging.info(f"[FC infer] sample {batch_idx}: predicted fc_eos at step {t}")
                inference_state["pending_fc_bos"].pop(batch_idx, None)
            elif batch_idx in inference_state["pending_fc_bos"]:
                fc_bos_step = inference_state["pending_fc_bos"][batch_idx]
                if t >= fc_bos_step + fc_eos_timeout:
                    # Force fc_eos since model didn't produce one within timeout
                    inference_state["gen_text"][batch_idx, t] = self.agent_fc_eos_id
                    logging.info(
                        f"[FC infer] sample {batch_idx}: forced fc_eos at step {t} "
                        f"(fc_bos was at {fc_bos_step}, timeout={fc_eos_timeout} frames)"
                    )
                    inference_state["pending_fc_bos"].pop(batch_idx, None)

        if self.predict_user_text:
            if not is_prompt_position.all():
                generated_asr = ans["asr_logits"][:, -1].argmax(dim=-1)
                inference_state["gen_asr"][:, t] = torch.where(is_prompt_position, inference_state["gen_asr"][:, t], generated_asr)
                self._maybe_apply_forced_turn_taking(t, inference_state, is_prompt_position)

        return ans

    def _post_inference(self, inference_state, prompt_token_lens):
        """Post-process inference results and prepare output."""
        gen_text = inference_state["gen_text"]
        gen_asr = inference_state["gen_asr"]
        lengths = inference_state["lengths"]
        T_local = inference_state["T_local"]
        T = inference_state["T"]
        B = inference_state["B"]

        if self._use_fsdp and T > T_local:
            gen_text = gen_text[:, :T_local]
            if self.predict_user_text:
                gen_asr = gen_asr[:, :T_local]

        if self.predict_user_text:
            gen_text_src = gen_asr
        else:
            gen_text_src = None

        if prompt_token_lens is not None:
            max_prompt_len = prompt_token_lens.max().item()
            if max_prompt_len > 0:
                current_T = gen_text.shape[1]
                gen_text_trimmed = torch.zeros(B, current_T - max_prompt_len, device=self.device, dtype=torch.long)
                if self.predict_user_text:
                    gen_asr_trimmed = torch.zeros(B, current_T - max_prompt_len, device=self.device, dtype=torch.long)
                lengths_trimmed = lengths.clone()

                for i, prompt_len in enumerate(prompt_token_lens):
                    prompt_len_val = prompt_len.item()
                    actual_len = lengths[i].item() - prompt_len_val
                    if actual_len > 0:
                        gen_text_trimmed[i, :actual_len] = gen_text[i, prompt_len_val:prompt_len_val + actual_len]
                        if self.predict_user_text:
                            gen_asr_trimmed[i, :actual_len] = gen_asr[i, prompt_len_val:prompt_len_val + actual_len]
                    lengths_trimmed[i] = actual_len

                gen_text = gen_text_trimmed
                if self.predict_user_text:
                    gen_asr = gen_asr_trimmed
                    gen_text_src = gen_asr
                lengths = lengths_trimmed

        # Compute src_text AFTER prompt trimming so timestamps are correct
        if gen_text_src is not None:
            src_text_cleaned = tokens_to_str(gen_text_src, lengths, tokenizer=self.tokenizer, pad_id=self.text_pad_id, user_bos_id=self.user_bos_id, eval_text_turn_taking=self.cfg.get("eval_text_turn_taking", True), sil_id=inference_state["sil_id"], agent_fc_bos_id=self.agent_fc_bos_id, agent_fc_eos_id=self.agent_fc_eos_id)
        else:
            src_text_cleaned = None

        ans = {
            "text": tokens_to_str(gen_text, lengths, tokenizer=self.tokenizer, pad_id=self.text_pad_id, user_bos_id=self.user_bos_id, eval_text_turn_taking=self.cfg.get("eval_text_turn_taking", True), sil_id=inference_state["sil_id"], agent_fc_bos_id=self.agent_fc_bos_id, agent_fc_eos_id=self.agent_fc_eos_id),
            "src_text": src_text_cleaned,
            "tokens_text_src": gen_text_src,
            "tokens_text": gen_text,
            "tokens_audio": None,
            "tokens_len": lengths,
            "source_audio": inference_state["input_signal"],
            "source_audio_len": inference_state["input_signal_lens"],
        }

        return ans

    def _maybe_inject_fc_prefill(self, t, inference_state):
        """Check if fc_eos was just generated and inject prefill tokens into gen_text.

        When the model generates agent_fc_eos at step t, this writes the prefill
        sequence into gen_text at future positions (t + post_fc_delay):

            <PREFILL_START>, text_tokens..., <PREFILL_END>

        Those positions are marked as prompt positions so the generation loop
        feeds them back as-is instead of overwriting with model predictions.
        Also zeros out audio_embeds and pads gen_asr at those positions since
        no user speech occurs during this interval.
        """
        fc_prefill_data = inference_state.get("fc_prefill_data")
        if fc_prefill_data is None:
            return

        fc_post_res_tokens = fc_prefill_data["fc_post_res_tokens"]
        fc_post_res_lens = fc_prefill_data["fc_post_res_lens"]
        post_fc_delay = fc_prefill_data["post_fc_delay"]
        fc_eos_counts = fc_prefill_data["fc_eos_counts"]  # [B] tracks which fc_eos we're on per sample

        B = inference_state["B"]
        T = inference_state["T"]
        gen_text = inference_state["gen_text"]

        for batch_idx in range(B):
            if gen_text[batch_idx, t] != self.agent_fc_eos_id:
                continue

            # Find the next non-empty post-FC response (skip empty turns
            # from chained tool calls where only the last gets fc_eos)
            next_turn = fc_eos_counts[batch_idx].item()
            num_turns = fc_post_res_lens.shape[1] if fc_post_res_lens.dim() > 1 else 0
            length = 0
            turn_idx = next_turn
            while turn_idx < num_turns:
                length = fc_post_res_lens[batch_idx, turn_idx].item()
                if length > 0:
                    break
                turn_idx += 1
            fc_eos_counts[batch_idx] = turn_idx + 1

            if length == 0 or turn_idx >= num_turns:
                continue

            text_toks = fc_post_res_tokens[batch_idx, turn_idx, :length].to(gen_text.device)

            # Build: [PREFILL_START, text..., PREFILL_END]
            prefill_seq = torch.cat([
                torch.tensor([self.prefill_start_id], device=gen_text.device, dtype=torch.long),
                text_toks,
                torch.tensor([self.prefill_end_id], device=gen_text.device, dtype=torch.long),
            ])

            insert_pos = t + post_fc_delay
            if insert_pos >= T:
                logging.warning(
                    f"[FC prefill infer] sample {batch_idx}, turn {turn_idx}: "
                    f"insert_pos={insert_pos} >= T={T}, skipping"
                )
                continue

            available = T - insert_pos
            write_len = min(len(prefill_seq), available)
            gen_text[batch_idx, insert_pos:insert_pos + write_len] = prefill_seq[:write_len]

            # Mark these positions as prompt so they are not overwritten by generation
            inference_state["is_prompt_position_mask"][batch_idx, insert_pos:insert_pos + write_len] = True

            # Zero out audio embeddings at prefill positions (no user speech)
            end_pos = insert_pos + write_len
            if "audio_embeds" in inference_state:
                ae_end = min(end_pos, inference_state["audio_embeds"].shape[1])
                ae_start = min(insert_pos, ae_end)
                if ae_start < ae_end:
                    inference_state["audio_embeds"][batch_idx, ae_start:ae_end] = 0.0

            # Pad ASR tokens at prefill positions (no user text)
            if inference_state.get("gen_asr") is not None:
                asr_end = min(end_pos, inference_state["gen_asr"].shape[1])
                asr_start = min(insert_pos, asr_end)
                if asr_start < asr_end:
                    inference_state["gen_asr"][batch_idx, asr_start:asr_end] = self.text_pad_id

            logging.info(
                f"[FC prefill infer] sample {batch_idx}, turn {turn_idx}: "
                f"injected {write_len} prefill tokens at pos {insert_pos} "
                f"(fc_eos={t} + delay={post_fc_delay}), text_len={length}"
            )

    @torch.no_grad()
    def offline_inference(
            self,
            input_signal: torch.Tensor,
            input_signal_lens: torch.Tensor,
            decode_audio: bool = True,
            input_pad_len: int = 0,
            force_bos_positions=None,
            prompt_tokens: torch.Tensor = None,
            prompt_token_lens: torch.Tensor = None,
            sample_id=None,
            fc_prefill_data: dict = None,
            teacher_force_agent_text: torch.Tensor = None,
    ) -> dict[str, torch.Tensor]:
        """
        Autoregressive prediction (text only).

        Args:
            teacher_force_agent_text: Optional [B, T] tensor of GT agent text tokens.
                When provided, at each step t, if the GT token is not pad_id,
                the model's predicted token is overridden with the GT token.
                This is used for multi_turn VAB evaluation where intermediate
                agent turns need to be teacher-forced while FC detection is free.
        """
        inference_state = self._init_inference(
            input_signal, input_signal_lens, input_pad_len,
            force_bos_positions, prompt_tokens, prompt_token_lens, sample_id
        )

        # Attach FC prefill data to inference_state if provided
        if fc_prefill_data is not None:
            fc_prefill_data["fc_eos_counts"] = torch.zeros(
                inference_state["B"], dtype=torch.long, device=self.device
            )
            inference_state["fc_prefill_data"] = fc_prefill_data

        # Teacher forcing: pre-load GT agent text tokens into gen_text
        # so the model never predicts at agent turn positions.
        # The mask covers ENTIRE agent turns (BOS to EOS inclusive), not just
        # non-pad tokens.  This prevents the model from predicting FC BOS at
        # trailing-pad positions within an agent turn.
        #
        # IMPORTANT: target_tokens positions are relative to the audio (no prompt
        # prefix), but gen_text includes the prompt prefix.  We must offset the
        # mask and the pre-loaded tokens by the prompt length so they land at the
        # correct generation positions.
        tf_mask = None
        tf_offset = 0  # prompt offset into gen_text
        if teacher_force_agent_text is not None:
            B = inference_state["B"]
            T_gen = inference_state["gen_text"].shape[1]
            T_tf = teacher_force_agent_text.shape[1]

            # Compute prompt offset: target_tokens are aligned to audio frames,
            # but gen_text[:, :prompt_len] is occupied by the prompt prefix.
            if prompt_token_lens is not None:
                tf_offset = prompt_token_lens.max().item()

            T_min = min(T_gen - tf_offset, T_tf)

            # Build mask covering entire agent turn spans (text_bos → text_eos)
            # in gen_text coordinates (i.e. already offset by prompt length).
            # FC turns (agent_fc_bos) are deliberately excluded so FC detection
            # remains free.
            tf_mask = torch.zeros(B, T_gen, dtype=torch.bool, device=self.device)
            for b in range(B):
                in_turn = False
                for t_idx in range(T_min):
                    tok = teacher_force_agent_text[b, t_idx].item()
                    if tok == self.text_bos_id:
                        in_turn = True
                    if in_turn:
                        tf_mask[b, tf_offset + t_idx] = True
                    if tok == self.text_eos_id and in_turn:
                        in_turn = False

            # Pre-load GT tokens into gen_text at offset agent turn positions
            for b in range(B):
                for t_idx in range(T_min):
                    if tf_mask[b, tf_offset + t_idx]:
                        inference_state["gen_text"][b, tf_offset + t_idx] = teacher_force_agent_text[b, t_idx]

            # Log decoded teacher-forced agent text per sample
            for b in range(B):
                turn_positions = tf_mask[b].nonzero(as_tuple=True)[0]
                if len(turn_positions) > 0:
                    forced_ids = [inference_state["gen_text"][b, pos].item() for pos in turn_positions]
                    non_special = [tid for tid in forced_ids if tid != self.text_bos_id and tid != self.text_eos_id and tid != self.text_pad_id]
                    decoded_text = self.tokenizer.ids_to_text(non_special)
                    logging.info(
                        f"[teacher_force] sample {b}: forcing {len(turn_positions)} frames "
                        f"(gen_text spans: {turn_positions[0].item()}–{turn_positions[-1].item()}, "
                        f"prompt_offset={tf_offset}), "
                        f"text='{decoded_text}'"
                    )

            logging.info(
                f"[teacher_force] Pre-loaded {tf_mask.sum().item()} forced frames into gen_text "
                f"(T_gen={T_gen}, T_tf={T_tf}, prompt_offset={tf_offset})"
            )

        ans, inference_state = self._step_zero(inference_state)

        for t in range(1, inference_state["T"]):
            ans = self._step_inference(t, inference_state, ans, force_bos_positions)
            if fc_prefill_data is not None:
                self._maybe_inject_fc_prefill(t, inference_state)

            # Re-enforce teacher forcing after each step (in case _step_inference overwrote).
            # tf_mask is in gen_text coordinates; teacher_force_agent_text is in
            # target_tokens coordinates (offset by tf_offset).
            if tf_mask is not None and t < tf_mask.shape[1] and tf_mask[:, t].any():
                tf_t = t - tf_offset  # map gen_text position back to target_tokens position
                if 0 <= tf_t < teacher_force_agent_text.shape[1]:
                    inference_state["gen_text"][:, t] = torch.where(
                        tf_mask[:, t], teacher_force_agent_text[:, tf_t], inference_state["gen_text"][:, t]
                    )

            # Early stop for irrelevance validation: once FC BOS is detected for all samples,
            # no need to continue decoding — we already know it's a false positive.
            if getattr(self, "_val_early_stop_on_fc_bos", False):
                gen_at_t = inference_state["gen_text"][:, :t+1]
                all_fc_detected = all(
                    (gen_at_t[b] == self.agent_fc_bos_id).any().item()
                    for b in range(inference_state["B"])
                )
                if all_fc_detected:
                    logging.info(
                        f"[val_early_stop] All {inference_state['B']} samples have FC BOS detected by step {t}, "
                        f"stopping early (saved {inference_state['T'] - t - 1} steps)"
                    )
                    break

        return self._post_inference(inference_state, prompt_token_lens)

    def _extract_online_audio_window(
            self,
            input_signal: torch.Tensor,
            input_signal_lens: torch.Tensor,
            audio_frame_idx: int,
            window_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract audio window for online inference at given frame index.
        
        Window: [max(0, audio_frame_idx - window_size + 1) : audio_frame_idx + 1]
        
        Args:
            input_signal: Full audio signal (B, audio_len)
            input_signal_lens: Lengths of each audio in batch (B,)
            audio_frame_idx: Current frame index
            window_size: Window size in frames
            
        Returns:
            audio_window: (B, window_size * samples_per_frame)
            audio_window_lens: (B,)
        """
        B = input_signal.shape[0]
        frame_length = 0.08  # 80ms per frame
        samples_per_frame = int(frame_length * self.source_sample_rate)
        
        # Calculate window boundaries in frames
        window_start_frame = max(0, audio_frame_idx - window_size + 1)
        window_end_frame = audio_frame_idx + 1
        
        # Convert to sample indices
        window_start_sample = window_start_frame * samples_per_frame
        window_end_sample = window_end_frame * samples_per_frame
        
        # Prepare output tensors
        audio_window = torch.zeros(B, window_size * samples_per_frame, 
                                   device=input_signal.device, dtype=input_signal.dtype)
        audio_window_lens = torch.zeros(B, dtype=torch.long, device=input_signal.device)
        
        # Extract window for each batch item
        for i in range(B):
            actual_end = min(window_end_sample, input_signal_lens[i].item())
            actual_start = min(window_start_sample, actual_end)
            actual_len = actual_end - actual_start
            
            if actual_len > 0:
                audio_window[i, :actual_len] = input_signal[i, actual_start:actual_end]
                audio_window_lens[i] = actual_len
        
        # Only return the valid portion of audio_window (up to max audio_window_lens)
        max_len = audio_window_lens.max().item()
        audio_window = audio_window[:, :max_len]
        
        return audio_window, audio_window_lens

    @torch.no_grad()
    def online_inference(
            self,
            input_signal: torch.Tensor,
            input_signal_lens: torch.Tensor,
            decode_audio: bool = True,
            input_pad_len: int = 0,
            force_bos_positions=None,
            prompt_tokens: torch.Tensor = None,
            prompt_token_lens: torch.Tensor = None,
    ) -> dict[str, torch.Tensor]:
        """
        Online inference simulating real-time microphone input with sliding window.
        
        For each time step t:
        - Extract audio window: [max(0, t-window_size+1) : t+1] frames
        - Pass window through encoder (causal: cannot see frames beyond t)
        - Use only the LAST frame's embedding for LLM prediction
        - Stride is always 1 frame
        
        This function maximally reuses existing helper functions:
        - _init_inference: initialize all states (prompts, cache, buffers)
        - _step_zero: process first step
        - _step_inference: process subsequent steps
        - _post_inference: post-process results
        
        The key trick is dynamically updating inference_state["input_embeds"] 
        and inference_state["asr_emb"] at each step with the last frame from 
        the sliding window.
        
        Args:
            Same as offline_inference
            
        Returns:
            Same format as offline_inference
        """
        # Get window size from config (default 70 frames = 5.6 seconds)
        window_size = self.cfg.get("online_window_size", 70)
        
        # Step 1: Initialize inference state using existing function
        # This handles prompts, cache setup, buffer allocation, etc.
        inference_state = self._init_inference(
            input_signal, input_signal_lens, input_pad_len,
            force_bos_positions, prompt_tokens, prompt_token_lens
        )
        # Reset 'input_embeds' to zeros to ensure it starts fresh in online mode
        if "input_embeds" in inference_state:
            inference_state["input_embeds"] = torch.zeros_like(inference_state["input_embeds"])
        
        # Get start position (accounts for prompts if present)
        start_gen_pos = inference_state["start_gen_pos"]
        
        # Step 2: Process first step (t=0)
        if start_gen_pos > 0:
            # We have prompts: use standard _step_zero
            ans = self._step_zero(inference_state)
        else:
            # No prompts: extract first audio window and encode
            audio_window, audio_window_lens = self._extract_online_audio_window(
                input_signal, input_signal_lens, 0, window_size
            )
            
            # Encode window (causal: only sees frames [0:1])
            source_encoded_window, _, asr_emb_window = self.perception(
                input_signal=audio_window,
                input_signal_length=audio_window_lens,
                return_encoder_emb=True,
            )
            
            # Update inference_state with LAST frame's embedding
            inference_state["input_embeds"][:, :1, :] = source_encoded_window[:, -1:, :] * self.cfg.get("duplex_user_channel_weight", 1.0)
            
            # Now call standard _step_zero
            ans = self._step_zero(inference_state)
        
        # Step 3: Main autoregressive loop (causal mode)
        for t in range(1, inference_state["T"]):
            audio_frame_idx = t - start_gen_pos
            
            if audio_frame_idx < 0:
                # Still in prompt region: use standard inference
                ans = self._step_inference(t, inference_state, ans, force_bos_positions)
            else:
                # In audio region: extract window, encode, update state
                audio_window, audio_window_lens = self._extract_online_audio_window(
                    input_signal, input_signal_lens, audio_frame_idx, window_size
                )
                
                # Encode window (causal: only sees frames [max(0,t-69):t+1])
                source_encoded_window, _, asr_emb_window = self.perception(
                    input_signal=audio_window,
                    input_signal_length=audio_window_lens,
                    return_encoder_emb=True,
                )
                
                # Update inference_state with LAST frame's embedding
                inference_state["input_embeds"][:, t:t+1, :] = source_encoded_window[:, -1:, :] * self.cfg.get("duplex_user_channel_weight", 1.0)
                
                # Call standard _step_inference
                ans = self._step_inference(t, inference_state, ans, force_bos_positions)
        
        # Step 4: Post-process using existing function
        return self._post_inference(inference_state, prompt_token_lens)

    def backward(self, *args, **kwargs):
        with loss_parallel():
            super().backward(*args, **kwargs)

    def configure_optimizers(self):
        return configure_optimizers(self)

    @property
    def oomptimizer_schema(self) -> dict:
        """
        Return a typing schema for optimal batch size calibration.
        """
        return {
            "cls": dict,
            "inputs": [
                {"name": "source_audio", "type": NeuralType(("B", "T"), AudioSignal()), "seq_length": "input"},
                {"name": "source_audio_lens", "type": NeuralType(("B",), LengthsType()), "seq_length": "input"},
                {"name": "target_audio", "type": NeuralType(("B", "T"), AudioSignal()), "seq_length": "input"},
                {"name": "target_audio_lens", "type": NeuralType(("B",), LengthsType()), "seq_length": "input"},
                {
                    "name": "target_tokens",
                    "type": NeuralType(("B", "T"), LabelsType()),
                    "seq_length": "output",
                    "vocab_size": self.tokenizer.vocab_size,
                },
            ],
        }

    def configure_model(self) -> None:
        device_mesh = self.device_mesh
        if device_mesh is None:
            return

        llm = self.llm
        if isinstance(llm, PeftModel):
            llm = llm.base_model.model

        if (tp_mesh := device_mesh["tensor_parallel"]).size() > 1:
            self._use_tp = True

            plan = {
                "layers.0": PrepareModuleInput(
                    input_layouts=(Replicate(),),
                    desired_input_layouts=(Shard(1),),
                    use_local_output=True,
                ),
                "norm": SequenceParallel(),
            }
            parallelize_module(llm, tp_mesh, plan)

            for transformer_block in llm.layers:
                plan = {
                    "input_layernorm": SequenceParallel(),
                    "self_attn.q_proj": ColwiseParallel(),
                    "self_attn.k_proj": ColwiseParallel(),
                    "self_attn.v_proj": ColwiseParallel(),
                    "self_attn.o_proj": RowwiseParallel(output_layouts=Shard(1)),
                    "post_attention_layernorm": SequenceParallel(),
                    "mlp": PrepareModuleInput(
                        input_layouts=(Shard(1),),
                        desired_input_layouts=(Replicate(),),
                    ),
                    "mlp.gate_proj": ColwiseParallel(),
                    "mlp.up_proj": ColwiseParallel(),
                    "mlp.down_proj": RowwiseParallel(output_layouts=Shard(1)),
                }

                attn_layer = transformer_block.self_attn

                try:
                    config = self.llm.config

                    num_attention_heads = getattr(config, 'num_attention_heads', None)
                    num_key_value_heads = getattr(config, 'num_key_value_heads', None)
                    hidden_size = getattr(config, 'hidden_size', None)

                    if all([num_attention_heads, num_key_value_heads, hidden_size]):
                        for attr_name, val in [("num_attention_heads", num_attention_heads),
                                               ("num_key_value_heads", num_key_value_heads),
                                               ("hidden_size", hidden_size)]:
                            if val % tp_mesh.size() != 0:
                                logging.warning(
                                    f"config.{attr_name}={val} is not divisible by {tp_mesh.size()=}: "
                                    f"set a different tensor parallelism size to avoid errors."
                                )

                        if hasattr(attn_layer, 'num_heads'):
                            attn_layer.num_heads = num_attention_heads // tp_mesh.size()
                        elif hasattr(attn_layer, 'num_attention_heads'):
                            attn_layer.num_attention_heads = num_attention_heads // tp_mesh.size()

                        if hasattr(attn_layer, 'num_key_value_heads'):
                            attn_layer.num_key_value_heads = num_key_value_heads // tp_mesh.size()

                        if hasattr(attn_layer, 'hidden_size'):
                            attn_layer.hidden_size = hidden_size // tp_mesh.size()

                        logging.info(f"Configured tensor parallel for attention: "
                                     f"heads={num_attention_heads // tp_mesh.size()}, "
                                     f"kv_heads={num_key_value_heads // tp_mesh.size()}, "
                                     f"hidden_size={hidden_size // tp_mesh.size()}")
                    else:
                        raise AttributeError("Required config attributes not found")

                except Exception as e:
                    logging.warning(f"Failed to configure tensor parallel using config: {e}")
                    logging.warning("Falling back to attention layer attributes...")

                    try:
                        for attr in ("num_heads", "num_key_value_heads", "hidden_size"):
                            if hasattr(attn_layer, attr):
                                val = getattr(attn_layer, attr)
                                if val % tp_mesh.size() != 0:
                                    logging.warning(
                                        f"attn_layer.{attr}={val} is not divisible by {tp_mesh.size()=}: "
                                        f"set a different tensor parallelism size to avoid errors."
                                )
                                setattr(attn_layer, attr, val // tp_mesh.size())
                    except Exception as fallback_e:
                        logging.warning(f"Both config and fallback methods failed: {fallback_e}")
                        logging.warning("Skipping tensor parallel configuration for this attention layer")

            for m in (self.lm_head,):
                parallelize_module(
                    m,
                    tp_mesh,
                    ColwiseParallel(
                        input_layouts=Shard(1),
                        output_layouts=Shard(-1),
                        use_local_output=False,
                    ),
                )

        if (dp_mesh := device_mesh["data_parallel"]).size() > 1:
            assert dp_mesh.ndim == 1
            self._use_fsdp = True

            fsdp_config = {"mesh": dp_mesh}

            for idx, layer in enumerate(llm.layers):
                llm.layers[idx] = fully_shard(layer, **fsdp_config)
            self.embed_tokens = fully_shard(self.embed_tokens, **fsdp_config)
            self.llm = fully_shard(self.llm, **fsdp_config)
            self.lm_head = fully_shard(self.lm_head, **fsdp_config)
            self.perception = fully_shard(self.perception, **fsdp_config)
            if self.predict_user_text:
                self.asr_head = fully_shard(self.asr_head, **fsdp_config)
                # Skip sharding embed_asr_tokens if tied to embed_tokens (already sharded)
                if not self.tie_and_roll_embed:
                    self.embed_asr_tokens = fully_shard(self.embed_asr_tokens, **fsdp_config)
            
            # Shard channel embeddings module - computation happens inside forward() for FSDP compatibility
            if self.use_channel_embeds:
                self.channel_embed_module = fully_shard(self.channel_embed_module, **fsdp_config)
            
            # Shard fusion module (if it has learnable parameters)
            if hasattr(self.fusion_module, 'parameters') and any(p.requires_grad for p in self.fusion_module.parameters()):
                self.fusion_module = fully_shard(self.fusion_module, **fsdp_config)

    def load_state_dict(self, state_dict, strict: bool = True):
        try:
            return super().load_state_dict(state_dict, strict=strict)
        except RuntimeError as e:
            logging.info(f"Error loading model state_dict !! Retrying with partial initialization!")
            model_dict = set_model_dict_for_partial_init(state_dict, self.state_dict())
            return super().load_state_dict(model_dict, strict=False)
