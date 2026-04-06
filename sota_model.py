# # import torch
# # import torch.nn as nn
# # from transformers import Wav2Vec2Model

# # class Wav2Vec2MispronunciationDetector(nn.Module):
# #     def __init__(self, config):
# #         super().__init__()
# #         self.config = config
        
# #         # 1. Download the Pre-Trained Brain (Wav2Vec 2.0 Base)
# #         print("Downloading Wav2Vec 2.0 weights...")
# #         self.wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base",use_safetensors=True)
        
# #         # 2. FREEZE the convolutional feature extractor to save your RTX 3050's memory!
# #         #self.wav2vec2.freeze_feature_encoder()
        
# #         # Wav2Vec2 outputs a 768-dimensional hidden state
# #         hidden_size = 768 
        
# #         # 3. Your Custom CTC Heads (No Conformer needed!)
# #         self.ctc_head = nn.Linear(hidden_size, config.NUM_LABELS+1)
# #         self.mis_ctc_head = nn.Linear(hidden_size, config.MIS_NUM_CLASS)

# #     def forward(self, raw_audio, audio_lengths):
# #         """
# #         raw_audio: [Batch, Time] (Raw 1D audio waveforms, NOT FBanks!)
# #         """
# #         # Create an attention mask (1 for real audio, 0 for padded silence)
# #         attention_mask = torch.arange(raw_audio.size(1), device=raw_audio.device)[None, :] < audio_lengths[:, None]
# #         attention_mask = attention_mask.long()

# #         # Pass raw audio through Wav2Vec 2.0
# #         outputs = self.wav2vec2(
# #             raw_audio, 
# #             attention_mask=attention_mask
# #         )
        
# #         # Extract the deep acoustic embeddings
# #         hidden_states = outputs.last_hidden_state 
        
# #         # Pass the embeddings through your scoring heads
# #         ctc_logits = self.ctc_head(hidden_states)
# #         mis_ctc_logits = self.mis_ctc_head(hidden_states)
        
       
# #         # Wav2Vec2 downsamples the timeline by a factor of ~320
# #         sub_lengths = audio_lengths // 320 
        
# #         # FIX: Clamp the lengths so they never exceed the actual tensor size
# #         sub_lengths = torch.clamp(sub_lengths, max=hidden_states.size(1))
        
       
# #         return {
# #             'ctc_log_probs': torch.nn.functional.log_softmax(ctc_logits, dim=-1),
# #             'mis_ctc_log_probs': torch.nn.functional.log_softmax(mis_ctc_logits, dim=-1),
# #             'sub_lengths': sub_lengths
# #         }

# # sota_model.py  — FIXED VERSION
# # =============================================================================
# # CHANGES:
# #   Fix 1: freeze_feature_encoder() is now ENABLED (was commented out)
# #          CNN layers are already perfectly trained. Unfreezing them wastes
# #          GPU memory and gradient budget on parameters that don't need updating.
# #
# #   Fix 2: sub_lengths now uses HuggingFace's built-in
# #          _get_feat_extract_output_lengths() instead of the naive // 320.
# #          The actual downsampling is a chain of 7 conv layers, not one step.
# #          Wrong lengths → CTC sees misaligned time steps → loss spikes.
# #
# #   Fix 3: NUM_LABELS consistency — ctc_head now uses config.NUM_LABELS directly
# #          (+1 was redundant since blank=0 is already inside NUM_LABELS from phonemap).
# # =============================================================================

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from transformers import Wav2Vec2Model


# class Wav2Vec2MispronunciationDetector(nn.Module):

#     def __init__(self, config):
#         super().__init__()
#         self.config = config

#         print("Loading Wav2Vec2-base weights ...")
#         self.wav2vec2 = Wav2Vec2Model.from_pretrained(
#             "facebook/wav2vec2-base",
#             use_safetensors=True,
#         )

#         # Fix 1: FREEZE the CNN feature extractor.
#         # These 7 conv layers map raw waveform → frame features.
#         # They are already trained on 960h of LibriSpeech — do NOT update them.
#         # Freezing saves ~4.5M parameters from gradient computation.
#         self.wav2vec2.freeze_feature_encoder()

#         # Wav2Vec2-base transformer hidden dimension
#         hidden_size = 768

#         # CTC head: one output per frame, one class per phoneme + blank
#         # config.NUM_LABELS already includes blank at index 0 via phonemap.py
#         self.ctc_head = nn.Linear(hidden_size, config.NUM_LABELS)

#         # MIS-CTC head: smaller head focused on confusable phone pairs
#         self.mis_ctc_head = nn.Linear(hidden_size, config.MIS_NUM_CLASS)

#     # -------------------------------------------------------------------------
#     def _get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
#         """
#         Fix 2: Compute exact encoder output lengths using HuggingFace's method.

#         Wav2Vec2-base CNN layers (kernel, stride):
#             (10,5), (3,2), (3,2), (3,2), (3,2), (2,2), (2,2)

#         For each layer:  L_out = floor((L_in - kernel) / stride) + 1

#         Using // 320 is only an approximation — it can be off by 1–5 frames,
#         which is enough to make CTC ctc_loss() throw NaN or inf.
#         """
#         return self.wav2vec2._get_feat_extract_output_lengths(input_lengths)

#     # -------------------------------------------------------------------------
#     def forward(self, raw_audio: torch.Tensor, audio_lengths: torch.Tensor) -> dict:
#         """
#         Args:
#             raw_audio     : [B, T]  raw 16 kHz waveform
#             audio_lengths : [B]     actual (unpadded) sample counts

#         Returns dict with:
#             ctc_log_probs     : [B, T', num_labels]
#             mis_ctc_log_probs : [B, T', mis_num_class]
#             sub_lengths       : [B]  encoder output lengths
#         """
#         # Build attention mask (1=real audio, 0=padding silence)
#         max_len = raw_audio.size(1)
#         mask = (
#             torch.arange(max_len, device=raw_audio.device).unsqueeze(0)
#             < audio_lengths.unsqueeze(1)
#         ).long()

#         outputs = self.wav2vec2(raw_audio, attention_mask=mask)
#         hidden  = outputs.last_hidden_state          # [B, T', 768]

#         ctc_logits     = self.ctc_head(hidden)        # [B, T', NUM_LABELS]
#         mis_ctc_logits = self.mis_ctc_head(hidden)    # [B, T', MIS_NUM_CLASS]

#         # Fix 2: accurate output lengths
#         sub_lengths = self._get_output_lengths(audio_lengths)
#         sub_lengths = sub_lengths.clamp(max=hidden.size(1))   # safety clamp

#         return {
#             "ctc_log_probs"    : F.log_softmax(ctc_logits,     dim=-1),
#             "mis_ctc_log_probs": F.log_softmax(mis_ctc_logits, dim=-1),
#             "sub_lengths"      : sub_lengths,
#         }


# sota_model.py  — CORRECT ARCHITECTURE
# =============================================================================
# ROOT CAUSE OF STUCK LOSS:
#   Using Wav2Vec2Model + manual CTC head misses critical internal details:
#   - No final_dropout before the projection
#   - Wrong output-length calculation
#   - Not the intended API for CTC fine-tuning
#
# FIX:
#   Use Wav2Vec2ForCTC — the class HuggingFace built specifically for CTC tasks.
#   It handles dropout, projection, and length calculation correctly internally.
#
# CORRECT TRAINING SCHEDULE (from original Wav2Vec2 paper):
#   Phase 1 (first HEAD_ONLY_STEPS steps): freeze transformer, train head only
#   Phase 2 (remaining steps): unfreeze transformer with low LR
#   Always: feature extractor (CNN) stays frozen
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config

# How many gradient steps to train ONLY the CTC head before unfreezing transformer
# This prevents the random head from destroying the pretrained representations
HEAD_ONLY_STEPS = 1000


class Wav2Vec2MispronunciationDetector(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        print("Loading Wav2Vec2ForCTC (correct CTC class) ...")

        # Load using Wav2Vec2ForCTC — the proper CTC class, not Wav2Vec2Model.
        # vocab_size tells it how many output neurons to make in the head.
        # ctc_loss_reduction="mean" averages loss over frames (more stable than "sum").
        # ctc_zero_infinity=True prevents NaN from clips shorter than their label sequence.
   
        
        # In sota_model.py (around Line 200)
        self.wav2vec2_ctc = Wav2Vec2ForCTC.from_pretrained(
            "facebook/wav2vec2-base",
            vocab_size = config.NUM_LABELS,
            ctc_loss_reduction = "mean",
            ctc_zero_infinity = True,
            ignore_mismatched_sizes = True,
            use_safetensors = True, 
        )
        

        # Step 1: always freeze the CNN feature extractor
        self.wav2vec2_ctc.freeze_feature_encoder()

        # Step 2: start with transformer also frozen (Phase 1)
        # train.py will call unfreeze_transformer() after HEAD_ONLY_STEPS
        self._freeze_transformer()

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Phase 1 trainable params (head only): {trainable:,}")

    def _freeze_transformer(self):
        """Freeze all Wav2Vec2 layers except the lm_head (CTC projection)."""
        for param in self.wav2vec2_ctc.wav2vec2.parameters():
            param.requires_grad = False

    def unfreeze_transformer(self):
        """Unfreeze transformer encoder layers for Phase 2 training."""
        for param in self.wav2vec2_ctc.wav2vec2.encoder.parameters():
            param.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\nPhase 2 started — transformer unfrozen. Trainable params: {trainable:,}")

    def forward(self, raw_audio: torch.Tensor, audio_lengths: torch.Tensor) -> dict:
        """
        Args:
            raw_audio     : [B, T]  raw 16 kHz waveform (already normalised)
            audio_lengths : [B]     actual sample counts (before padding)

        Returns dict:
            ctc_log_probs : [B, T', NUM_LABELS]
            sub_lengths   : [B]  encoder output frame counts
        """
        # Build attention mask (1 = real audio, 0 = padding)
        mask = (
            torch.arange(raw_audio.size(1), device=raw_audio.device).unsqueeze(0)
            < audio_lengths.unsqueeze(1)
        ).long()

        # Wav2Vec2ForCTC.forward returns a CausalLMOutput with .logits
        outputs = self.wav2vec2_ctc(raw_audio, attention_mask=mask)
        logits  = outputs.logits   # [B, T', NUM_LABELS]

        # Use HuggingFace's internal length calculator — correct for all 7 CNN layers
        sub_lengths = self.wav2vec2_ctc._get_feat_extract_output_lengths(audio_lengths)
        sub_lengths = sub_lengths.clamp(max=logits.size(1))

        return {
            "ctc_log_probs": F.log_softmax(logits, dim=-1),
            "sub_lengths"  : sub_lengths,
        }