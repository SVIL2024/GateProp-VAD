"""Stage I: Frozen MLLM hidden-state extraction with exact SDPA acceleration,
bit-exact Early-Stop hooks (L24 on 28L, L28 on 32L), and offline language prior
& 250-word Zero-Gen Logit-Lens extraction.

Supported frozen backbones:
  - Qwen2.5-VL-7B  (Qwen/Qwen2.5-VL-7B-Instruct, 28L Qwen2.5, D=3584)
  - InternVL3-8B   (OpenGVLab/InternVL3-8B, 28L Qwen2.5, D=3584)
  - InternVL2.5-8B (OpenGVLab/InternVL2_5-8B, 32L InternLM2.5, D=4096)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from gateprop_vad.config import BACKBONE_REGISTRY, BackboneSpec, DEFAULT_NEUTRAL_PROMPT
from gateprop_vad.prompts import ANOMALY_TEXTS, ANOMALY_WORDS, NORMAL_TEXTS, NORMAL_WORDS


class _EarlyStopInterrupt(Exception):
    """Internal control-flow signal raised immediately after the Early-Stop tap layer."""


def uniform_bag_indices(n_segs: int, max_windows: int = 16) -> List[int]:
    """Uniformly sample up to max_windows segment indices for sparse training bags."""
    if n_segs <= max_windows:
        return list(range(n_segs))
    return np.linspace(0, n_segs - 1, max_windows, dtype=int).tolist()


def decode_video_segments(
    video_path: str | Path,
    segment_frames: int = 24,
    frames_per_segment: int = 8,
    max_windows: Optional[int] = None,
) -> Tuple[int, int, List[int], List[np.ndarray]]:
    """Decode a video file OR a directory of sorted .jpg/.png frames (e.g. ShanghaiTech abnormal)
    into 8-frame RGB segments sampled across 24-frame non-overlapping windows.

    Uses decord for high-throughput decoding with automatic OpenCV fallback.
    """
    p_in = Path(video_path)
    if p_in.is_dir():
        frame_files = sorted(
            f for f in p_in.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not frame_files:
            raise RuntimeError(f"No image frames found in directory: {p_in}")
        n_frames = len(frame_files)
        n_segs = int(math.ceil(n_frames / float(segment_frames)))
        seg_idxs = uniform_bag_indices(n_segs, max_windows) if max_windows is not None else list(range(n_segs))
        clips: List[np.ndarray] = []
        for si in seg_idxs:
            s0 = si * segment_frames
            s1 = min((si + 1) * segment_frames, n_frames)
            if s1 - s0 < frames_per_segment:
                fidx = list(range(s0, s1)) + [s1 - 1] * (frames_per_segment - (s1 - s0))
            else:
                fidx = np.linspace(s0, s1 - 1, frames_per_segment, dtype=int).tolist()
            clips.append(
                np.stack([np.asarray(Image.open(frame_files[fi]).convert("RGB"), dtype=np.uint8) for fi in fidx], axis=0)
            )
        return n_frames, n_segs, seg_idxs, clips

    vpath = str(p_in)
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(vpath, ctx=cpu(0), num_threads=2)
        n_frames = len(vr)
        n_segs = int(math.ceil(n_frames / float(segment_frames)))
        seg_idxs = uniform_bag_indices(n_segs, max_windows) if max_windows is not None else list(range(n_segs))
        seg_frame_lists = []
        for si in seg_idxs:
            s0 = si * segment_frames
            s1 = min((si + 1) * segment_frames, n_frames)
            if s1 - s0 < frames_per_segment:
                fidx = list(range(s0, s1)) + [s1 - 1] * (frames_per_segment - (s1 - s0))
            else:
                fidx = np.linspace(s0, s1 - 1, frames_per_segment, dtype=int).tolist()
            seg_frame_lists.append(fidx)

        clips: List[np.ndarray] = []
        for b0 in range(0, len(seg_frame_lists), 16):
            chunk = seg_frame_lists[b0 : b0 + 16]
            flat_idx = [fi for fl in chunk for fi in fl]
            arr = vr.get_batch(flat_idx).asnumpy()
            for ci in range(len(chunk)):
                clips.append(arr[ci * frames_per_segment : (ci + 1) * frames_per_segment])
        del vr
        return n_frames, n_segs, seg_idxs, clips
    except Exception:
        import cv2

        cap = cv2.VideoCapture(vpath)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_frames <= 0:
            cap.release()
            raise RuntimeError(f"Unable to read frames from video: {vpath}")
        n_segs = int(math.ceil(n_frames / float(segment_frames)))
        seg_idxs = uniform_bag_indices(n_segs, max_windows) if max_windows is not None else list(range(n_segs))
        clips = []
        last_good = None
        for si in seg_idxs:
            s0 = si * segment_frames
            s1 = min((si + 1) * segment_frames, n_frames)
            if s1 - s0 < frames_per_segment:
                fidx = list(range(s0, s1)) + [s1 - 1] * (frames_per_segment - (s1 - s0))
            else:
                fidx = np.linspace(s0, s1 - 1, frames_per_segment, dtype=int).tolist()
            frames = []
            for fi in fidx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    last_good = rgb
                elif last_good is not None:
                    rgb = last_good
                else:
                    raise RuntimeError(f"First frame unreadable in video: {vpath}")
                frames.append(rgb)
            clips.append(np.stack(frames, axis=0))
        cap.release()
        return n_frames, n_segs, seg_idxs, clips


def _sdpa_vit_naive_attn(self, x: torch.Tensor) -> torch.Tensor:
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    if getattr(self, "qk_normalization", False):
        b_, h_, n_, d_ = q.shape
        q = self.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(b_, n_, h_, d_).transpose(1, 2)
        k = self.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(b_, n_, h_, d_).transpose(1, 2)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False, scale=self.scale)
    x = x.transpose(1, 2).reshape(b, n, c)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def _make_sdpa_internlm2_forward(apply_rotary_pos_emb_fn, repeat_kv_fn):
    from einops import rearrange

    def _sdpa_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, ...]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        qkv_states = self.wqkv(hidden_states)
        qkv_states = rearrange(
            qkv_states,
            "b q (h gs d) -> b q h gs d",
            gs=2 + self.num_key_value_groups,
            d=self.head_dim,
        )
        query_states = rearrange(qkv_states[..., : self.num_key_value_groups, :], "b q h gs d -> b q (h gs) d")
        key_states = qkv_states[..., -2, :]
        value_states = qkv_states[..., -1, :]

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb_fn(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        past_key_value = (key_states, value_states) if use_cache else None

        key_states = repeat_kv_fn(key_states, self.num_key_value_groups)
        value_states = repeat_kv_fn(value_states, self.num_key_value_groups)

        if (not output_attentions) and past_key_value is None and q_len == kv_seq_len and getattr(self, "_unpadded_causal", True):
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states, attn_mask=None, dropout_p=0.0, is_causal=(q_len > 1)
            )
        elif not output_attentions:
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
        else:
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        return self.wo(attn_output), None, past_key_value

    return _sdpa_forward


def _resolve_attr_path(obj, candidate_paths: Sequence[str]):
    for path in candidate_paths:
        cur, ok = obj, True
        for part in path.split("."):
            if not hasattr(cur, part):
                ok = False
                break
            cur = getattr(cur, part)
        if ok:
            return cur
    raise AttributeError(f"Could not resolve any of {candidate_paths} on {type(obj).__name__}")


class FrozenMLLMExtractor:
    """Unified frozen MLLM feature & language-prior extractor with bit-exact Early-Stop."""

    def __init__(
        self,
        backbone_key: str,
        model_path: Optional[str] = None,
        layers: Optional[Sequence[int]] = None,
        early_stop: bool = True,
        use_sdpa: bool = True,
        image_size: Optional[Tuple[int, int]] = None,
        device: str = "cuda",
        prompt: str = DEFAULT_NEUTRAL_PROMPT,
    ) -> None:
        key = backbone_key.lower()
        if key not in BACKBONE_REGISTRY:
            raise KeyError(f"Unknown backbone '{backbone_key}'. Choose from {list(BACKBONE_REGISTRY)}.")
        self.key = key
        self.spec: BackboneSpec = BACKBONE_REGISTRY[key]
        self.model_path = model_path or self.spec.hf_repo
        self.layers = tuple(layers) if layers is not None else self.spec.extract_layers
        self.early_stop = early_stop
        self.early_stop_layer = max(self.layers) if early_stop else None
        self.use_sdpa = use_sdpa
        self.image_size = tuple(image_size) if image_size is not None else self.spec.image_size
        self.device = torch.device(device)
        self.prompt = prompt

        self.model = None
        self.tokenizer = None
        self.processor = None
        self._llm_layers = None
        self._load_model()

    def _load_model(self) -> None:
        from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer

        if self.key == "qwen2.5-vl-7b":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self.tokenizer = self.processor.tokenizer
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
            ).eval().to(self.device)
            self._llm_layers = _resolve_attr_path(
                self.model, ("model.language_model.layers", "language_model.model.layers", "model.layers")
            )
            return

        # InternVL3-8B and InternVL2.5-8B
        cfg = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        cfg.vision_config.use_flash_attn = False
        if self.key == "internvl2.5-8b":
            cfg.llm_config.attn_implementation = "eager"
        self.model = AutoModel.from_pretrained(
            self.model_path,
            config=cfg,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, use_fast=False)
        self._llm_layers = self.model.language_model.model.layers

        if self.use_sdpa:
            for m in self.model.vision_model.modules():
                if hasattr(m, "_naive_attn"):
                    m._naive_attn = types.MethodType(_sdpa_vit_naive_attn, m)
            if self.key == "internvl3-8b":
                self.model.language_model.set_attn_implementation("sdpa")
            else:
                lm_mod = sys.modules[self._llm_layers[0].attention.__class__.__module__]
                sdpa_fn = _make_sdpa_internlm2_forward(lm_mod.apply_rotary_pos_emb, lm_mod.repeat_kv)
                for layer in self._llm_layers:
                    layer.attention._unpadded_causal = True
                    layer.attention.forward = types.MethodType(sdpa_fn, layer.attention)

        if self.early_stop and self.early_stop_layer is not None:
            # Bit-exact structural pruning of unused deeper decoder blocks
            self.model.language_model.model.layers = self._llm_layers[: self.early_stop_layer + 1]
            self._llm_layers = self.model.language_model.model.layers

    @torch.inference_mode()
    def extract_clips(self, clips: Sequence[np.ndarray], batch_size: int = 1) -> np.ndarray:
        """Extract hidden states for a list of 8-frame RGB clips -> [T, len(layers), D] float32."""
        if self.key == "qwen2.5-vl-7b":
            return self._extract_clips_qwen(clips)
        return self._extract_clips_internvl(clips, batch_size=batch_size)

    def _extract_clips_qwen(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        stop_l = self.early_stop_layer

        for lid in self.layers:
            def _mk(l_id: int):
                def _hk(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[l_id] = h[0, -1, :].detach()
                    if stop_l is not None and l_id == stop_l:
                        raise _EarlyStopInterrupt()
                return _hk
            handles.append(self._llm_layers[lid].register_forward_hook(_mk(lid)))

        target_wh = self.image_size
        n_fr = len(clips[0])
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in range(n_fr)] + [{"type": "text", "text": self.prompt}]}]
        prompt_text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        outs = []
        try:
            for clip in clips:
                pils = [Image.fromarray(f).convert("RGB").resize(target_wh, Image.Resampling.BICUBIC) for f in clip]
                inputs = self.processor(text=[prompt_text], images=pils, padding=True, return_tensors="pt")
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
                captured.clear()
                try:
                    _ = self.model.model(**inputs, use_cache=False)
                except _EarlyStopInterrupt:
                    pass
                outs.append(torch.stack([captured[l] for l in self.layers], dim=0).float().cpu().numpy())
        finally:
            for hd in handles:
                hd.remove()
        return np.stack(outs, axis=0)

    def _extract_clips_internvl(self, clips: Sequence[np.ndarray], batch_size: int = 1) -> np.ndarray:
        num_frames = len(clips[0])
        img_ctx_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_context_token_id = img_ctx_id

        question = "".join([f"Frame{i + 1}: <image>\n" for i in range(num_frames)]) + self.prompt
        tpl = self.model.conv_template.copy()
        tpl.system_message = self.model.system_message
        tpl.append_message(tpl.roles[0], question)
        tpl.append_message(tpl.roles[1], None)
        query = tpl.get_prompt()
        for _ in range(num_frames):
            query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>", 1)

        mi = self.tokenizer(query, return_tensors="pt")
        base_ids = mi["input_ids"].to(self.device)
        base_mask = mi["attention_mask"].to(self.device)
        base_sel = base_ids == img_ctx_id
        base_txt_embeds = self.model.language_model.get_input_embeddings()(base_ids).detach()

        mean_t = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for lid in self.layers:
            def _mk(l_id: int):
                def _hk(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[l_id] = h[:, -1, :].detach()
                return _hk
            handles.append(self._llm_layers[lid].register_forward_hook(_mk(lid)))

        outs = []
        try:
            for i in range(0, len(clips), batch_size):
                chunk = clips[i : i + batch_size]
                bsz = len(chunk)
                arr = np.concatenate(chunk, axis=0)
                x = torch.from_numpy(arr).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                x = F.interpolate(
                    x, size=self.image_size, mode="bicubic", align_corners=False, antialias=True
                ).clamp_(0.0, 1.0)
                pv = ((x - mean_t) / std_t).to(torch.bfloat16)

                vit_e = self.model.extract_feature(pv)
                embeds = base_txt_embeds.expand(bsz, -1, -1).clone()
                embeds[base_sel.expand(bsz, -1)] = vit_e.reshape(-1, vit_e.shape[-1])
                captured.clear()
                _ = self.model.language_model.model(
                    inputs_embeds=embeds,
                    attention_mask=base_mask.expand(bsz, -1),
                    use_cache=False,
                    return_dict=True,
                )
                vec = torch.stack([captured[l] for l in self.layers], dim=1).float().cpu().numpy()
                outs.append(vec)
        finally:
            for hd in handles:
                hd.remove()
        return np.concatenate(outs, axis=0)

    @torch.inference_mode()
    def extract_text_priors(
        self,
        anomaly_texts: Sequence[str] = ANOMALY_TEXTS,
        normal_texts: Sequence[str] = NORMAL_TEXTS,
        include_logit_lens: bool = False,
    ) -> Dict[str, object]:
        """Offline extraction of frozen pure-text prototypes d_text^(l) and optional Logit-Lens W_C."""
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for lid in self.layers:
            def _mk(l_id: int):
                def _hk(_, __, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[l_id] = h[0, -1, :].detach().float().cpu()
                return _hk
            handles.append(self._llm_layers[lid].register_forward_hook(_mk(lid)))

        def _encode(texts: Sequence[str]) -> torch.Tensor:
            vecs = []
            for txt in texts:
                captured.clear()
                if self.key == "qwen2.5-vl-7b":
                    ps = f"<|im_start|>user\nVideo content: {txt}\n{self.prompt}<|im_end|>\n<|im_start|>assistant\n"
                    inp = self.tokenizer(ps, return_tensors="pt").to(self.device)
                    _ = self.model(**inp)
                else:
                    tpl = self.model.conv_template.copy()
                    tpl.system_message = self.model.system_message
                    tpl.append_message(tpl.roles[0], f"Video content: {txt}\n{self.prompt}")
                    tpl.append_message(tpl.roles[1], None)
                    inp = self.tokenizer(tpl.get_prompt(), return_tensors="pt").to(self.device)
                    _ = self.model.language_model.model(
                        input_ids=inp["input_ids"],
                        attention_mask=inp["attention_mask"],
                        use_cache=False,
                        return_dict=True,
                    )
                vecs.append(torch.stack([captured[l] for l in self.layers], dim=0))
            return torch.stack(vecs, dim=0)

        try:
            p_anom = _encode(anomaly_texts)
            p_norm = _encode(normal_texts)
        finally:
            for hd in handles:
                hd.remove()

        d_dim = self.spec.hidden_dim
        ln_anom = F.layer_norm(p_anom, (d_dim,))
        ln_norm = F.layer_norm(p_norm, (d_dim,))
        d_text = F.normalize(ln_anom.mean(dim=0) - ln_norm.mean(dim=0), dim=-1)
        p_all_ln = F.normalize(torch.cat([ln_anom, ln_norm], dim=0), dim=-1)

        bundle: Dict[str, object] = {
            "backbone": self.spec.name,
            "hidden_dim": d_dim,
            "layers": list(self.layers),
            "prompt": self.prompt,
            "P_anom_raw": p_anom,
            "P_norm_raw": p_norm,
            "P_all_ln": p_all_ln,
            "d_text": d_text,
        }

        if include_logit_lens:
            norm_mod = _resolve_attr_path(
                self.model, ("model.language_model.norm", "language_model.model.norm", "model.norm")
            )
            lm_head = _resolve_attr_path(self.model, ("lm_head", "language_model.lm_head", "language_model.output"))
            rms_weight = norm_mod.weight.detach().float().cpu()
            rms_eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
            lm_w = lm_head.weight.detach().float()
            lm_mean = lm_w.mean(dim=0, keepdim=True)

            def _collect(words: Sequence[str]):
                seen, ids, kept = set(), [], []
                for w in words:
                    for cand in (w, " " + w):
                        toks = self.tokenizer.encode(cand, add_special_tokens=False)
                        if len(toks) == 1 and toks[0] not in seen:
                            seen.add(toks[0])
                            ids.append(toks[0])
                            kept.append(cand)
                return ids, kept

            pos_ids, pos_words = _collect(ANOMALY_WORDS)
            neg_ids, neg_words = _collect(NORMAL_WORDS)
            pos_set = set(pos_ids)
            neg_pairs = [(i, w) for i, w in zip(neg_ids, neg_words) if i not in pos_set]
            neg_ids = [x[0] for x in neg_pairs]
            neg_words = [x[1] for x in neg_pairs]
            all_ids = pos_ids + neg_ids

            bundle.update(
                {
                    "rms_weight": rms_weight,
                    "rms_eps": rms_eps,
                    "U_concept": (lm_w[all_ids] - lm_mean).cpu(),
                    "pos_count": len(pos_ids),
                    "neg_count": len(neg_ids),
                    "pos_words": pos_words,
                    "neg_words": neg_words,
                }
            )
        return bundle
