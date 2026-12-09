"""Ideogram 4.6 text conditioning: Qwen3-VL-8B, text only, the hidden states of 13 decoder layers concatenated.

Follows the reference pipeline (src/ideogram4/pipeline_ideogram4_6.py `_tokenize`, `_get_qwen3_vl_embeddings`,
`_encode_text`): the prompt in a bare user turn - `<|im_start|>user\n{prompt}<|im_end|>\n`, plus
`<|im_start|>assistant\n` when the prompt has no reference pictures - no system turn, no padding; the raw outputs of
layers 0, 3, ..., 33, 35 (layer 35's before the final RMSNorm), stacked per token as (L, 4096 x 13) with the layer
index fastest ((B, L, H, 13) flattened, the reference's permute). Pictures never go through the vision tower:
reference pictures reach the DiT as VAE latents.

The weights are Qwen Image 2.1's text encoder file (byte-identical, same SHA-256), loaded by Qwen 2.1's loader
without its LM head or vision tower; the tokenizer is Qwen 2.1's (token for token the same as Ideogram's own, whose
tokenizer_config needs transformers 5).
"""
import torch

from fizgig.ideogram46.model import QWEN3_VL_ACTIVATION_LAYERS

MAX_TEXT_TOKENS = 2048          # reference Ideogram4_6PipelineConfig.max_text_tokens


def prompt_text(prompt: str, references: bool = False) -> str:
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    return text if references else text + "<|im_start|>assistant\n"


class Ideogram46TextEncoder:
    def __init__(self, model_path, device="cuda", int8=False, embed_on_cpu=False):
        """embed_on_cpu (an 8 GB card): INT8 layers on the GPU, the 1.24 GB token-embedding table left on the CPU -
        a lookup, so it costs nothing in speed - which brings the encoder from about 8.2 GB to about 7 GB."""
        from fizgig.qwen_image21.embedder import Qwen21TextEncoder
        self.embed_on_cpu = bool(embed_on_cpu)
        if not self.embed_on_cpu:
            self._te = Qwen21TextEncoder(model_path, device=device, int8=int8, vision=False)
        else:
            # bf16 on the CPU, then each Linear quantised ON THE GPU by Qwen 2.1's own INT8 routine, so the weights are
            # the normal INT8 path's bit for bit (quantised on the CPU they came out 1.4% apart); the table stays put
            from fizgig.qwen_image21.embedder import _int8_weights
            self._te = Qwen21TextEncoder(model_path, device="cpu", int8=False, vision=False)
            dev = torch.device(device)
            lm = getattr(self._te.model.model, "language_model", self._te.model.model)
            for layer in lm.layers:                 # one layer at a time, parked on the CPU, so the card never holds
                _int8_weights(layer, "", dev)       # a finished layer beside the next one's float32 temporaries
                layer.to("cpu")
                torch.cuda.empty_cache()
            for name, child in lm.named_children():
                if name != "embed_tokens":
                    child.to(dev)
            self._te.device = dev
        self.tokenizer, self.model, self.device = self._te.tokenizer, self._te.model, self._te.device

    @torch.no_grad()
    def encode(self, prompts, references=False):
        """-> list of (L_i, 53248) bf16 CPU tensors, one per prompt (each encoded on its own: no padding)."""
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        refs = references if isinstance(references, (list, tuple)) else [references] * len(prompts)
        lm = getattr(self.model.model, "language_model", self.model.model)
        out = []
        for p, r in zip(prompts, refs):
            ids = self.tokenizer(prompt_text(p, bool(r)), add_special_tokens=False, return_tensors="pt").input_ids
            if ids.shape[1] > MAX_TEXT_TOKENS:
                raise ValueError(f"the prompt has {ids.shape[1]} tokens; Ideogram 4.6 reads at most {MAX_TEXT_TOKENS}")
            # hidden_states[i + 1] is layer i's output; the hook keeps the last one before the final norm
            handle = lm.norm.register_forward_hook(lambda m, args, o: args[0])
            try:
                if self.embed_on_cpu:
                    # the text model itself, from embeddings looked up on the CPU: a text-only prompt's positions are
                    # 0..L-1 on every MRoPE axis, as Qwen3VLModel gives them
                    emb = lm.embed_tokens(ids).to(self.device)
                    hs = lm(inputs_embeds=emb, attention_mask=torch.ones(ids.shape, dtype=torch.long,
                                                                       device=self.device),
                            output_hidden_states=True).hidden_states
                else:
                    ids = ids.to(self.device)
                    hs = self.model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          output_hidden_states=True).hidden_states
            finally:
                handle.remove()
            taps = torch.stack([hs[i + 1][0] for i in QWEN3_VL_ACTIVATION_LAYERS], dim=-1)    # (L, 4096, 13)
            out.append(taps.reshape(taps.shape[0], -1).to(torch.bfloat16).cpu())
        return out

    def unload(self):
        self._te.unload()
