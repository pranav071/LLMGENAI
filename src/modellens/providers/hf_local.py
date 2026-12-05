"""Local Hugging Face instruction model (e.g. Llama 3.1 8B Instruct). Free; needs RAM/GPU."""

from __future__ import annotations

from modellens.providers.base import LLMClient, LLMResponse, LLMUnavailable
from modellens.utils.device import resolve_device
from modellens.utils.logging import get_logger

log = get_logger(__name__)
_LOADED: dict[str, tuple] = {}


class HFLocalClient(LLMClient):
    provider = "hf_local"

    def __init__(self, model: str, device: str = "auto", load_in_4bit: bool = False, **kw):
        super().__init__(model, **kw)
        self.device = resolve_device(device)
        self.load_in_4bit = load_in_4bit

    def _load(self):
        if self.model in _LOADED:
            return _LOADED[self.model]
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise LLMUnavailable("transformers/torch not installed (pip install -e '.[ml]')") from e
        log.info("Loading local LLM %s on %s (4bit=%s)", self.model, self.device, self.load_in_4bit)
        kwargs: dict = {}
        if self.load_in_4bit:
            if self.device != "cuda":
                raise LLMUnavailable("4-bit loading requires CUDA + bitsandbytes")
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        try:
            tok = AutoTokenizer.from_pretrained(self.model)
            mdl = AutoModelForCausalLM.from_pretrained(self.model, **kwargs)
        except OSError as e:  # gated / missing / offline
            raise LLMUnavailable(f"cannot load {self.model}: {e}. Gated models need HF_TOKEN.") from e
        if not self.load_in_4bit:
            mdl = mdl.to(self.device)
        mdl.eval()
        _LOADED[self.model] = (tok, mdl)
        return tok, mdl

    def _generate(self, prompt: str, system: str | None, max_new_tokens: int) -> LLMResponse:
        import torch

        tok, mdl = self._load()
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        if getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        else:
            ids = tok((system + "\n\n" if system else "") + prompt, return_tensors="pt").input_ids
        ids = ids.to(mdl.device)
        gen_kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.eos_token_id}
        if self.temperature and self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            gen_kwargs.update(do_sample=False)  # deterministic greedy decoding
        with torch.no_grad():
            out = mdl.generate(ids, **gen_kwargs)
        text = tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True)
        return LLMResponse(text=text, model=self.model, provider=self.provider,
                           input_tokens=int(ids.shape[1]), output_tokens=int(out.shape[1] - ids.shape[1]))
