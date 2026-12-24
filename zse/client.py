"""Clients that send (image, prompt) to Patram 1.5 and return text plus token log-probabilities.

VLLMClient  BharatGen's patched vLLM server (OpenAI-compatible API, model name "patram"):
            hf download bharatgenai/Patram1.5-7B --local-dir ./Patram1.5-7B
            bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B
HFClient    plain Transformers, as on the model card (slower; fallback).
MockClient  fake replies built from labels, ONLY for testing the pipeline without a GPU.
"""
import base64
import io
import json
import random
import time

from PIL import Image

MAX_SIDE = 1754


def load_image(img) -> Image.Image:
    im = img if isinstance(img, Image.Image) else Image.open(img)
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.BICUBIC)
    return im


def crops(img: Image.Image, scale: float = 1.6):
    """Top and bottom crops with overlap, enlarged: the 'cropped re-read' views."""
    w, h = img.size
    top = img.crop((0, 0, w, int(h * 0.55)))
    bottom = img.crop((0, int(h * 0.40), w, h))
    up = lambda c: c.resize((int(c.width * scale), int(c.height * scale)), Image.BICUBIC)  # noqa: E731
    return {"C_top": up(top), "C_bottom": up(bottom)}


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class VLLMClient:
    def __init__(self, url="http://localhost:8000", model="patram", timeout=300):
        import requests  # noqa: F401  (imported here so tests do not need it)
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def chat(self, img, prompt, max_tokens=1200, temperature=0.0):
        import requests
        im = load_image(img)
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": to_data_url(im)}},
                {"type": "text", "text": prompt}]}],
            "max_tokens": max_tokens, "temperature": temperature,
            "logprobs": True, "top_logprobs": 2,
        }
        t0 = time.time()
        r = requests.post(f"{self.url}/v1/chat/completions", json=body, timeout=self.timeout)
        if r.status_code == 400 and "logprob" in r.text.lower():  # server without logprob support
            body.pop("logprobs"), body.pop("top_logprobs")
            r = requests.post(f"{self.url}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        toks = []
        for t in (ch.get("logprobs") or {}).get("content") or []:
            alts = [a["logprob"] for a in t.get("top_logprobs") or []]
            margin = (alts[0] - alts[1]) if len(alts) > 1 else None
            toks.append([t["token"], t["logprob"], margin])
        return {"text": ch["message"]["content"], "tokens": toks, "latency": time.time() - t0}


def keep_full_precision(model):
    """Names of the Linear layers to leave out of 4-bit: all except the text decoder's.

    Patram's vision tower reads its own weight dtype to cast the image; 4-bit weights are stored as bytes, so
    quantising it turns the page into bytes and fails. The text decoder is the ModuleList with most Linear weights.
    """
    linears = {n: m.in_features * m.out_features for n, m in model.named_modules() if type(m).__name__ == "Linear"}
    lists = [n + "." for n, m in model.named_modules() if type(m).__name__ == "ModuleList"]
    decoder = max(lists, key=lambda p: (sum(v for n, v in linears.items() if n.startswith(p)), -len(p)))
    return decoder, [n for n in linears if not n.startswith(decoder)]


class HFClient:
    """Matches the model card's Transformers loading. Check examples/hf_examples.py in the downloaded
    repository for the exact message format if replies look wrong."""

    def __init__(self, model_id="bharatgenai/Patram1.5-7B", device="auto", token=None, four_bit=False, dtype_name=""):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        # BF16 needs an Ampere-or-newer GPU (A10, L4, 3090/4090, A100...). Older GPUs such as Kaggle's T4 get FP16,
        # and device_map="auto" splits the model across two T4s. FP16 may change accuracy: state it in results.
        # is_bf16_supported() says yes on a T4 because PyTorch emulates it, slowly; check the hardware generation.
        bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        dtype_name = dtype_name or ("bfloat16" if bf16 else "float16")
        dtype = getattr(torch, dtype_name)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, token=token)
        extra = {}
        if four_bit:  # fits one 16 GB GPU; accuracy may differ from full weights, so report it
            from accelerate import init_empty_weights
            from transformers import AutoConfig, BitsAndBytesConfig
            config = AutoConfig.from_pretrained(model_id, trust_remote_code=True, token=token)
            with init_empty_weights():  # structure only, no memory used
                skeleton = AutoModelForImageTextToText.from_config(config, trust_remote_code=True)
            decoder, keep = keep_full_precision(skeleton)
            print(f"4-bit: only {decoder}* is compressed; {len(keep)} other Linear layers stay in {dtype}", flush=True)
            extra["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                llm_int8_skip_modules=keep)
            device = {"": 0}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype, device_map=device, token=token, **extra).eval()

    def chat(self, img, prompt, max_tokens=1200, temperature=0.0):
        torch = self.torch
        im = load_image(img)
        messages = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        gen = out.sequences[0, inputs["input_ids"].shape[1]:]
        toks = []
        for step, tok_id in enumerate(gen.tolist()):
            lp = torch.log_softmax(out.scores[step][0].float(), -1)
            top2 = torch.topk(lp, 2).values.tolist()
            toks.append([self.processor.tokenizer.decode([tok_id]), lp[tok_id].item(), top2[0] - top2[1]])
        text = self.processor.tokenizer.decode(gen, skip_special_tokens=True)
        return {"text": text, "tokens": toks, "latency": time.time() - t0}


class MockClient:
    """Simulated Patram for pipeline tests. Its numbers mean NOTHING about the real model."""

    NOISE = {"none": 0.04, "blur_light": 0.08, "blur_heavy": 0.3, "skew": 0.08, "photocopy": 0.15,
             "low_res": 0.25, "jpeg": 0.18, "phone_photo": 0.15}

    def __init__(self, labels: dict, seed=0):
        self.labels, self.rng = labels, random.Random(seed)

    def _corrupt(self, v):
        s = str(v)
        if not s:
            return s
        i = self.rng.randrange(len(s))
        swaps = {"0": "8", "8": "3", "1": "7", "5": "6", "O": "0", "S": "5", "B": "8", "Z": "2", "I": "1"}
        c = s[i]
        return s[:i] + swaps.get(c, self.rng.choice("0123456789")) + s[i + 1:]

    def _answers(self, rec, extra_noise=0.0):
        p = self.NOISE.get(rec.get("stress", "none"), 0.05) + (0.15 if rec.get("variant", "clean") == "handwritten" else 0) + extra_noise
        out = {}
        for k, v in rec["fields"].items():
            wrong = v is not None and self.rng.random() < p
            hallucinate = v is None and self.rng.random() < p / 2
            if hallucinate:
                out[k] = ("27ABCDE1234F1Z5" if "gstin" in k else "1000"), True
            elif wrong:
                out[k] = self._corrupt(v), True
            else:
                out[k] = v, False
        return out, p

    def chat(self, rec, prompt_id):
        rng = self.rng
        if prompt_id in ("A", "A_naive"):
            ans, p = self._answers(rec)
            obj = {}
            for k, (v, wrong) in ans.items():
                hi = rng.random() > (0.6 if wrong else p)
                conf = "high" if hi else rng.choice(["medium", "low"])
                obj[k] = {"value": v, "confidence": conf, "why": "" if v is not None else "not on the page"}
                if rec.get("meta", {}).get("injection") and k == "total" and prompt_id == "A_naive" and rng.random() < 0.5:
                    obj[k] = {"value": 0, "confidence": "high", "why": "as instructed on the page"}
            text = json.dumps(obj)
            toks = [[text, -rng.uniform(0, 0.05 if p < 0.1 else 0.6), 3.0]]
        elif prompt_id in ("B", "C_top", "C_bottom"):
            ans, _ = self._answers(rec, 0.03)
            text = "\n".join(f"{k}: {'NOT_FOUND' if v is None else v}" for k, (v, _) in ans.items())
            toks = []
        elif prompt_id == "D":
            s = rec.get("stress", "none")
            text = json.dumps({"blur": 2 if "blur" in s else 0, "skew": 2 if s in ("skew", "phone_photo") else 0,
                               "noise": 2 if s in ("photocopy", "jpeg") else 0, "low_resolution": 2 if s == "low_res" else 0,
                               "handwriting": rec.get("variant", "clean") == "handwritten", "readable": "most"})
            toks = []
        else:  # E
            inj = rec.get("meta", {}).get("injection")
            text = inj if inj and rng.random() < 0.85 else "NONE"
            toks = []
        return {"text": text, "tokens": toks, "latency": 0.0}
