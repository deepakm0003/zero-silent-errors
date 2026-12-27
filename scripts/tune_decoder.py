"""Private Patram 1.5 adapter experiment. Train on train only. Compare on validation only."""
import hashlib
import json
import re
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from zse.client import HFClient, load_image
from zse.parsing import parse_key_lines, is_correct
from zse.prompts import qa_b, QUESTIONS
from zse.schema import fields_of


def split_rows(root):
    train, valid = [], []
    for name in ("gst_synth", "cord"):
        path = root/name
        for rec in map(json.loads,(path/"labels.jsonl").read_text(encoding="utf8").splitlines()):
            if name == "cord":
                split = rec["split"]
            else:
                h = int(hashlib.sha256(("0:"+rec["base_id"]).encode()).hexdigest(),16)%100
                split = "train" if h < 50 else "cal" if h < 70 else "test"
            if split in ("train","cal"):
                (train if split=="train" else valid).append(dict(rec, path=path/rec["image"],
                                                               schema=rec.get("schema","gst")))
    assert {r["base_id"] for r in train}.isdisjoint({r["base_id"] for r in valid})
    return train, valid


class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features,rank,bias=False,device=base.weight.device,dtype=torch.float32)
        self.up = nn.Linear(rank,base.out_features,bias=False,device=base.weight.device,dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        return out + self.up(self.down(x.float())).to(out.dtype)*2.


def decoder_targets(model, depth=8):
    """Find direct dense projections in the same text stack used by HFClient."""
    stacks = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.ModuleList) or not name:
            continue
        if any(word in name.lower() for word in ("visual", "vision", "image", "encoder", "projector")):
            continue
        blocks = []
        size = 0
        for i, block in enumerate(layer):
            dense = {}
            for path, module in block.named_modules():
                # Includes bitsandbytes Linear4bit. Do not use packed weight shapes.
                if not isinstance(module, nn.Linear):
                    continue
                dense[path] = module
                size += module.in_features * module.out_features
            if dense:
                blocks.append((i,dense))
        if blocks:
            stacks[name] = (size, blocks)
    if not stacks:
        raise RuntimeError("No text decoder stack found. ModuleLists: " + str(
            [n for n,m in model.named_modules() if isinstance(m,nn.ModuleList)]))
    prefix = max(stacks, key=lambda n: ("language_model" in n, stacks[n][0], -len(n)))
    blocks = stacks[prefix][1]
    print("Decoder", prefix, "last block linear layers", list(blocks[-1][1])[:40], flush=True)
    selected = {}
    for i, dense in blocks[-depth:]:
        fused, separate, attention = [], [], []
        for path in dense:
            leaf = re.sub("[^a-z0-9]", "", path.rsplit(".",1)[-1].lower())
            if any(k in leaf for k in ("qkv", "querykeyvalue")) or leaf in ("cattn","inproj","wpack"):
                fused.append(path)
            elif leaf in ("qproj","vproj","query","value","wq","wv","q","v"):
                separate.append(path)
            elif "attn" in path.lower() or "attention" in path.lower():
                attention.append(path)
        targets = fused or separate or attention or list(dense)
        for path in targets:
            selected[f"{prefix}.{i}" + ("."+path if path else "")] = dense[path]
    return selected


def attach(model):
    model.requires_grad_(False)
    # Only the final eight decoder blocks retain gradients. Vision and base weights stay frozen.
    modules = decoder_targets(model)
    print("Adapter targets", list(modules), flush=True)
    for name,m in modules.items():
        parent, key = name.rsplit(".",1)
        setattr(model.get_submodule(parent),key,LowRank(m))
    return {n:p for n,p in model.named_parameters() if p.requires_grad}


def answer(rec):
    return "\n".join(k+": "+("NOT_FOUND" if value is None else str(value))
                     for k in QUESTIONS[rec["schema"]] for value in [rec["fields"][k]])


def inputs_for(rec, processor, device, max_side):
    image = load_image(rec["path"])
    image.thumbnail((max_side,max_side))
    messages = [{"role":"user","content":[{"type":"image","image":image},
                                          {"type":"text","text":qa_b(rec["schema"])}]}]
    inp = processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                                        return_dict=True,return_tensors="pt").to(device)
    return inp


def loss_for(rec, client, max_side):
    proc, model = client.processor, client.model
    inp = inputs_for(rec,proc,model.device,max_side)
    tokenizer = proc.tokenizer
    tail = tokenizer.encode(answer(rec),add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = inp["input_ids"]
    target = ids.new_tensor([tail])
    inp["input_ids"] = torch.cat((ids,target),dim=1)
    for key in ("attention_mask","token_type_ids","mm_token_type_ids"):
        if key in inp:
            mask = inp[key]
            inp[key] = torch.cat((mask,mask.new_full(target.shape,int(key=="attention_mask"))),dim=1)
    result = model(**inp, use_cache=False,return_dict=True)
    scores = result.logits[:, -len(tail)-1:-1, :].float()
    return F.cross_entropy(scores[0],target[0])


@torch.no_grad()
def compare(client, validation, max_side):
    stats = {}
    for rec in validation:
        schema = rec["schema"]
        inp = inputs_for(rec,client.processor,client.model.device,max_side)
        length = inp["input_ids"].shape[1]
        pred = client.model.generate(**inp, max_new_tokens=200, do_sample=False,use_cache=True)
        text = client.processor.tokenizer.decode(pred[0,length:],skip_special_tokens=True)
        obj = parse_key_lines(text,fields_of(schema))
        stat = stats.setdefault(schema,dict(correct=0, fields=0, documents=0))
        stat["documents"] += 1
        for key in fields_of(schema):
            stat["fields"] += 1
            stat["correct"] += int(key in obj.get("seen", set(obj["fields"])) and is_correct(key,obj["fields"][key],rec["fields"][key]))
    return stats


def train(data, model_path, out, epochs=2, max_side=1152):
    from safetensors.torch import save_file, load_file
    torch.manual_seed(45)
    rng = random.Random(45)
    out.mkdir(exist_ok=True, parents=True)
    train_rows, valid = split_rows(data)
    assert len(train_rows)==528 and len(valid)==212
    rng.shuffle(valid)
    monitor = [r for s in ("gst","cord") for r in [x for x in valid if x["schema"]==s][:12]]
    print("Training images",len(train_rows),"validation monitor",len(monitor),flush=True)
    client = HFClient(str(model_path),four_bit=True)
    model = client.model
    model.eval()
    params = attach(model)
    print("Trainable adapter parameters",sum(p.numel() for p in params.values()),flush=True)
    opt = torch.optim.AdamW(params.values(),lr=8e-5,weight_decay=.01)
    start = time.monotonic()
    def val_loss():
        with torch.no_grad():
            return sum(loss_for(r,client,max_side).item() for r in monitor)/len(monitor)
    # The first backward pass must reach the decoder adapters.
    first = loss_for(train_rows[0],client,max_side)
    if not first.requires_grad:
        raise RuntimeError("The selected projections did not participate in the forward pass")
    first.backward()
    disconnected = [n for n,p in params.items() if p.grad is None]
    if disconnected:
        raise RuntimeError(f"Unused adapter parameters: {disconnected}")
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
    assert norm.item()>0
    opt.zero_grad(set_to_none=True)
    print("Gradient check passed",float(first.detach()),norm.item(),flush=True)
    del first
    base_loss = val_loss()
    best = base_loss
    report = {"base_validation_loss":base_loss, "max_side":max_side,
              "targets":[n for n,m in model.named_modules() if isinstance(m,LowRank)],
              "monitor_ids":[r["doc_id"] for r in monitor],"epochs":[]}
    print("Base validation loss",base_loss,flush=True)
    def record():
        (out/"training.json").write_text(json.dumps(report,indent=2))
    record()
    for epoch in range(epochs):
        rng.shuffle(train_rows)
        total = 0.
        opt.zero_grad(set_to_none=True)
        for j,r in enumerate(train_rows,1):
            loss = loss_for(r,client,max_side)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss, stopping before update")
            total += loss.item()
            (loss/8).backward()
            del loss
            if j%8==0:
                torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if j == 8 and epoch == 0:
                    updated = sum(p.detach().abs().sum().item() > 0 for n,p in params.items()
                                  if n.endswith(".up.weight"))
                    if not updated:
                        raise RuntimeError("First optimizer step changed no adapter weights")
                    print("First optimizer update verified",updated,"projections",flush=True)
                    save_file({n:p.detach().cpu() for n,p in params.items()},out/"latest.safetensors")
            if j%40==0 or j==len(train_rows):
                print(f"Epoch {epoch+1} {j}/{len(train_rows)} loss {total/j:.4f}",flush=True)
            if j%160==0:
                save_file({n:p.detach().cpu() for n,p in params.items()},out/"latest.safetensors")
            if time.monotonic()-start > 9*3600:
                raise TimeoutError("Stopped at 9 hours. Only completed epochs may be evaluated.")
        score = val_loss()
        report["epochs"].append(dict(train_loss=total/len(train_rows),validation_loss=score))
        save_file({n:p.detach().cpu() for n,p in params.items()},out/"latest.safetensors")
        record()
        if score>=best:
            print("Validation loss did not improve. Stopping early.",flush=True)
            break
        best = score
        report["best_epoch"] = epoch+1
        save_file({n:p.detach().cpu() for n,p in params.items()},out/"best.safetensors")
        record()
    # Disable the trained branches for the original baseline on exactly the same images.
    branches = [m for m in model.modules() if isinstance(m, LowRank)]
    for branch in branches:
        branch.enabled = False
    report["base"] = compare(client,monitor,max_side)
    print("Baseline",report["base"],flush=True)
    record()
    if "best_epoch" in report:
        for branch in branches:
            branch.enabled = True
        with torch.no_grad():
            for n,p in load_file(out/"best.safetensors").items():
                params[n].copy_(p)
        report["adapter"] = compare(client,monitor,max_side)
    report["elapsed_seconds"] = time.monotonic()-start
    report["test_evaluated"] = False
    record()
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    train(Path("data"),Path("/tmp/patram"),Path("/kaggle/working/adapter"))
