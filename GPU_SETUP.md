# Running Patram 1.5 on a GPU

What we need: **one GPU with 24 GB+ memory, on a machine where you can run Docker.**
BharatGen's vLLM server starts through `launch_vllm.sh`, which runs a Docker container (the model card uses
`docker logs` / `docker rm` on it).

## 1. Pick a machine

| Option | GPU | Docker? | Use it for |
|---|---|---|---|
| **Cloud GPU *virtual machine*** (e.g. E2E Networks in India, Lambda Cloud, GCP, AWS, Azure) | L4 24 GB (cheapest that fits), A10 24 GB, L40S 48 GB, A100 | Yes | **Recommended.** The full run with vLLM |
| "Pod"/container GPU services (RunPod pods, Vast.ai containers) | any | Usually **no** (you are already inside a container) | Only with the Transformers fallback, unless `vllm_patch/` documents a non-Docker install |
| Kaggle (free, 2× T4 16 GB) | 2× T4 | No | Free fallback: Transformers backend, FP16, slow |
| Colab Pro (L4 / A100) | L4 / A100 | No | Fallback: Transformers backend |

When creating the VM, choose:
- an **Ubuntu 22.04/24.04 image with NVIDIA drivers + Docker + NVIDIA Container Toolkit** (most GPU clouds offer a "deep learning" or "GPU" image)
- **100 GB disk** (16 GB weights + the vLLM Docker image + our data)
- SSH key login

**Our workload:** ~520 invoice images × 6–7 prompts ≈ 3,500 calls. With vLLM batching on one 24 GB GPU, plan for a few GPU-hours. **Stop the VM when you are not using it**; billing runs while it is on.

## 2. Hugging Face access (do this yourself, in your browser)

1. Log in at huggingface.co and open https://huggingface.co/bharatgenai/Patram1.5-7B
2. Accept the access conditions (access is granted straight away).
3. Settings → Access Tokens → create a **Read** token. Keep it secret: never paste it into chat or commit it.

## 3. On the GPU machine

```bash
# check the GPU and that Docker can see it
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# tools
sudo apt-get update && sudo apt-get install -y python3-pip tmux
pip install -U "huggingface_hub[cli]" requests numpy scipy scikit-learn pillow matplotlib

# token: type it here yourself (it stays on this machine)
export HF_TOKEN=hf_xxxxxxxx

# 1. download (~16 GB, includes the vLLM patch and examples)
hf download bharatgenai/Patram1.5-7B --local-dir ./Patram1.5-7B --token $HF_TOKEN

# 2. start the server: bash launch_vllm.sh <gpu_id> <port> <model_dir>
bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B
docker logs -f patram15-vllm-gpu0-$USER      # wait for "Application startup complete" (~2-3 min), then Ctrl+C

# 3. check
curl http://localhost:8000/v1/models          # should list "patram"
python3 ./Patram1.5-7B/examples/vllm_examples.py --url http://localhost:8000 --assets ./Patram1.5-7B/examples/assets
```

Also read `./Patram1.5-7B/vllm_patch/` and `./Patram1.5-7B/examples/` once. They are BharatGen's own reference for
prompts and settings, and may differ from our assumptions.

## 4. Copy our project to the machine

From **your Windows laptop** (PowerShell, in the folder that contains `patram`):

```powershell
scp -r .\patram ubuntu@<VM-IP>:~/patram
```

## 5. Run

```bash
cd ~/patram
python3 -m scripts.smoke_test --url http://localhost:8000          # one invoice: check the reply and parsing
python3 -m scripts.run_patram --data data/gst_synth --out runs/gst_synth.jsonl --backend vllm --limit 5   # 5 docs
# looks right? then the full run inside tmux, so it survives a dropped SSH connection
tmux new -s run
python3 -m scripts.run_patram --data data/gst_synth --out runs/gst_synth.jsonl --backend vllm --workers 16
# detach: Ctrl+B then D.  Re-attach: tmux attach -t run.  The run resumes from the cache if restarted.
```

Then copy the results back to your laptop and **stop the VM**:

```powershell
scp ubuntu@<VM-IP>:~/patram/runs/gst_synth.jsonl .\patram\runs\
```

`python evaluate.py --runs runs/gst_synth.jsonl` then runs on the laptop, without a GPU.

## Fallback: no Docker (Kaggle / Colab / pods)

```bash
pip install torch==2.10.0 torchvision transformers==4.57.6 accelerate einops pillow huggingface_hub
export HF_TOKEN=hf_xxxxxxxx
python -m scripts.run_patram --data data/gst_synth --out runs/gst_synth.jsonl --backend hf
```

- Easiest on Kaggle: `notebooks/run_on_kaggle.ipynb` runs one 4-bit copy on each of the two T4s.
- With `--four-bit`, only the text decoder is compressed; the vision tower stays in half precision (it fails in 4-bit).
- We measured about 13 s per call on a T4 in FP16, and 47 s in emulated BF16, for the same invoice and prompt.
- On T4 GPUs the client loads FP16 (T4 has no BF16) and splits the model over both GPUs unless `--four-bit` is given. Say so in the write-up.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `401` / `403` on download | Accept the conditions on the model page with the same account as the token |
| Docker: `could not select device driver "" with capabilities: [[gpu]]` | Install the NVIDIA Container Toolkit, or pick a GPU image that has it |
| Out of memory at start | The GPU has < 24 GB. Use a bigger one, or the fallback |
| Smoke test prints `NOTE: server returned no log-probabilities` | Fine: the other signals still work; the token-probability signal is reported as unavailable |
| Replies are not JSON | Compare our prompt with BharatGen's `examples/` and adjust `zse/prompts.py` |
