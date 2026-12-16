---
library_name: transformers
license: mit
pipeline_tag: image-text-to-text
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
language:
  - en
  - zh
tags:
  - nex-n3
  - semiconductor
  - ic-design
  - eda
---

<p align="center">
  <img src="https://huggingface.co/nex-agi/Nex-N2.6/resolve/main/assets/nex-logo.svg" alt="Nex-AGI" width="160" />
</p>

<h1 align="center">Nex-N3-IC</h1>

<p align="center">
  💻 <a href="https://github.com/sii-nex/Nex-N3-IC">GitHub</a>&nbsp; · &nbsp;
  🤗 <a href="https://huggingface.co/nex-agi/Nex-N3-IC">Hugging Face</a>&nbsp; · &nbsp;
  🤖 <a href="https://modelscope.cn/models/nex-agi/Nex-N3-IC">ModelScope</a>&nbsp; · &nbsp;
  🌐 <a href="https://nex-agi.com/">Website</a>
</p>

Nex-N3-IC is a multimodal agentic model from Nex-AGI, built on [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) for the semiconductor industry. Engineered to drive circuit simulators and EDA tools in long-horizon workflows, it supports analog circuit design, digital design and verification, physical design, computational lithography (OPC), and chip testing.

## Highlights

- 🔌 **Analog circuit design:** Nex-N3-IC scored 90.0 on Analog Design Bench and 53.7 on AnalogPortBench, up from 77.3 and 25.9 for the base model, DeepSeek-V4.1-Flash-1017. Its AnalogPortBench score equals the upstream-reported scores of GPT-6.1 Sol and Claude Opus 5.5.
- 🧩 **Digital design and verification:** Nex-N3-IC scored 93.5 on HWE-Bench v1.1 and 88.1 on CVDP Verified, up from 92.6 and 86.9 for the base model.
- 🗺️ **Physical design:** Nex-N3-IC scored 92.7 on PostEDA-Bench and 96.7 on PDAgent-Bench QA, up from 86.8 and 93.7 for the base model.

## Performance

| Domain | Benchmark | [Nex-N3-IC](https://huggingface.co/nex-agi/Nex-N3-IC) | [Nex-N3-IC-Flash](https://huggingface.co/nex-agi/Nex-N3-IC-Flash) | Qwen3.8-Flash-Next | GLM-5.3 | DeepSeek-V4.1-Flash-1017 | Kimi-K3.1-Pro | GPT-6.1 Sol | Claude Opus 5.5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Analog IC | Analog Design Bench<sup><a href="#benchmark-note-1">1</a></sup> | 90.0 | 81.3 | 36.0 | 32.7 | 77.3 | 88.0 | 90.0 | 97.3 |
| Analog IC | AnalogPortBench<sup><a href="#benchmark-note-2">2</a></sup> | 53.7 | 35.2 | 18.5 | 18.5 | 25.9 | 50.0 | 53.7 | 53.7 |
| Digital IC | CVDP Verified<sup><a href="#benchmark-note-3">3</a></sup> | 88.1 | 85.4 | 82.8 | 83.3 | 86.9 | 87.4 | 89.3 | — |
| Digital IC | HWE-Bench v1.1<sup><a href="#benchmark-note-4">4</a></sup> | 93.5 | 90.2 | 89.5 | 90.4 | 92.6 | 92.6 | 97.1 | 99.0 |
| Physical design | PostEDA-Bench<sup><a href="#benchmark-note-5">5</a></sup> | 92.7 | 92.8 | 71.0 | — (text-only) | 86.8 | 91.7 | 89.7 | — |
| Physical design | PDAgent-Bench QA<sup><a href="#benchmark-note-6">6</a></sup> | 96.7 | 93.8 | 89.5 | — (text-only) | 93.7 | 95.9 | 96.8 | — |

<p id="benchmark-note-1"><sup>1</sup> <b>Analog Design Bench:</b> Codex harness, 4-hour limit per attempt, 32K output tokens per request, 200K context. Temperature 1.0, top_p 0.95, reasoning effort <code>max</code> (<code>xhigh</code> for Qwen-based models).</p>
<p id="benchmark-note-2"><sup>2</sup> <b>AnalogPortBench:</b> Pass rate over all 54 problems, simulated with ngspice-47 and the SKY130 PDK. GPT-6.1 Sol and Claude Opus 5.5 scores are from the upstream paper at medium reasoning effort. Other models use their highest reasoning effort with 96K output tokens.</p>
<p id="benchmark-note-3"><sup>3</sup> <b>CVDP Verified:</b> From the <a href="https://chipagents.ai/research/open-rtl-benchmarks">ChipAgents open RTL benchmarks</a>, evaluated with the Codex harness.</p>
<p id="benchmark-note-4"><sup>4</sup> <b>HWE-Bench v1.1:</b> Codex harness, 2-hour limit per task, 256K context, 128K output tokens.</p>
<p id="benchmark-note-5"><sup>5</sup> <b>PostEDA-Bench:</b> Up to 200 turns, 96K output tokens, 256K context.</p>
<p id="benchmark-note-6"><sup>6</sup> <b>PDAgent-Bench QA:</b> Curated 133-question open subset with disambiguated prompts and corrected reference rubrics. All models are judged by gpt-6.1-sol.</p>

## Usage

### Deployment

The command below was tested on one node with 8 × H200 GPUs and vLLM 0.33.0. For best results, apply the patch in [`vllm_patch/`](vllm_patch/sitecustomize.py) by adding the directory to `PYTHONPATH`.

```bash
export PYTHONPATH=/path/to/Nex-N3-IC/vllm_patch
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_DISABLED_KERNELS=HummingFP8ScaledMMLinearKernel,MarlinFP8ScaledMMLinearKernel
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900
export NCCL_CUMEM_HOST_ENABLE=0

vllm serve /path/to/Nex-N3-IC \
  --served-model-name Nex-N3-IC \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --engram-config '{"cpu_offload": true, "dp_shared_memory": true}' \
  --max-model-len 262144 \
  --compilation-config.cudagraph_decoder_replay=false \
  --host 0.0.0.0 \
  --port 8000
```

The `--engram-config` setting keeps the Engram embedding tables in host memory and shares one copy across the 8 data-parallel ranks.

### Recommended settings

- `temperature`: 1.0
- `top_p`: 0.95
- `top_k`: 40
- Maximum context length: 256K tokens (262,144)

### Reasoning effort

Nex-N3-IC uses thinking mode by default. `reasoning_effort` accepts `low`, `high`, `max`, or an integer from 1 to 100. The default is `high`. Our evaluations use `max`.

## License & Citation

Nex-N3-IC is released under the [MIT License](LICENSE).

```bibtex
@misc{nex_n3_ic,
  title        = {Nex-N3-IC},
  author       = {{Nex-AGI}},
  year         = {2026},
  howpublished = {\url{https://github.com/sii-nex/Nex-N3-IC}}
}
```
