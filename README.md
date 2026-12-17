# GenTexLab — Benchmarking Generative Models for Text-to-Texture Synthesis

[![CI](https://github.com/AdityaShekhawat0504/GenTexLab/actions/workflows/ci.yml/badge.svg)](https://github.com/AdityaShekhawat0504/GenTexLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

GenTexLab is a research-oriented framework for evaluating generative AI models for texture synthesis. It enables reproducible benchmarking of models such as Stable Diffusion using custom metrics designed for real-world 3D applications, including seamless tiling and frequency artifacts.


## Results

One Stable Diffusion run (`20260429-130504-real-diffusion-run`): 3 materials × 3 samples at 512×512. All scores are 0–1, higher is better. Full write-up with every metric and the tiled previews: [report](report/Benchmarking_Generative_Models_for_Text_to_Texture_Synthesis.md) ([PDF](report/Benchmarking_Generative_Models_for_Text_to_Texture_Synthesis.pdf)).

| Material | Composite | CLIP | Seam | Tiling | FFT | Stability |
|---|---|---|---|---|---|---|
| Wood | **0.663** | 0.326 | 0.919 | 0.885 | 0.548 | 0.870 |
| Stone | 0.615 | 0.302 | 0.829 | 0.780 | 0.730 | 0.736 |
| Metal | 0.587 | 0.267 | 0.804 | 0.748 | 0.684 | 0.745 |
| **Overall** | 0.622 | 0.298 | 0.851 | 0.804 | 0.654 | 0.784 |

This is a single model on a small sample, so it shows how the benchmark works rather than ranking models.

## Example Outputs

### Wood Texture

![wood](assets/wood.png)

### Metal Texture

![metal](assets/metal.png)

### Stone Texture

![stone](assets/stone.png)

## What It Does

- Runs benchmark experiments from JSON or YAML configs
- Supports multiple generator backends through a shared interface
- Ships with a deterministic procedural baseline for local validation
- Integrates Diffusers-based Stable Diffusion and SDXL pipelines when dependencies are installed
- Evaluates outputs with semantic, seamlessness, tiling, frequency, and stability metrics
- Saves generated assets, structured metrics, summaries, and recommendations
- Exposes a Streamlit dashboard for browsing results and model rankings
- Builds a PDF report titled `Benchmarking Generative Models for Text-to-Texture Synthesis`

## Key Findings

- Stable Diffusion produces visually realistic textures but does not guarantee seamless tiling
- Wood textures show higher stability and tiling consistency compared to metal
- Prompt engineering ("seamless") improves results but does not eliminate artifacts
- Significant prompt sensitivity observed for complex materials such as stone

## Engineering Challenges & Solutions

- Stable Diffusion safety checker falsely flagged texture prompts, resulting in black outputs → disabled for texture-only workflow
- Apple MPS backend produced degenerate images in float16 → switched to float32 for correct inference
- Initial runs produced misleadingly perfect metrics → validated via pixel statistics and reran experiments
- Added tiled texture previews and improved dashboard/report outputs for better evaluation

## Repository Layout

```text
gentexlab/               # the Python package
├── models/              # model adapters and inference backends
├── prompts/             # structured prompt templates and category logic
├── evaluation/          # seam, tiling, FFT, CLIP and stability metrics
├── experiments/         # config schema, runner, recommendations
├── cli.py               # `run` and `report` commands
└── reporting.py         # markdown/PDF report builder
dashboard/               # Streamlit app
configs/                 # sample experiment configurations
report/                  # generated report and its figures
tests/                   # unit tests
results/                 # experiment outputs (gitignored, created on each run)
```

## Quick Start

1. Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .                 # core: procedural baseline, metrics, reports
pip install -e ".[diffusion]"    # + Stable Diffusion / SDXL (PyTorch, Diffusers)
pip install -e ".[dashboard]"    # + Streamlit dashboard
```

`requirements.txt` installs everything at once.

2. Run a benchmark:

```bash
python3 -m gentexlab.cli run configs/sample_experiment.json
```

3. Generate a report for the latest run:

```bash
python3 -m gentexlab.cli report
```

4. Launch the dashboard:

```bash
streamlit run dashboard/streamlit_app.py
```

5. Run the lightweight validation suite:

```bash
python3 -m unittest discover -s tests
```

## Experiment Config

GenTexLab accepts JSON directly and YAML when `PyYAML` is installed.

```json
{
  "experiment_name": "texture-benchmark",
  "models": [
    "procedural-baseline",
    "stable-diffusion",
    "sdxl"
  ],
  "prompt_categories": ["wood", "metal", "fabric", "stone", "plastic"],
  "num_samples": 3,
  "metrics": ["clip_score", "seam_score", "tiling_score", "fft_score", "stability_score"],
  "seed": 42,
  "width": 512,
  "height": 512
}
```

## Notes On Dependencies

- `procedural-baseline` runs without PyTorch or Diffusers and is useful for validating the experiment stack end to end.
- `stable-diffusion`, `sdxl`, and `sdxl-turbo` require `torch`, `diffusers`, and compatible runtime acceleration.
- `clip_score` uses CLIP through `transformers` and `torch` when available. If CLIP dependencies are missing, the metric is marked unavailable instead of failing the run.
- The frequency and tiling metrics include pure-Python fallbacks so the framework can still run in constrained environments.

## Reproducibility

- Experiment identity is derived from config plus a timestamped run directory
- Seeds are deterministic across model, prompt, and sample index
- Metrics, recommendations, manifests, and summary artifacts are stored with each experiment
- Report generation reads directly from structured experiment outputs and copies its example images into `report/figures/`
- CI runs lint, the unit tests and a full procedural benchmark on every push

## License

MIT. See [LICENSE](LICENSE).
