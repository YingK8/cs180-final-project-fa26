# TabletopGen, modified run: every change from the authors' pipeline

Source: github.com/D-Robotics-AI-Lab/TabletopGen, cloned to `repo/`. `git -C repo diff` shows every code edit; the two
new files are `repo/modules/gateway.py` and `repo/modules/mesh_lookup.py`. Each edit is marked `local patch` in the code.

## Models

| Authors' model | Used here | Where |
|---|---|---|
| openai/gpt-4.1, openai/gpt-5 (via OpenRouter) | gpt-5.5 | all chat calls |
| google/gemini-2.5-pro (via OpenRouter) | gemini-4-carbon | VLM steps |
| doubao-seed-1-6-thinking (Volcengine Ark) | gemini-4-carbon | step 6 top-view boxes |
| doubao-seedream-4-0 (Volcengine Ark) | grok-imagine-image-2.0 | scene image, step 2 repair, step 6 top view |
| Hunyuan3D (Tencent Cloud) | none, library meshes | step 3 |

All calls go through the opencode gateway (`modules/gateway.py`): chat to `https://opencode.ai/zen/v1`, images to
`https://opencode.ai/inference/xai/v1/images/{generations,edits}`. The key is read from `OPENCODE_API_KEY` at call time
and is not written to any file. Every call is timed into `runs/scene_<id>/calls.jsonl`.

seedream-5.5 was the first choice. The gateway refused it ("Every provider serving this model trains on request
data"); gemini-nano-banana-3 and gpt-image-2.5-sunburst refused the request format ("ModelProtocolUnsupported").
Grok Imagine passed one text-to-image, one single-image edit and one two-image edit test (0.04 dollars an image).

## Claude CLI for chat and vision (after the opencode balance ran out)

With `TTG_USE_CLAUDE_CLI=1`, every chat and VLM call goes to `claude -p --model claude-opus-5-5` instead of the gateway
(`claude_chat_client` in `modules/gateway.py`). Images in a message are written to a temp folder and Claude reads them
with its Read tool; JSON mode is asked for in the prompt. Image generation (scene image, step 2 repair, step 6 top view)
cannot go through Claude and still needs the gateway.

## Pipeline

- **Step 3, meshes.** No Seedream redraw and no Hunyuan3D. Each object takes the first usable mesh of its class from
  the project's MesaTask library (`.kaggle-outputs/mesatask-mesh-library`, 180 classes, 1122 GLBs), skipping the
  project's 7 hidden models. One added gpt-5.5 call per scene maps detected names to library classes. The library has no
  table, so the main object is a plain box-and-legs mesh. Library GLBs are z-up and are turned y-up, the orientation
  step 4 expects from Hunyuan3D.
- **Step 2, repair retries.** The authors loop until a repair succeeds; here it retries once, then fails the scene.
- **Step 5, rotation.** Runs in the same Python environment, not a second conda environment.
- **Step 6, top-view boxes.** One prompt line states the box format (x_min y_min x_max y_max, 0 to 1000), which
  Doubao returns natively and the stand-in model must be told.
- **Isaac Sim.** Not run.

## Environment

- Apple M1 Pro CPU, no CUDA; one uv venv (`env/`, Python 3.10, torch 2.6.0 CPU, numpy below 2).
- SAM 2 and Grounding DINO without their CUDA extensions; PyTorch3D 0.7.8 built from source (4 min 24 s, setup only).
- Weights download into `cache/`.

## Bug fixes to the authors' code

- `text2img.py` called `setup_openai_client()` without its arguments.
- The proxy is passed as "" instead of None, because step 5 puts it on a command line.

## Environment fixes

- SciPy 1.15.3 failed to load on this macOS (`__DATA/__thread_bss` zero-fill error); SciPy 1.14.1 loads.
- The SAM 2.1, Grounding DINO and BiRefNet weights were deleted when the disk filled and are downloaded again from their
  official release URLs.

## Incidents

- The opencode balance ran out (HTTP 402) at scene 3's step 1, after the 3 scene images had been generated.
- One early request reached Volcengine's real endpoint with the placeholder key "from-env", before `text2img.py` was
  patched. It was rejected (401). The real key was not sent; the image prompt for scene 1 was in the request body.

## Running

`run_all.sh` runs the three prompts in order, with a watchdog that stops the run when free disk falls below 1.5 GB.
`run_scene.py <id> "<prompt>"` runs one scene and skips stages already in `runs/scene_<id>/stages.json`.
