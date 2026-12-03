# Text prompts

`stackgen/prompt.py` turns a sentence ("a stick bug made of chairs and lamps") into a target silhouette
plus a structured build request. Owner: prompt agent. Tests: `python tests/test_prompt.py`
(`STACKGEN_GPU_TESTS=1` adds an end-to-end GPU run).

```
python -m stackgen.prompt "a stick bug made of chairs and lamps" [more prompts ...] \
    [--seed 0] [--n 8] [--steps 4] [--simplify] [--no-llm] [--height-m 2.0] [--parse-only]
```

Default output root `data/stackgen/targets/` (a relative `--out` resolves against the repo root). Several
prompts in one call load each model once. Deterministic given `--seed` (seeds `seed*1000 + i`).

Per prompt, `<out>/<slug>/` holds:

| file | content |
|---|---|
| `target.png` | the mask: black (0) = material, white (255) = empty, **bottom row = ground**, square pixels, tight crop with a small margin on top/left/right. Raw mask unless `--simplify`. |
| `target_raw.png`, `target_simplified.png` | both variants, always written |
| `candidates.png` | all candidates (generated image above, cleaned mask below, score), chosen one boxed in red |
| `chosen_raw.png` | the chosen generated image |
| `request.json` | `request` {subject, objective, categories, counts, height_m, notes}, `real_person`, `parser` (method, raw LLM output, fixes), `target` (size, aspect, role), `buildability` (+ `buildability_simplified`), `image` (model, revision, prompt, seeds, per-candidate scores), timing, VRAM, versions |

## Models (all under `data/stackgen/models/`, `HF_HOME` forced there)

- **Text to image: `stabilityai/sdxl-turbo`** fp16, 4 steps, guidance 0, 512 px. About 0.25 s per image,
  about 2 s per prompt for 8 candidates including clean-up and scoring. 9.1 GB peak VRAM (with the CLIP scorer).
- **Scorer: `openai/clip-vit-large-patch14`** (the only OpenAI CLIP repo with safetensors).
- **Parser: `Qwen/Qwen2.5-3B-Instruct`** bf16, greedy, few-shot strict JSON. 6.4 GB VRAM, 1 to 2 s per prompt.
  It is loaded first, then unloaded before the image model loads, so the two never share the GPU.

## How a silhouette is chosen

Prompt template: `a solid black silhouette of {subject}, side view, full body, standing, centered, black shape
on plain white background, flat vector icon, no shadow, high contrast`.

Clean-up: Otsu threshold (inverted if the background is dark), remove a full-width ground band, a thin ground
pad and ground-hugging strips, keep the largest component (plus small bits inside its bounding box),
fill holes under 2% of the area, snap feet within 2.5% of the ground down to it, crop.

Score = mean of 100 x CLIP cosine between the cleaned mask and `a black silhouette of a {s}`,
`a silhouette of a {s}` and `a {s}`, minus penalties for grey or colour pixels, a large second component,
a subject clipped by the frame, floating material, implausible fill, no ground contact, and a centre of
mass that is not over the ground-contact span (exact formula in `request.json` -> `image.selection`).

## Buildability report (pixels; metres too when `height_m` is known)

- `direct_support_frac`: material with material or ground directly below it.
- `column_support_frac` / `overhang_frac`: material with (without) an unbroken column down to the ground.
  Anything in the overhang needs bridging or cantilever.
- `floating_frac`: material in components that do not touch the ground (impossible to build).
- `thinnest_feature_px`: 5th percentile of local thickness (largest inscribed disk); also `min_` and `median_`,
  and `thin_frac_lt_4pct_height`.
- `ground_contacts`, `ground_contact_spans_px`, `com_over_base`, `com_margin_px`: a 2-D tipping check.

`simplify(mask, min_width_px=None)` (default min width 4% of the height): drops short thin spurs (whiskers,
fur, grass), thickens remaining thin features to the min width along their medial ridge, closes narrow slits,
drops floating parts, then fills small or thin holes and re-crops.

## Parsing rules

- `objective` is `height` only for superlatives (tallest, highest, as tall as possible). For a `height`
  request the silhouette is only a loose guide (`target.role = "guide"`).
- `categories`: the PartNet categories, or `["all"]` when the sentence names no materials. The LLM's JSON
  is validated: names are mapped through the keyword dictionary (Sofa -> Chair), unknown names are dropped,
  categories are reset to `all` when the text names no materials, and when the keyword parser understood
  every material word its list wins over the LLM's. Counts are kept only if the number appears in the
  text. A height written in the text overrides the LLM's arithmetic.
- No LLM (`--no-llm`, or load failure): a deterministic keyword parser with groups (kitchen, furniture,
  office, appliances, ...), plurals, number words, units, and fuzzy matching for typos after "made of".
- Real people: the name never reaches the image model. "X waving" is drawn as "person waving",
  "X's hiding spot" as "hiding spot", and a bare name as a generic standing person. This is recorded in
  `real_person` and `notes`.
