"""Run TabletopGen (patched, see repo/modules/gateway.py and mesh_lookup.py) for one prompt and time every stage.

    cd repo && ../env/bin/python ../run_scene.py <scene id> "<prompt>" [last stage to run, e.g. 0_text2img]

Writes ../runs/scene_<id>/stages.json ({stage: seconds}) and calls.jsonl (one line per API call); a stage already in
stages.json is skipped, so a run that died can be resumed.
"""
import json
import os
import sys
import time
from pathlib import Path

scene_id, prompt = int(sys.argv[1]), sys.argv[2]
last_stage = sys.argv[3] if len(sys.argv) > 3 else None
ROOT = Path(__file__).resolve().parent
run_dir = ROOT / "runs" / f"scene_{scene_id}"
run_dir.mkdir(parents=True, exist_ok=True)
os.environ["TTG_CALL_LOG"] = str(run_dir / "calls.jsonl")
os.chdir(ROOT / "repo")
sys.path.insert(0, str(ROOT / "repo"))

stages_file = run_dir / "stages.json"
stages = json.loads(stages_file.read_text()) if stages_file.exists() else {}
image_path = ROOT / "repo" / "scene_image" / f"scene_image_{scene_id}.png"


def text2img():
    import text2img as T
    scene_prompt = T.generate_scene_prompt(prompt)
    (run_dir / "image_prompt.txt").write_text(scene_prompt)
    return T.generate_scene_image_with_seedream(scene_prompt, str(image_path.parent), "from-env", prompt, scene_id) is not None


def pipeline_stages():
    import pipeline as P
    scene_dir = P.get_scene_dir(scene_id)
    if not os.path.exists(os.path.join(scene_dir, "comfy_image", "scene_image.png")):
        P.setup_scene_directories(scene_id, str(image_path))
    return [("1_asset_images", lambda: P.step1_get_asset_image(scene_dir)),
            ("2_inpaint_occluded", lambda: P.step2_inpaint_occlusion(scene_dir)),
            ("3_mesh_lookup", lambda: P.step3_generate_3d_models_api(scene_dir)),
            ("4_canonicalisation", lambda: P.step4_coordinate_canonicalization(scene_dir)),
            ("5_rotation", lambda: P.step5_rotation_estimation(scene_dir)),
            ("6_position", lambda: P.step6_position_estimation(scene_dir)),
            ("7_assemble_glb", lambda: P.step7_glb_scene(scene_dir, scene_id))]


def run(name, step):
    if name not in stages:
        os.environ["TTG_STAGE"] = name
        started = time.time()
        if not step():
            sys.exit(f"stage {name} failed after {time.time() - started:.1f} s")
        stages[name] = round(time.time() - started, 2)
        stages_file.write_text(json.dumps(stages, indent=2))
        print(f"== {name}: {stages[name]} s", flush=True)
    if name == last_stage:
        sys.exit(0)


run("0_text2img", text2img)
for name, step in pipeline_stages():
    run(name, step)
