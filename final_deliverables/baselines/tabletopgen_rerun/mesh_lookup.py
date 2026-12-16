"""Local patch (not the authors'): step 3 without mesh generation.

Each segmented object takes an existing mesh from the project's MesaTask mesh library (library.json: {class: [{uid,
size}]}, meshes.zip: {uid}.glb, z up, as grant_experiments/src/tablefill/meshes.py reads them). One LLM call maps the
detected class names to library classes. The library has no table: the main object is a plain box-and-legs table.
The mesh is written y up into tex_mesh/, where step 4 expects Hunyuan3D's output.
"""
import io
import json
import os
import zipfile

import numpy as np
import trimesh

from modules.gateway import chat_client

LIBRARY_DIR = os.environ.get("TTG_MESH_LIBRARY", "/Users/meli/Desktop/Kevin/UCB/cs180/final/.kaggle-outputs/mesatask-mesh-library")
# grant_experiments/assets/hidden_models.json on branch demo-ui-yoko: models the project never uses
HIDDEN = {"7c6212148a5447b88643876ec12276b7", "d176ae81220648098ec51903c57ee934", "1f7697a35c1c465596c1d1f6ab9d6245",
          "9ad530d2942a4a53b3469346baf1974b", "2e5243eb355c4b0c90aed7281e93d5a6", "5db076cf3ef249b99bc14b0e397c497d",
          "09f1844c59c64c8eb213bd2f75f7d0f0"}
Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # undone by step 4.1's x90


def usable_library():
    index = json.load(open(os.path.join(LIBRARY_DIR, "library.json")))
    usable = {name: [e["uid"] for e in models if e["uid"] not in HIDDEN and min(e["size"]) > 0] for name, models in index.items()}
    return {name: uids for name, uids in usable.items() if uids}


def map_classes(detected, library_classes):
    """{detected class: library class}, by one LLM call; names that already match skip the question."""
    mapping = {name: name.strip().lower().replace(" ", "_") for name in detected}
    mapping = {name: key for name, key in mapping.items() if key in library_classes}
    asked = [name for name in detected if name not in mapping]
    if asked:
        prompt = ("Map each object name to the closest class from the list of available 3D model classes. Always pick one, the "
                  "most similar in shape if none is the same thing. Answer with a JSON object {object name: class} only.\n"
                  f"Object names: {json.dumps(asked)}\nAvailable classes: {json.dumps(sorted(library_classes))}")
        reply = chat_client().chat.completions.create(model="openai/gpt-4.1", messages=[{"role": "user", "content": prompt}],
                                                      response_format={"type": "json_object"})
        answer = json.loads(reply.choices[0].message.content)
        for name in asked:
            if answer.get(name) not in library_classes:
                raise ValueError(f"no library class for {name!r}: {answer.get(name)!r}")
            mapping[name] = answer[name]
    return mapping


def plain_table():
    """A 1.2 x 0.6 x 0.75 table, z up: a top and four legs. Step 5 scales it per axis to the VLM's size."""
    parts = [trimesh.creation.box([1.2, 0.6, 0.04], trimesh.transformations.translation_matrix([0, 0, 0.73]))]
    for x in (-0.55, 0.55):
        for y in (-0.25, 0.25):
            parts.append(trimesh.creation.box([0.06, 0.06, 0.71], trimesh.transformations.translation_matrix([x, y, 0.355])))
    table = trimesh.util.concatenate(parts)
    table.visual.vertex_colors = [150, 111, 70, 255]
    return table


def lookup_meshes(segmentation_json_path, output_dir):
    seg = json.load(open(segmentation_json_path))
    main_object = seg.get("main_object")
    mesh_dir = os.path.join(output_dir, "tex_mesh")
    os.makedirs(mesh_dir, exist_ok=True)
    library = usable_library()
    archive = zipfile.ZipFile(os.path.join(LIBRARY_DIR, "meshes.zip"))
    mapping = map_classes(sorted({o["class_name"] for o in seg["objects"] if o["class_name"] != main_object}), set(library))
    picks = {}
    for obj in seg["objects"]:
        name = os.path.splitext(os.path.basename(obj["image_path"]))[0]
        if obj["class_name"] == main_object:
            mesh, picks[name] = plain_table(), {"library_class": None, "uid": None, "note": "plain box-and-legs table"}
        else:
            uid = library[mapping[obj["class_name"]]][0]   # ponytail: the class's first model; pick by size once one is known
            mesh = trimesh.load(io.BytesIO(archive.read(f"{uid}.glb")), file_type="glb", force="scene")
            picks[name] = {"library_class": mapping[obj["class_name"]], "uid": uid}
        mesh.apply_transform(Z_UP_TO_Y_UP)
        obj["glb_path"] = os.path.join(mesh_dir, f"{name}.glb")
        mesh.export(obj["glb_path"])
    json.dump(picks, open(os.path.join(output_dir, "mesh_lookup.json"), "w"), indent=2)
    json.dump(seg, open(os.path.join(output_dir, "segmentation_result_final.json"), "w"), indent=4, ensure_ascii=False)
    return seg


if __name__ == "__main__":   # self-check, no API call
    library = usable_library()
    assert "teapot" in library and not HIDDEN & {u for uids in library.values() for u in uids}
    assert map_classes(["teapot", "Table Lamp"], set(library)) == {"teapot": "teapot", "Table Lamp": "table_lamp"}
    teapot = trimesh.load(io.BytesIO(zipfile.ZipFile(os.path.join(LIBRARY_DIR, "meshes.zip")).read(library["teapot"][0] + ".glb")),
                          file_type="glb", force="scene")
    before = teapot.extents.copy()
    teapot.apply_transform(Z_UP_TO_Y_UP)
    assert np.allclose(teapot.extents, before[[0, 2, 1]]), (before, teapot.extents)   # height now along y
    assert np.allclose(plain_table().extents, [1.2, 0.6, 0.75])
    print("ok", len(library), "classes")
