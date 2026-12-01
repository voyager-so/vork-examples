"""Generate the five three-second Fable character scenes."""

import json
from pathlib import Path

import char1
import char2
import char3
import char4
import char5
from kit import DUR, FPS, character_nodes

RESOLUTION = [960, 540]
CHARACTERS = {
    "human": char1,
    "alien": char2,
    "dragon": char3,
    "robot": char4,
    "beast": char5,
}


def stage_nodes():
    floor_material = {
        "program": "std/openpbr",
        "inputs": {"base_color": [0.32, 0.33, 0.36], "specular_roughness": 0.6},
    }
    return [
        {
            "name": "stage_cam",
            "type": "camera",
            "translation": [1.2, 1.6, 7.6],
            "target": [0, 1.0, 0],
        },
        {
            "name": "stage_key",
            "type": "light",
            "shape": "sun",
            "color": [1.0, 0.86, 0.72],
            "energy": 4.0,
            "angle": 0.03,
            "translation": [4, 6, 6],
            "target": [0, 1, 0],
        },
        {
            "name": "stage_rim",
            "type": "light",
            "shape": "sun",
            "color": [0.6, 0.75, 1.0],
            "energy": 2.5,
            "angle": 0.03,
            "translation": [-6, 4, -2.5],
            "target": [0, 1, 0],
        },
        {
            "name": "stage_env",
            "type": "light",
            "shape": "environment",
            "color": [0.75, 0.82, 1.0],
            "energy": 0.25,
        },
        {
            "name": "stage_floor",
            "type": "mesh",
            "geometry": {"std": "grid", "size": [40, 40]},
            "materials": [floor_material],
        },
        {
            "name": "stage_wall",
            "type": "mesh",
            "geometry": {"std": "box", "size": [40, 20, 0.2]},
            "translation": [0, 10, -5],
            "materials": [floor_material],
        },
    ]


def main():
    generated = Path(__file__).resolve().parents[1] / "generated"
    generated.mkdir(exist_ok=True)
    for name, character in CHARACTERS.items():
        scene = {
            "version": 2,
            "render": {
                "resolution": RESOLUTION,
                "fps": FPS,
                "duration": DUR,
                "camera": "stage_cam",
            },
            "nodes": stage_nodes() + character_nodes(character.r, character.b, character.pose),
        }
        path = generated / f"{name}.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(scene, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        print(f"Wrote generated/{path.name}")


if __name__ == "__main__":
    main()
