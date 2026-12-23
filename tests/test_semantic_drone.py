"""The converter, checked on a tiny tree with the real v1.1 folder layout."""

import cv2
import numpy as np
import pytest
import typer

from aerial_vit.commands.fetch_data import run_fetch
from aerial_vit.config import load_config
from aerial_vit.data.semantic_drone import (
    AerialSceneDataset,
    block_splits,
    prepare_semantic_drone,
    read_boxes,
)

COLOURS = {"unlabeled": (0, 0, 0), "grass": (0, 102, 0), "person": (255, 22, 96)}


def _object(name, points, deleted=0):
    pts = "".join(f"<pt><x>{x}</x><y>{y}</y></pt>" for x, y in points)
    return (
        f"<object><name>{name}</name><deleted>{deleted}</deleted><polygon>{pts}</polygon></object>"
    )


@pytest.fixture
def sdd(tmp_path):
    base = tmp_path / "src" / "semantic_drone_dataset" / "training_set"
    gt = base / "gt" / "semantic"
    for d in (base / "images", gt / "label_images", gt / "label_me_xml"):
        d.mkdir(parents=True)
    rows = [f"{n}, {r}, {g}, {b}" for n, (r, g, b) in COLOURS.items()]
    (gt / "class_dict.csv").write_text("name, r, g, b\n" + "\n".join(rows) + "\n")
    label = np.full((400, 600, 3), COLOURS["grass"], np.uint8)
    label[100:200, 120:240] = COLOURS["person"]
    people = [
        _object("person", [(120, 100), (180, 100), (180, 200), (120, 200)]),
        _object("person", [(180, 100), (240, 100), (240, 200), (180, 200)]),
        _object("person", [(0, 0), (90, 0), (90, 90)], deleted=1),
        _object("grass", [(0, 0), (600, 0), (600, 400)]),
    ]
    for i in range(6):
        cv2.imwrite(str(base / "images" / f"{i:03d}.jpg"), np.full((400, 600, 3), 90, np.uint8))
        cv2.imwrite(str(gt / "label_images" / f"{i:03d}.png"), label[..., ::-1])
        xml = "<annotation>" + "".join(people) + "</annotation>"
        (gt / "label_me_xml" / f"{i:03d}.xml").write_text(xml)
    return tmp_path / "src"


def test_convert(sdd, tmp_path):
    cfg = load_config("configs/real.yaml").data
    out = tmp_path / "out"
    info = prepare_semantic_drone(sdd, out, cfg, 2, 2, 2, max_side=300)
    assert info["n_scenes"] == 6
    mask = cv2.imread(str(out / "masks" / "000.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (200, 300)
    person, grass = cfg.class_index("person"), cfg.class_index("grass")
    assert mask[75, 90] == person and mask[10, 10] == grass
    # Touching people stay two objects; deleted objects and ground regions are left out.
    boxes = read_boxes(out, "000")
    assert [b["class"] for b in boxes] == [person, person]
    assert [b["bbox"] for b in boxes] == [[60, 50, 90, 100], [90, 50, 120, 100]]
    sample = AerialSceneDataset(out, cfg, info["splits"]["train"], split="train")[0]
    assert sample[0].shape == (3, cfg.image_size, cfg.image_size)


def test_image_without_annotation_is_skipped(sdd, tmp_path):
    next(sdd.rglob("003.xml")).write_bytes(b"\xff\xd8\xff\xe1 a JPEG")
    info = prepare_semantic_drone(
        sdd, tmp_path / "out", load_config("configs/real.yaml").data, 2, 2, 2
    )
    assert info["n_scenes"] == 5


def test_block_splits_keep_neighbours_together():
    names = [f"{i:03d}" for i in range(400)]
    splits = block_splits(names, 280, 40, 80, seed=1337)
    assert {k: len(v) for k, v in splits.items()} == {"train": 280, "val": 40, "test": 80}
    assert len(set().union(*splits.values())) == 400
    owner = {n: k for k, v in splits.items() for n in v}
    for start in range(0, 400, 20):
        assert len({owner[n] for n in names[start : start + 20]}) == 1


def test_missing_real_dataset_is_an_error(tmp_path):
    cfg = load_config("configs/real.yaml")
    with pytest.raises((typer.BadParameter, RuntimeError, FileNotFoundError)):
        run_fetch(cfg, str(tmp_path / "nowhere"), force=True)
