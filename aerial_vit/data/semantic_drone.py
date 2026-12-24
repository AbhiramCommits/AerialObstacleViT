"""Aerial scene dataset + taxonomy remapping + data manifest.

Two sources feed the same on-disk layout:

* **Semantic Drone Dataset** (primary).  ``prepare_semantic_drone`` reads the
  official ``class_dict.csv`` and its colour-coded label images, remaps the 20+
  native classes onto the canonical 8-class taxonomy in ``configs/taxonomy.yaml``,
  and writes canonical index PNGs.
* **Synthetic scenes** (``synthetic.py``), written directly in canonical form.

Both land in the layout::

    <root>/images/<name>.png     RGB
    <root>/masks/<name>.png      uint8 canonical indices
    <root>/boxes/<name>.json     [{"class": int, "bbox": [x0,y0,x1,y1]}, ...]
    <root>/meta/<name>.json      per-scene statistics / degradation tags
    <root>/splits.json           {"train": [...], "val": [...], "test": [...]}

``AerialSceneDataset`` yields ``(image, mask, boxes, meta)`` where ``boxes`` is an
``(N, 5)`` float tensor ``[x1, y1, x2, y2, class]`` and ``meta`` carries the
derived binary ``landing_zone`` mask.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from xml.etree import ElementTree

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from aerial_vit.config import ARTIFACTS_DIR, REPO_ROOT, Config, DataCfg
from aerial_vit.data.synthetic import PALETTE
from aerial_vit.data.transforms import build_eval_transform, build_train_transform
from aerial_vit.utils.logging import get_logger

log = get_logger("aerialvit.data")

MANIFEST_NAME = "data_manifest.json"


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #


def manifest_path(cfg: Config) -> Path:
    return default_manifest_path(cfg)


def default_manifest_path(cfg: Config | None = None) -> Path:
    if cfg is None:
        return ARTIFACTS_DIR / MANIFEST_NAME
    base = Path(cfg.run.out_dir)
    if not base.is_absolute():
        base = Path.cwd() / base
    return base / MANIFEST_NAME


def load_manifest(path: str | Path | None = None, cfg: Config | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_manifest_path(cfg)
    if not p.exists():
        raise FileNotFoundError(
            f"No data manifest at {p}. Run `python scripts/fetch_data.py --config configs/smoke.yaml` first."
        )
    manifest = json.loads(p.read_text())
    if manifest.get("root"):
        manifest["root"] = str(resolve_manifest_root(manifest["root"]))
    return manifest


def resolve_manifest_root(root: str | Path) -> Path:
    """Resolve a manifest ``root``; relative roots are relative to the repo root."""
    root = Path(root)
    return root if root.is_absolute() else (REPO_ROOT / root).resolve()


def portable_manifest_root(root: str | Path) -> str:
    """Store roots inside the repo as repo-relative POSIX paths so manifests are portable."""
    root = Path(root)
    if root.is_absolute():
        try:
            return root.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            return str(root)
    return root.as_posix()


def build_manifest(
    root: str | Path,
    cfg: DataCfg,
    source: str,
    splits: dict[str, Sequence[str]],
    image_size: int | tuple[int, int],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan a prepared dataset root and summarise it into a manifest dict."""
    root = Path(root)
    per_class_pixels = np.zeros(cfg.num_classes, np.int64)
    per_class_instances = np.zeros(cfg.num_classes, np.int64)
    per_split_instances: dict[str, dict[str, int]] = {}
    sizes: list[tuple[int, int]] = []

    for split, names in splits.items():
        split_counts = {c: 0 for c in cfg.classes}
        for name in names:
            mask = cv2.imread(str(root / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(root / "masks" / f"{name}.png")
            sizes.append((int(mask.shape[0]), int(mask.shape[1])))
            idx = np.where((mask >= 0) & (mask < cfg.num_classes), mask, 0).ravel()
            per_class_pixels += np.bincount(idx, minlength=cfg.num_classes)[: cfg.num_classes]
            for inst in read_boxes(root, name):
                cls = int(inst["class"])
                if 0 <= cls < cfg.num_classes:
                    per_class_instances[cls] += 1
                    split_counts[cfg.classes[cls]] += 1
        per_split_instances[split] = split_counts

    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    total_px = int(per_class_pixels.sum()) or 1
    px_frac = {c: round(float(per_class_pixels[j]) / total_px, 6) for j, c in enumerate(cfg.classes)}

    # Rare classes: defined from *measured* statistics, never guessed.
    # A class is rare when it covers less than `rare_pixel_threshold` of all
    # pixels, or when it *has instance annotations* but fewer than
    # `rare_instance_threshold` of them across the whole dataset.  Classes that
    # are only ever painted as regions (roads, grass, water) have no instance
    # annotations at all, so the instance rule does not apply to them.
    instance_threshold = cfg.rare_instance_threshold
    rare_classes = [
        c
        for c in cfg.classes
        if c != "background"
        and (
            px_frac[c] < cfg.rare_pixel_threshold
            or (
                per_class_instances[cfg.classes.index(c)] > 0
                and per_class_instances[cfg.classes.index(c)] < instance_threshold
            )
        )
    ]

    manifest: dict[str, Any] = {
        "source": source,
        "root": str(root),
        "n_train": len(splits.get("train", [])),
        "n_val": len(splits.get("val", [])),
        "n_test": len(splits.get("test", [])),
        "classes": list(cfg.classes),
        "landable_classes": list(cfg.landable_classes),
        "num_classes": cfg.num_classes,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "native_image_size": [int(sizes[0][0]), int(sizes[0][1])] if sizes else [0, 0],
        "per_class_pixels": {c: int(per_class_pixels[j]) for j, c in enumerate(cfg.classes)},
        "per_class_pixel_fraction": px_frac,
        "per_class_instances": {c: int(per_class_instances[j]) for j, c in enumerate(cfg.classes)},
        "per_split_instances": per_split_instances,
        "rare_classes": rare_classes,
        "rare_definition": {
            "pixel_fraction_below": cfg.rare_pixel_threshold,
            "dataset_instances_below": cfg.rare_instance_threshold,
            "note": "instance rule applies only to classes that carry instance annotations",
        },
        "instance_classes": [
            c for j, c in enumerate(cfg.classes) if per_class_instances[j] > 0
        ],
        "splits": {k: list(v) for k, v in splits.items()},
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = dict(manifest)
    if out.get("root"):
        out["root"] = portable_manifest_root(out["root"])
    p.write_text(json.dumps(out, indent=2) + "\n")
    return p


# --------------------------------------------------------------------------- #
# Box / meta IO
# --------------------------------------------------------------------------- #


def read_boxes(root: str | Path, name: str) -> list[dict[str, Any]]:
    p = Path(root) / "boxes" / f"{name}.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    return [d for d in data if d.get("bbox")]


def read_meta(root: str | Path, name: str) -> dict[str, Any]:
    p = Path(root) / "meta" / f"{name}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def write_splits(root: str | Path, splits: dict[str, Sequence[str]]) -> Path:
    p = Path(root) / "splits.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: list(v) for k, v in splits.items()}, indent=1) + "\n")
    return p


def read_splits(root: str | Path) -> dict[str, list[str]]:
    p = Path(root) / "splits.json"
    if not p.exists():
        raise FileNotFoundError(f"No splits.json in {root}")
    return json.loads(p.read_text())


def make_splits(
    names: Sequence[str], n_train: int, n_val: int, n_test: int, seed: int = 1337
) -> dict[str, list[str]]:
    """Deterministically shuffle ``names`` and partition it."""
    names = list(names)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(names))
    shuffled = [names[i] for i in perm]
    n_train = min(n_train, len(shuffled))
    n_val = min(n_val, max(0, len(shuffled) - n_train))
    n_test = min(n_test, max(0, len(shuffled) - n_train - n_val))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


# --------------------------------------------------------------------------- #
# Semantic Drone Dataset preparation
# --------------------------------------------------------------------------- #


def _parse_class_dict(path: Path) -> dict[tuple[int, int, int], str]:
    """colour -> native class name from the SDD ``class_dict.csv``."""
    lookup: dict[tuple[int, int, int], str] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            key = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            try:
                r, g, b = int(key["r"]), int(key["g"]), int(key["b"])
            except (KeyError, ValueError):
                continue
            lookup[(r, g, b)] = key.get("name", key.get("class", "unlabeled"))
    return lookup


def _find_sdd(root: Path) -> tuple[Path, Path, Path, Path]:
    """Locate (images, label images, LabelMe polygons, class_dict.csv) under ``root``."""
    for dict_path in root.rglob("class_dict.csv"):
        gt = dict_path.parent
        image_dirs = [d for d in (a / "images" for a in gt.parents) if d.is_dir()]
        labels, polygons = gt / "label_images", gt / "label_me_xml"
        if image_dirs and labels.is_dir() and polygons.is_dir():
            return image_dirs[0], labels, polygons, dict_path
    raise RuntimeError(f"no Semantic Drone Dataset (v1.1 layout) under {root}")


def block_splits(
    names: Sequence[str], n_train: int, n_val: int, n_test: int, seed: int, block: int = 20
) -> dict[str, list[str]]:
    """Split a flight sequence in blocks of consecutive images.

    Neighbouring images show the same garden, so a random split would test on scenes that
    were seen in training.
    """
    names = sorted(names)
    blocks = [names[i : i + block] for i in range(0, len(names), block)]
    order = np.random.default_rng(seed).permutation(len(blocks))
    shuffled = [name for i in order for name in blocks[i]]
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


# Annotated as separate objects. Walls, windows and doors are parts of a building, and
# ground classes are regions.
OBJECT_CLASSES = (
    "roof", "tree", "bald-tree", "vegetation", "person", "dog", "car", "bicycle",
)  # fmt: skip


def _polygon_boxes(
    xml_path: Path, class_map: dict[str, int], size: tuple[int, int], scale: float
) -> list[dict[str, Any]]:
    """Boxes around the annotated polygons, scaled and clipped to ``size`` (h, w)."""
    out = []
    for obj in ElementTree.parse(xml_path).getroot().iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in OBJECT_CLASSES or obj.findtext("deleted") == "1":
            continue
        pts = np.array(
            [[float(p.findtext("x")), float(p.findtext("y"))] for p in obj.iter("pt")]
        ).reshape(-1, 2)
        if len(pts) < 3:
            continue
        pts = np.clip(pts * scale, 0, [size[1], size[0]])
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        if (x1 - x0) * (y1 - y0) >= 12:
            out.append({"class": class_map[name], "bbox": [float(v) for v in (x0, y0, x1, y1)]})
    return out


def prepare_semantic_drone(
    src: str | Path,
    out_root: str | Path,
    cfg: DataCfg,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 1337,
    max_side: int = 1024,
) -> dict[str, Any]:
    """Convert a Semantic Drone Dataset tree into the canonical layout.

    Images are stored with their longer side reduced from 6000 to ``max_side`` pixels.
    Raises ``RuntimeError`` if the tree does not look like the dataset.
    """
    out_root = Path(out_root)
    img_dir, lbl_dir, xml_dir, dict_path = _find_sdd(Path(src))
    class_map = cfg.sdd_class_map
    natives = _parse_class_dict(dict_path)
    unknown = sorted(set(natives.values()) - set(class_map))
    if unknown:
        raise RuntimeError(f"classes missing from sdd_class_map: {unknown}")
    colour_to_canon = {colour: int(class_map[name]) for colour, name in natives.items()}

    for sub in ("images", "masks", "boxes", "meta"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    def convert(img_p: Path) -> str | None:
        name = img_p.stem
        try:
            ElementTree.parse(xml_dir / f"{name}.xml")
        except ElementTree.ParseError:  # 389.xml is a JPEG in the official v1.1 archive
            log.warning("skipping %s: its annotation file is not XML", name)
            return None
        img = cv2.imread(str(img_p))
        lbl = cv2.imread(str(lbl_dir / f"{name}.png"))
        if img is None or lbl is None or img.shape != lbl.shape:
            raise RuntimeError(f"unreadable or mismatched image and label for {name}")
        scale = max_side / max(img.shape[:2])
        size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
        mask = _remap_label_image(lbl, colour_to_canon, cfg.num_classes)
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_root / "images" / f"{name}.png"), img)
        cv2.imwrite(str(out_root / "masks" / f"{name}.png"), mask)
        boxes = _polygon_boxes(xml_dir / f"{name}.xml", class_map, mask.shape, scale)
        (out_root / "boxes" / f"{name}.json").write_text(json.dumps(boxes))
        (out_root / "meta" / f"{name}.json").write_text(json.dumps({"origin": "semantic_drone"}))
        return name

    with ThreadPoolExecutor(4) as pool:
        converted = pool.map(convert, sorted(img_dir.glob("*.jpg")))
        names = [name for name in converted if name]
    if not names:
        raise RuntimeError(f"no images under {img_dir}")

    splits = block_splits(names, n_train, n_val, n_test, seed)
    write_splits(out_root, splits)
    return {"n_scenes": len(names), "root": str(out_root), "splits": splits}


def _remap_label_image(lbl_bgr: np.ndarray, colour_to_canon: dict, num_classes: int) -> np.ndarray:
    rgb = cv2.cvtColor(lbl_bgr, cv2.COLOR_BGR2RGB)
    flat = rgb.reshape(-1, 3)
    out = np.zeros(flat.shape[0], np.uint8)
    # exact colour match first
    keys = np.array(list(colour_to_canon.keys()), np.int32)
    vals = np.array(list(colour_to_canon.values()), np.uint8)
    if keys.size:
        packed = flat[:, 0].astype(np.int32) * 65536 + flat[:, 1].astype(np.int32) * 256 + flat[:, 2]
        pkeys = keys[:, 0] * 65536 + keys[:, 1] * 256 + keys[:, 2]
        order = np.argsort(pkeys)
        pos = np.searchsorted(pkeys[order], packed)
        pos = np.clip(pos, 0, len(order) - 1)
        matched = pkeys[order][pos] == packed
        out[matched] = vals[order][pos[matched]]
    mask = out.reshape(rgb.shape[:2])
    return np.clip(mask, 0, num_classes - 1).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Stratified label subsampling (Step 4)
# --------------------------------------------------------------------------- #


def _resolve_rare_indices(rare_classes: Sequence[str | int]) -> set[int]:
    """Accept rare classes as canonical names or indices."""
    from aerial_vit.utils.viz import CLASS_NAMES

    out: set[int] = set()
    for c in rare_classes:
        if isinstance(c, str):
            if c in CLASS_NAMES:
                out.add(CLASS_NAMES.index(c))
        else:
            out.add(int(c))
    return out


def compute_strata(
    root: str | Path, names: Sequence[str], rare_classes: Sequence[str | int]
) -> dict[str, str]:
    """Assign each image a stratum key = sorted tuple of rare classes present.

    Stratifying by *rare-class presence* is what keeps a 1 % label budget from
    silently dropping every person/vehicle frame.
    """
    rare = _resolve_rare_indices(rare_classes)
    strata: dict[str, str] = {}
    for name in names:
        present = sorted({int(b["class"]) for b in read_boxes(root, name)} & rare)
        strata[name] = "rare:" + ",".join(str(c) for c in present) if present else "common"
    return strata


def stratified_subsample(
    names: Sequence[str],
    fraction: float,
    strata: dict[str, str],
    seed: int = 1337,
    min_per_stratum: int = 1,
) -> list[str]:
    """Proportional, seeded, stratified subsample of ``names``.

    Guarantees at least ``min_per_stratum`` image per non-empty stratum (as long
    as the budget allows) so rare classes survive aggressive budgets.
    """
    names = list(names)
    if fraction >= 1.0:
        return names
    budget = max(1, int(round(len(names) * float(fraction))))
    rng = np.random.default_rng(seed)

    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(strata.get(n, "common"), []).append(n)
    for g in groups.values():
        rng.shuffle(g)

    # proportional quotas
    quota = {k: max(min_per_stratum, int(round(len(v) * fraction))) for k, v in groups.items()}
    # trim to budget, largest-first
    while sum(quota.values()) > budget:
        k = max(quota, key=lambda x: quota[x])
        if quota[k] <= min_per_stratum:
            k = max(quota, key=lambda x: len(groups[x]))
            if quota[k] <= 1:
                break
        quota[k] -= 1
    # top up if under budget
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    i = 0
    while sum(quota.values()) < budget and keys:
        k = keys[i % len(keys)]
        if quota[k] < len(groups[k]):
            quota[k] += 1
        i += 1
        if i > 10 * budget + 100:
            break

    chosen: list[str] = []
    for k, v in groups.items():
        chosen.extend(v[: quota[k]])
    rng.shuffle(chosen)
    return chosen


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


@dataclass
class SegmentationSample:
    image: torch.Tensor
    mask: torch.Tensor
    boxes: torch.Tensor  # (N, 5) [x1, y1, x2, y2, class]
    meta: dict[str, Any]


class AerialSceneDataset(Dataset):
    """Torch dataset over the canonical aerial layout.

    Returns ``(image, mask, boxes, meta)``:

    * ``image``  float32 ``(3, H, W)`` ImageNet-normalised
    * ``mask``   int64   ``(H, W)`` canonical class indices
    * ``boxes``  float32 ``(N, 5)`` ``[x1, y1, x2, y2, class]`` in pixels
    * ``meta``   dict with ``name``, binary ``landing_zone`` mask and stats
    """

    def __init__(
        self,
        root: str | Path,
        cfg: DataCfg,
        names: Sequence[str],
        split: str = "train",
        seed: int = 1337,
        augment: bool | None = None,
        image_size: int | None = None,
    ):
        self.root = Path(root)
        self.cfg = cfg
        self.names = list(names)
        self.split = split
        self.seed = int(seed)
        self.epoch = 0
        self.image_size = int(image_size or cfg.image_size)
        self.augment = (split == "train" and cfg.augment) if augment is None else bool(augment)
        self.transform = (
            build_train_transform(self.image_size, augment=True)
            if self.augment
            else build_eval_transform(self.image_size)
        )
        self.landable = torch.tensor(sorted(cfg.landable_index_set), dtype=torch.long)

    # -- Dataset API ------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.names)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng(self, idx: int) -> np.random.Generator:
        # Seeded per (seed, epoch, index) so augmentation is order-independent
        # and therefore exactly reproducible regardless of worker scheduling.
        key = (self.seed * 1_000_003 + self.epoch * 7919 + idx * 104729) % (2**63)
        return np.random.default_rng(key)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img_bgr = cv2.imread(str(self.root / "images" / f"{name}.png"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.root / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or mask is None:
            raise FileNotFoundError(f"missing image/mask for {name} under {self.root}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        recs = read_boxes(self.root, name)
        if recs:
            boxes = np.array([r["bbox"] for r in recs], np.float32)
            labels = np.array([int(r["class"]) for r in recs], np.int64)
        else:
            boxes = np.zeros((0, 4), np.float32)
            labels = np.zeros((0,), np.int64)

        sample = {"image": img, "mask": mask.astype(np.uint8), "boxes": boxes, "labels": labels}
        out = self.transform(sample, self._rng(idx))

        n = out["boxes"].shape[0]
        cls = out["labels"].reshape(n, 1).float()
        det_boxes = torch.cat([out["boxes"], cls], dim=1) if n else torch.zeros((0, 5))

        mask_t = out["mask"]
        landing = torch.isin(mask_t.reshape(-1), self.landable).reshape(mask_t.shape)

        meta = {
            "name": name,
            "split": self.split,
            "landing_zone": landing,
            "n_instances": int(n),
            "classes_present": sorted({int(c) for c in out["labels"].tolist()}),
            **read_meta(self.root, name),
        }
        return out["image"], mask_t, det_boxes, meta


class SubsetAerialSceneDataset(AerialSceneDataset):
    """An ``AerialSceneDataset`` restricted to a subset of names (same root)."""

    @classmethod
    def from_dataset(cls, ds: AerialSceneDataset, names: Sequence[str]) -> SubsetAerialSceneDataset:
        sub = cls(ds.root, ds.cfg, names, split=ds.split, seed=ds.seed, augment=ds.augment, image_size=ds.image_size)
        return sub


# --------------------------------------------------------------------------- #
# Convenience builder
# --------------------------------------------------------------------------- #


def build_datasets(
    cfg: Config,
    root: str | Path | None = None,
    label_fraction: float | None = None,
    seed: int | None = None,
    manifest: dict[str, Any] | None = None,
):
    """Build (train, val, test) datasets from a prepared root + manifest."""
    manifest = manifest or load_manifest(cfg=cfg)
    root = Path(root or manifest["root"])
    splits = manifest.get("splits") or read_splits(root)
    seed = int(seed if seed is not None else cfg.run.seed)
    frac = float(label_fraction if label_fraction is not None else cfg.train.label_fraction)

    train_names = list(splits["train"])
    if frac < 1.0:
        strata = compute_strata(root, train_names, manifest.get("rare_classes", []))
        train_names = stratified_subsample(train_names, frac, strata, seed=seed)

    train = AerialSceneDataset(root, cfg.data, train_names, split="train", seed=seed)
    val = AerialSceneDataset(root, cfg.data, splits.get("val", []), split="val", seed=seed + 1)
    test = AerialSceneDataset(root, cfg.data, splits.get("test", []), split="test", seed=seed + 2)
    return train, val, test


def describe_root(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    names = sorted(p.stem for p in (root / "images").glob("*.png"))
    return {"root": str(root), "n_images": len(names), "names": names}


__all__ = [
    "AerialSceneDataset",
    "MANIFEST_NAME",
    "SegmentationSample",
    "SubsetAerialSceneDataset",
    "build_datasets",
    "build_manifest",
    "compute_strata",
    "default_manifest_path",
    "describe_root",
    "load_manifest",
    "make_splits",
    "manifest_path",
    "portable_manifest_root",
    "prepare_semantic_drone",
    "read_boxes",
    "read_meta",
    "read_splits",
    "resolve_manifest_root",
    "stratified_subsample",
    "write_manifest",
    "write_splits",
    "PALETTE",
]
