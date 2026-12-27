"""Stage III (FULL): Lazy Optional Modality & Neural Provider Adapters.

Provides real interoperability with `PIL`, `networkx`, and CPU `torch` when
installed, while never importing them eagerly (`PR-010`) and failing cleanly with
`OptionalDependencyMissingError` when absent.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Sequence

from amde_v8.modalities import ModalityResult
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.image_2d import extract_image_features
from amde_v8.nd_engine import OptionalDependencyMissingError


_MAX_IMAGE_PIXELS = 16 * 1024 * 1024


def load_image_pil_features(path: str | Path, *, resize: tuple[int, int] = (32, 32)) -> ModalityResult:
    """Load a real image file via optional Pillow (`PIL`) and extract deterministic features.

    Defense-in-depth (`CVE-2026-137940`): caps decoded pixel count (16 MP), strictly converts
    to RGB, and never invokes `PIL.ImageMath` integer division/modulo on mode-`I` TIFF inputs.
    """
    from amde_v75.core import ValidationError

    if (
        not isinstance(resize, tuple)
        or len(resize) != 2
        or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 or d > 2048 for d in resize)
        or resize[0] * resize[1] > 1_048_576
    ):
        raise ValidationError(f"Invalid resize target {resize!r}; expected (w, h) ints in [1, 2048] with area <= 1M")
    if importlib.util.find_spec("PIL") is None:
        raise OptionalDependencyMissingError("Pillow (PIL) is not installed")
    from PIL import Image

    with Image.open(Path(path)) as img:
        if int(img.width) * int(img.height) > _MAX_IMAGE_PIXELS:
            raise ValidationError(f"Image exceeds {_MAX_IMAGE_PIXELS} pixel cap: {img.width}x{img.height}")
        rgb = img.convert("RGB").resize(resize)
        w, h = rgb.size
        px = rgb.load()
        grid = [[[float(px[x, y][c]) for c in range(3)] for x in range(w)] for y in range(h)]
    feats = extract_image_features(grid)
    return ModalityResult(
        "image_2d",
        "feature_extraction",
        "amde.v8.optional.pil_image",
        {"width": resize[0], "height": resize[1], "channels": 3},
        feats,
        len(feats),
        optional_neural_provider_used=False,
    )


def from_networkx_graph(nx_graph: Any) -> tuple[SimpleGraph, dict[Any, int]]:
    """Convert a NetworkX graph object into AMDE's stdlib `SimpleGraph` deterministically."""
    if importlib.util.find_spec("networkx") is None:
        raise OptionalDependencyMissingError("networkx is not installed")
    nodes = sorted(nx_graph.nodes(), key=str)
    mapping = {n: i for i, n in enumerate(nodes)}
    edges = [(mapping[u], mapping[v]) for u, v in nx_graph.edges()]
    return SimpleGraph(len(nodes), edges, directed=bool(nx_graph.is_directed())), mapping


def torch_cpu_linear_embedding(vectors: Sequence[Sequence[float]], *, out_dim: int = 8, seed: int = 42) -> ModalityResult:
    """Deterministic CPU-only PyTorch tensor projection encoder (lazy optional `torch`)."""
    import math
    from amde_v75.core import ValidationError

    if isinstance(out_dim, bool) or not isinstance(out_dim, int) or out_dim < 1:
        raise ValidationError(f"out_dim must be an integer >= 1, got {out_dim!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationError(f"seed must be an integer, got {seed!r}")
    if not vectors:
        raise ValidationError("vectors must be non-empty")
    width = len(vectors[0])
    if width < 1:
        raise ValidationError("vectors rows must be non-empty")
    clean_rows: list[list[float]] = []
    for r_i, row in enumerate(vectors):
        if len(row) != width:
            raise ValidationError(f"Ragged vectors row {r_i}: {len(row)} != {width}")
        cr: list[float] = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValidationError(f"Non-finite or bool value in vectors[{r_i}]: {v!r}")
            cr.append(float(v))
        clean_rows.append(cr)
    if importlib.util.find_spec("torch") is None:
        raise OptionalDependencyMissingError("torch is not installed")
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(clean_rows, dtype=torch.float32)
        proj = torch.nn.Linear(x.shape[1], out_dim, bias=False)
        with torch.no_grad():
            emb = torch.nn.functional.normalize(torch.tanh(proj(x)), dim=1)
    rows = [[round(float(v), 6) for v in row] for row in emb.tolist()]
    return ModalityResult(
        "multimodal",
        "embedding",
        "amde.v8.optional.torch_cpu_linear",
        {"n_samples": len(rows), "in_dim": int(x.shape[1]), "out_dim": out_dim, "device": "cpu"},
        rows,
        out_dim,
        optional_neural_provider_used=True,
        notes=("Deterministic random-weight CPU projection; NOT a pretrained foundation model.",),
    )


__all__ = ["from_networkx_graph", "load_image_pil_features", "torch_cpu_linear_embedding"]
