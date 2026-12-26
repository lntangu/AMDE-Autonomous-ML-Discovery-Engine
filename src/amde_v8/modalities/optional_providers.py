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


def load_image_pil_features(path: str | Path, *, resize: tuple[int, int] = (32, 32)) -> ModalityResult:
    """Load a real image file via optional Pillow (`PIL`) and extract deterministic features.

    Defense-in-depth (`CVE-2026-137940`): strictly converts to RGB and never invokes
    `PIL.ImageMath` integer division/modulo on untrusted mode-`I` TIFF inputs.
    """
    if importlib.util.find_spec("PIL") is None:
        raise OptionalDependencyMissingError("Pillow (PIL) is not installed")
    from PIL import Image

    with Image.open(Path(path)) as img:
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
    if importlib.util.find_spec("torch") is None:
        raise OptionalDependencyMissingError("torch is not installed")
    import torch

    torch.manual_seed(seed)
    x = torch.tensor(vectors, dtype=torch.float32)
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
