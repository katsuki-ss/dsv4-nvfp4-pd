"""Construct a private vLLM import tree for the selected Hadamard kernels."""

from pathlib import Path


def fill_package(source: Path, overlay: Path) -> None:
    # Only directories containing a modified file need to be mirrored. All
    # other modules, compiled extensions and package data come from this build.
    for item in source.iterdir():
        if item.name == "__pycache__":
            continue
        target = overlay / item.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(item, target_is_directory=item.is_dir())
        elif target.is_dir() and not target.is_symlink():
            fill_package(item, target)


def prepare(vllm_root: Path, overlay: Path, *, indexer: bool, moe: bool, attn_out: bool = False) -> None:
    overlay.mkdir(mode=0o700)
    if indexer:
        from . import index_patch

        index_patch.build_overlay(vllm_root, overlay)
    if moe:
        from . import moe_patch

        moe_patch.build_overlay(vllm_root, overlay)
    if attn_out:
        from . import out_patch

        out_patch.build_overlay(vllm_root, overlay)
    fill_package(vllm_root / "vllm", overlay / "vllm")
