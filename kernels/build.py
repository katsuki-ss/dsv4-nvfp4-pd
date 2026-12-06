"""Compile the two Triton driver bridges for the active Python and CUDA installation."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parent


def build(name):
    if name not in ("opt_dispatch", "v2_dispatch"):
        raise ValueError(f"Unknown dispatch extension: {name}")
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = shutil.which("nvcc")
    if not cuda_home:
        cuda_home = Path(nvcc).resolve().parent.parent if nvcc else Path("/usr/local/cuda")
    include = Path(cuda_home) / "include"
    if not (include / "cuda.h").is_file():
        raise RuntimeError(f"CUDA driver headers not found at {include}; set CUDA_HOME")
    compiler = shlex.split(os.environ.get("CC", "cc"))
    output = ROOT / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".build-") as temp:
        tmp = Path(temp) / output.name
        subprocess.run([*compiler, "-O3", "-std=c11", "-fPIC", "-shared", "-Wall", "-Werror",
                        "-I" + sysconfig.get_path("include"), "-I" + str(include), str(ROOT / (name + ".c")),
                        "-o", str(tmp), "-lcuda"], check=True)
        tmp.replace(output)
    print(f"Built {output.name}", flush=True)


if __name__ == "__main__":
    for module in ("opt_dispatch", "v2_dispatch"):
        build(module)
