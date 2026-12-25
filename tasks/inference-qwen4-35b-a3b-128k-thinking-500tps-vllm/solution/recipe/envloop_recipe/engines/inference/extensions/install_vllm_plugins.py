"""Install the EnvLoop vLLM general plugins into the replica's Python environment.

vLLM loads general plugins from the ``vllm.general_plugins`` entry-point group in every process it starts (API
server, engine core, workers), filtered by ``VLLM_PLUGINS``; that is the official extension point, so the plugin is
installed as a minimal distribution (module + dist-info with ``entry_points.txt``) next to vLLM. Plugins:

* ``envloop_split_qkv`` (``vllm_split_qkv.py``): per-slice q/k/v LoRAs on Qwen3.5's ``in_proj_qkvz``.

Stdlib only and idempotent; the launcher supplies a private worker output directory.
"""
import pathlib
import shutil

HERE = pathlib.Path(__file__).parent
DIST = "envloop_vllm_plugins-1.0.dist-info"
MODULES = {"envloop_vllm_split_qkv.py": "vllm_split_qkv.py"}
ENTRY_POINTS = "[vllm.general_plugins]\nenvloop_split_qkv = envloop_vllm_split_qkv:register\n"


def install(site: pathlib.Path) -> list[str]:
    written = []
    for target, source in MODULES.items():
        shutil.copyfile(HERE / source, site / target)
        written.append(target)
    dist = site / DIST
    dist.mkdir(exist_ok=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: envloop-vllm-plugins\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(ENTRY_POINTS)
    (dist / "RECORD").write_text("".join(f"{name},,\n" for name in [*MODULES, f"{DIST}/METADATA",
                                                                      f"{DIST}/entry_points.txt", f"{DIST}/RECORD"]))
    return [*written, DIST]
