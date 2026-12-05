"""Package the Blender add-on (extension) zip: blender_addon/* + a copy of the exogen package.

  python scripts/build_addon.py            -> dist/exogen_blender_addon.zip
Install in Blender 4.2+: Edit > Preferences > Get Extensions > (v menu) Install from Disk..., or drag the zip into Blender.
"""
import os, zipfile
root = os.path.join(os.path.dirname(__file__), "..")
os.makedirs(os.path.join(root, "dist"), exist_ok=True)
out = os.path.join(root, "dist", "exogen_blender_addon.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for fn in ("__init__.py", "blender_manifest.toml"):
        z.write(os.path.join(root, "blender_addon", fn), fn)
    for fn in ("__init__.py", "latent.py", "expressions.py", "geometry.py", "textures.py", "fast_gpu.py", "render.py", "realtime.py"):
        z.write(os.path.join(root, "exogen", fn), f"exogen/{fn}")
print("wrote", os.path.abspath(out))
