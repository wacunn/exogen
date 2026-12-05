"""Physically based rendering of an EXO-GEN genome (120-D continuous + 10 categorical traits) with Blender.

No generative AI: 3D sculpted anatomy + seamless 3D spherical dermal/roughness/bump/emission textures +
subsurface-scattering skin, corneal-coated eyes, and layered keratin horns, rendered deterministically
by Eevee (real-time rasterizer) or Cycles (path tracer).
"""
from __future__ import annotations

import math
import platform
import sys
from dataclasses import dataclass
import numpy as np

bpy = None
bmesh = None


def _ensure_bpy():
    global bpy, bmesh
    if bpy is None:
        import bpy as _bpy
        import bmesh as _bmesh
        bpy = _bpy
        bmesh = _bmesh

from .expressions import expression_envelope, expression_pose_delta, normalize_expr
from .geometry import build_parts
from .latent import normalize_cats
from .textures import skin_textures, eye_texture, hsl
from .fast_gpu import gpu_available, skin_textures_gpu, eye_texture_gpu

PREFIX = "EXOGEN_"

LIGHT_PRESET_NAMES = ["studio", "portrait", "neutral", "cinematic"]

LIGHT_PRESETS = {
    #            (direction toward the light, rgb, strength, angle_deg) for key, rim, fill
    "studio": [
        ((2.5, 3.0, 3.8), (0.88, 0.94, 1.0), 3.2, 14),
        ((-3.2, 1.8, -2.5), (0.24, 0.75, 0.98), 2.8, 9),
        ((3.2, -1.5, -1.8), (0.96, 0.64, 0.08), 0.75, 24),
    ],
    "portrait": [
        ((2.2, 2.8, 4.2), (1.0, 0.97, 0.94), 3.3, 22),
        ((-2.8, 1.2, 3.2), (0.90, 0.95, 1.0), 1.15, 38),
        ((-2.6, 2.2, -2.8), (0.82, 0.90, 1.0), 1.9, 12),
    ],
    "neutral": [
        ((2.0, 2.5, 4.0), (1.0, 0.98, 0.95), 3.4, 18),
        ((-3.0, 1.5, -2.5), (0.9, 0.95, 1.0), 1.6, 10),
        ((-3.0, -0.5, 2.0), (0.95, 0.97, 1.0), 0.9, 30),
    ],
    "cinematic": [
        ((3.5, 2.0, 2.0), (1.0, 0.85, 0.7), 3.6, 6),
        ((-3.2, 2.2, -2.8), (0.3, 0.75, 1.0), 4.2, 5),
        ((0.0, -3.0, 2.0), (0.4, 0.5, 0.7), 0.45, 40),
    ],
}

QUALITY = {
    # name: (engine, size, samples, texture_size)
    "realtime": ("EEVEE", 384, 8, 512),
    "preview": ("EEVEE", 384, 16, 1024),
    "draft": ("CYCLES", 384, 24, 1024),
    "final": ("CYCLES", 768, 128, 2048),
}


@dataclass
class RenderSettings:
    size: int = 512
    samples: int = 64             # Cycles path samples, or Eevee anti-aliasing samples
    texture_size: int = 1024
    engine: str = "CYCLES"        # "CYCLES" or "EEVEE"
    yaw_deg: float = 0.0          # head rotation around vertical axis
    pitch_deg: float = 1.0
    lighting: str = "studio"
    background: tuple = (0.02, 0.025, 0.03)
    device: str = "AUTO"          # "AUTO", "CPU", "METAL", "CUDA", "OPTIX"
    threads: int = 0              # 0 = all cores
    denoise: bool = True
    seed: int = 0
    texture_backend: str = "auto"  # "auto" (PyTorch MPS/CUDA when available), "gpu", or "numpy"
    mesh_lod: str = "high"         # "high" (224x168 foveated) or "fast" (144x108 foveated)
    file_format: str = "PNG"       # "PNG" or "JPEG"
    png_compression: int = 15      # 0..100 (15 = fast zlib level ~2, ~3x faster disk write than default 50+)
    jpeg_quality: int = 94


def settings_for(quality: str, **overrides) -> RenderSettings:
    engine, size, samples, tex = QUALITY[quality]
    kw = dict(engine=engine, size=size, samples=samples, texture_size=tex)
    if quality == "realtime":
        kw["mesh_lod"] = "fast"
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return RenderSettings(**kw)


def _to_blender(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def _look_rotation(direction):
    from mathutils import Vector
    return Vector(direction).to_track_quat("-Z", "Y").to_euler()


def resolve_device(device: str) -> str:
    if device != "AUTO":
        return device
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "METAL"
    return "CPU"


class AlienRenderer:
    """Owns an EXO-GEN scene. Standalone (default) resets Blender to an empty scene;
    `own_scene=False` (the add-on) builds into the current scene without touching user objects."""

    def __init__(self, settings: RenderSettings | None = None, own_scene: bool = True):
        _ensure_bpy()
        self.s = settings or RenderSettings()
        if own_scene:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self._images, self._mats = {}, {}
        self._objects = {}
        self._emit_dirty = True
        self._active_lighting = None
        self._active_bg = None
        self._world_nodes = {}
        self.apply_settings()
        self._setup_world_camera_lights()
        self._build_materials()
        self.coll = bpy.data.collections.get(PREFIX + "alien") or bpy.data.collections.new(PREFIX + "alien")
        if self.coll.name not in self.scene.collection.children:
            self.scene.collection.children.link(self.coll)
        self.root = bpy.data.objects.get(PREFIX + "root")
        if self.root is None:
            self.root = bpy.data.objects.new(PREFIX + "root", None)
            self.coll.objects.link(self.root)
        for ob in self.coll.objects:
            if ob is not self.root and ob.name.startswith(PREFIX):
                self._objects[ob.name[len(PREFIX):]] = ob

    # ------------------------------------------------------------------ setup
    def apply_settings(self):
        s, sc = self.s, self.scene
        if s.engine.upper() == "EEVEE":
            sc.render.engine = "BLENDER_EEVEE"
            if hasattr(sc.eevee, "taa_render_samples"):
                sc.eevee.taa_render_samples = s.samples
            if hasattr(sc.eevee, "taa_samples"):
                sc.eevee.taa_samples = min(64, s.samples)
            if hasattr(sc.eevee, "use_raytracing"):
                sc.eevee.use_raytracing = True
        else:
            sc.render.engine = "CYCLES"
            sc.cycles.samples = s.samples
            sc.cycles.use_adaptive_sampling = True
            sc.cycles.seed = s.seed
            sc.cycles.use_denoising = s.denoise
            sc.cycles.max_bounces = 8
            if hasattr(sc.cycles, "subsurface_bounces"):
                sc.cycles.subsurface_bounces = 3
            dev = resolve_device(s.device)
            if dev != "CPU":
                try:
                    prefs = bpy.context.preferences.addons["cycles"].preferences
                    prefs.compute_device_type = dev
                    prefs.get_devices()
                    for d in prefs.devices:
                        d.use = True
                    sc.cycles.device = "GPU"
                except Exception as e:
                    print(f"[exogen] GPU device {dev} unavailable ({e}); using CPU")
                    sc.cycles.device = "CPU"
            else:
                sc.cycles.device = "CPU"
        sc.render.resolution_x = sc.render.resolution_y = s.size
        sc.render.resolution_percentage = 100
        fmt = s.file_format.upper()
        if fmt in ("JPG", "JPEG"):
            sc.render.image_settings.file_format = "JPEG"
            sc.render.image_settings.quality = int(s.jpeg_quality)
        else:
            sc.render.image_settings.file_format = "PNG"
            sc.render.image_settings.compression = int(s.png_compression)
        sc.render.image_settings.color_mode = "RGB"
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
        if s.threads:
            sc.render.threads_mode = "FIXED"
            sc.render.threads = s.threads

    def _setup_world_camera_lights(self):
        s, sc = self.s, self.scene
        world = bpy.data.worlds.get(PREFIX + "world") or bpy.data.worlds.new(PREFIX + "world")
        world.use_nodes = True
        N, L = world.node_tree.nodes, world.node_tree.links
        N.clear()
        out = N.new("ShaderNodeOutputWorld")
        bg = N.new("ShaderNodeBackground"); bg.name = "Background"
        bg.inputs["Strength"].default_value = 1.15
        lp = N.new("ShaderNodeLightPath"); lp.name = "LightPath"
        mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.name = "BgCameraMix"
        L.new(lp.outputs["Is Camera Ray"], mix.inputs["Factor"])
        L.new(mix.outputs["Result"], bg.inputs["Color"])
        L.new(bg.outputs["Background"], out.inputs["Surface"])
        sc.world = world
        self._world_nodes = dict(bg=bg, mix=mix)
        self.set_background(s.background)

        cam_ob = bpy.data.objects.get(PREFIX + "camera")
        if cam_ob is None:
            cam = bpy.data.cameras.new(PREFIX + "camera")
            cam_ob = bpy.data.objects.new(PREFIX + "camera", cam)
            sc.collection.objects.link(cam_ob)
        cam_ob.data.sensor_fit = "VERTICAL"
        cam_ob.data.angle = math.radians(36)
        cam_ob.location = tuple(_to_blender((0, 0.08, 4.65)))
        cam_ob.rotation_euler = (math.radians(90), 0, 0)
        sc.camera = cam_ob
        self.set_lighting(s.lighting)

    def set_background(self, bg_rgb: tuple[float, float, float]):
        rgb = (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]))
        if self._active_bg == rgb:
            return
        mix = self._world_nodes.get("mix")
        if mix is not None:
            # Non-camera bounce rays cap at 0.16 so bright portrait backdrops do not wash out skin contrast
            bounce = (min(rgb[0], 0.16), min(rgb[1], 0.16), min(rgb[2], 0.16), 1.0)
            mix.inputs["A"].default_value = bounce
            mix.inputs["B"].default_value = (*rgb, 1.0)
        self._active_bg = rgb

    def set_lighting(self, preset: str):
        if self._active_lighting == preset:
            return
        for i, (direction, rgb, strength, angle) in enumerate(LIGHT_PRESETS[preset]):
            ob = bpy.data.objects.get(f"{PREFIX}sun{i}")
            if ob is None:
                ob = bpy.data.objects.new(f"{PREFIX}sun{i}", bpy.data.lights.new(f"{PREFIX}sun{i}", "SUN"))
                self.scene.collection.objects.link(ob)
            ob.data.color, ob.data.energy, ob.data.angle = rgb, strength, math.radians(angle)
            d = _to_blender(direction)
            ob.rotation_euler = _look_rotation(-d / np.linalg.norm(d))
        self._active_lighting = preset

    def _image(self, name: str, size: int, non_color: bool = False, float_buf: bool = False):
        img = bpy.data.images.get(PREFIX + name)
        if img is not None and img.is_float != float_buf:
            bpy.data.images.remove(img)
            img = None
        if img is None:
            img = bpy.data.images.new(PREFIX + name, size, size, alpha=False, float_buffer=float_buf)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        self._images[name] = img
        return img

    def _material(self, name: str):
        m = bpy.data.materials.get(PREFIX + name)
        if m is None:
            m = bpy.data.materials.new(PREFIX + name)
            m.use_nodes = True
        self._mats[name] = m
        return m

    def _build_materials(self):
        T = self.s.texture_size

        # ---- skin (albedo + 32-bit float bump + spatially varying roughness + emission + alien SSS)
        m = self._material("skin")
        N, L = m.node_tree.nodes, m.node_tree.links
        if "rough_map" not in N:
            N.clear()
            out = N.new("ShaderNodeOutputMaterial")
            bsdf = N.new("ShaderNodeBsdfPrincipled"); bsdf.name = "Principled BSDF"
            L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

            uv = N.new("ShaderNodeTexCoord")
            alb = N.new("ShaderNodeTexImage"); alb.name = "albedo"; alb.image = self._image("albedo", T)
            bmp = N.new("ShaderNodeTexImage"); bmp.name = "bump_map"; bmp.image = self._image("bump", T, non_color=True, float_buf=True)
            rgh = N.new("ShaderNodeTexImage"); rgh.name = "rough_map"; rgh.image = self._image("rough", T, non_color=True, float_buf=True)
            emi = N.new("ShaderNodeTexImage"); emi.name = "emit"; emi.image = self._image("emit", T)
            for n_ in (alb, bmp, rgh, emi):
                n_.interpolation = "Cubic"
                L.new(uv.outputs["UV"], n_.inputs["Vector"])

            bump = N.new("ShaderNodeBump"); bump.name = "bump"
            bump.inputs["Distance"].default_value = 0.0055
            L.new(bmp.outputs["Color"], bump.inputs["Height"])
            L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
            L.new(alb.outputs["Color"], bsdf.inputs["Base Color"])
            L.new(rgh.outputs["Color"], bsdf.inputs["Roughness"])
            L.new(emi.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Subsurface Radius"].default_value = (0.85, 0.45, 0.30)
            bsdf.inputs["Subsurface Scale"].default_value = 0.035
            bsdf.inputs["Coat Roughness"].default_value = 0.18
        else:
            self._image("albedo", T)
            self._image("bump", T, non_color=True, float_buf=True)
            self._image("rough", T, non_color=True, float_buf=True)
            self._image("emit", T)
        self._skin_nodes = dict(bsdf=N["Principled BSDF"], bump=N["bump"])

        # ---- eye (wet corneal coat + concave-looking iris fibers + episcleral SSS)
        m = self._material("eye")
        N, L = m.node_tree.nodes, m.node_tree.links
        if "eye_tex" not in N:
            N.clear()
            out = N.new("ShaderNodeOutputMaterial")
            b = N.new("ShaderNodeBsdfPrincipled"); b.name = "Principled BSDF"
            L.new(b.outputs["BSDF"], out.inputs["Surface"])
            tex = N.new("ShaderNodeTexImage"); tex.name = "eye_tex"; tex.image = self._image("eye", 512)
            tex.interpolation = "Cubic"
            L.new(N.new("ShaderNodeTexCoord").outputs["UV"], tex.inputs["Vector"])
            L.new(tex.outputs["Color"], b.inputs["Base Color"])
            b.inputs["Roughness"].default_value = 0.09
            b.inputs["Coat Weight"].default_value = 1.0
            b.inputs["Coat Roughness"].default_value = 0.012
            b.inputs["Coat IOR"].default_value = 1.376  # physical cornea IOR
            b.inputs["Subsurface Weight"].default_value = 0.12
            b.inputs["Subsurface Scale"].default_value = 0.012
        else:
            self._image("eye", 512)

        # ---- horn / keratin / sclerotized mandible
        m = self._material("horn")
        N, L = m.node_tree.nodes, m.node_tree.links
        if "horn_mix" not in N:
            N.clear()
            out = N.new("ShaderNodeOutputMaterial")
            b = N.new("ShaderNodeBsdfPrincipled"); b.name = "Principled BSDF"
            L.new(b.outputs["BSDF"], out.inputs["Surface"])
            coord = N.new("ShaderNodeTexCoord")
            wave = N.new("ShaderNodeTexWave")
            wave.wave_type = "BANDS"; wave.bands_direction = "Y"
            wave.inputs["Scale"].default_value = 10.5
            wave.inputs["Distortion"].default_value = 4.2
            wave.inputs["Detail"].default_value = 6.0
            L.new(coord.outputs["UV"], wave.inputs["Vector"])
            mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.name = "horn_mix"
            L.new(wave.outputs["Fac"], mix.inputs["Factor"])
            L.new(mix.outputs["Result"], b.inputs["Base Color"])
            bump = N.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.38
            bump.inputs["Distance"].default_value = 0.01
            L.new(wave.outputs["Fac"], bump.inputs["Height"])
            L.new(bump.outputs["Normal"], b.inputs["Normal"])
            b.inputs["Roughness"].default_value = 0.38
            b.inputs["Coat Weight"].default_value = 0.38
            b.inputs["Coat Roughness"].default_value = 0.16
            b.inputs["Subsurface Weight"].default_value = 0.08
            b.inputs["Subsurface Scale"].default_value = 0.015
        self._horn_mix = N["horn_mix"]

    # ------------------------------------------------------------------ per genome
    def _set_pixels(self, name: str, arr: np.ndarray):
        img = self._images[name]
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, -1)
        h, w, _ = arr.shape
        if (img.size[0], img.size[1]) != (w, h):
            img.scale(w, h)
        rgba = np.concatenate([arr[::-1], np.ones((h, w, 1), dtype=np.float32)], -1).astype(np.float32)
        img.pixels.foreach_set(rgba.ravel())
        img.update()

    def _set_pixels_packed(self, name: str, flat_rgba: np.ndarray, size: int):
        img = self._images[name]
        if (img.size[0], img.size[1]) != (size, size):
            img.scale(size, size)
        img.pixels.foreach_set(flat_rgba)
        img.update()

    def _use_gpu_textures(self) -> bool:
        tb = self.s.texture_backend.lower()
        if tb == "numpy":
            return False
        if tb == "gpu":
            return gpu_available()
        return gpu_available()

    def _new_object(self, part):
        me = bpy.data.meshes.new(PREFIX + part.name)
        me.from_pydata(_to_blender(part.verts).tolist(), [], [tuple(f) for f in part.faces])
        layer = me.uv_layers.new(name="UVMap")
        if part.loop_uvs is not None:
            layer.data.foreach_set("uv", part.loop_uvs.astype(np.float32).ravel())
        elif part.uvs is not None:
            vidx = np.zeros(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("vertex_index", vidx)
            layer.data.foreach_set("uv", part.uvs[vidx].astype(np.float32).ravel())
        if not part.closed:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        mat = {"skin": "skin", "skin_tube": "skin", "eye": "eye", "horn": "horn"}[part.material]
        me.materials.append(self._mats[mat])
        ob = bpy.data.objects.new(PREFIX + part.name, me)
        ob.parent = self.root
        self.coll.objects.link(ob)
        ob.hide_select = True
        return ob

    def _remove(self, name: str):
        ob = self._objects.pop(name)
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)

    def update_geometry(self, v, cats: dict[str, str] | None = None, expr=None):
        parts = build_parts(np.asarray(v, float), cats=cats, lod=self.s.mesh_lod, expr=expr)
        names = {p.name for p in parts}
        for name in [n for n in list(self._objects) if n not in names]:
            self._remove(name)
        for p in parts:
            ob = self._objects.get(p.name)
            if ob is not None and len(ob.data.vertices) == len(p.verts) and len(ob.data.polygons) == len(p.faces):
                ob.data.vertices.foreach_set("co", _to_blender(p.verts).astype(np.float32).ravel())
                ob.data.update()
            else:
                if ob is not None:
                    self._remove(p.name)
                self._objects[p.name] = self._new_object(p)

    def update_textures(self, v, cats: dict[str, str] | None = None, expr=None):
        v = np.asarray(v, float)
        cats = normalize_cats(cats, v)
        T = self.s.texture_size
        eye_sz = 256 if T <= 512 else 512

        if self._use_gpu_textures():
            albedo_p, bump_p, rough_p, emit_p, prm = skin_textures_gpu(v, T, cats=cats, pack_blender_rgba=True, expr=expr)
            self._set_pixels_packed("albedo", albedo_p, T)
            self._set_pixels_packed("bump", bump_p, T)
            self._set_pixels_packed("rough", rough_p, T)
            if emit_p is not None:
                self._set_pixels_packed("emit", emit_p, T)
                self._emit_dirty = True
            elif self._emit_dirty:
                self._set_pixels_packed("emit", np.zeros(T * T * 4, dtype=np.float32), T)
                self._emit_dirty = False
            if cats["eye_count"] != "none":
                eye_p = eye_texture_gpu(v, eye_sz, cats=cats, pack_blender_rgba=True, expr=expr)
                self._set_pixels_packed("eye", eye_p, eye_sz)
        else:
            albedo, bump, rough, emit, prm = skin_textures(v, T, cats=cats, expr=expr)
            self._set_pixels("albedo", albedo)
            self._set_pixels("bump", bump)
            self._set_pixels("rough", rough)
            if prm["emission_strength"] > 0.0 or self._emit_dirty:
                self._set_pixels("emit", emit)
                self._emit_dirty = prm["emission_strength"] > 0.0
            if cats["eye_count"] != "none":
                self._set_pixels("eye", eye_texture(v, eye_sz, cats=cats, expr=expr))

        b = self._skin_nodes["bsdf"]
        b.inputs["Metallic"].default_value = prm["metallic"]
        b.inputs["Coat Weight"].default_value = prm["coat"]
        b.inputs["Coat Roughness"].default_value = prm["coat_roughness"]
        b.inputs["Sheen Weight"].default_value = prm["sheen"]
        b.inputs["Sheen Tint"].default_value = (*hsl(prm["sheen_hue"], 85, 62), 1)
        b.inputs["Subsurface Weight"].default_value = prm["subsurface"]
        b.inputs["Subsurface Scale"].default_value = prm["sss_scale"]
        b.inputs["Subsurface Radius"].default_value = tuple(prm["sss_radius"])
        b.inputs["Emission Strength"].default_value = prm["emission_strength"]
        self._skin_nodes["bump"].inputs["Strength"].default_value = min(1.0, prm["bump_strength"])

        hc = np.array(prm["horn_color"])
        self._horn_mix.inputs["A"].default_value = (*hc, 1)
        self._horn_mix.inputs["B"].default_value = (*np.clip(hc * 1.85 + 0.04, 0, 1), 1)

    def set_pose(self, yaw_deg=None, pitch_deg=None, roll_deg: float = 0.0, expr=None):
        yaw = self.s.yaw_deg if yaw_deg is None else yaw_deg
        pitch = self.s.pitch_deg if pitch_deg is None else pitch_deg
        dpitch, droll = expression_pose_delta(expr)
        self.root.rotation_euler = (
            math.radians(pitch + dpitch),
            math.radians(roll_deg + droll),
            math.radians(yaw),
        )

    def update(self, v, cats: dict[str, str] | None = None, geometry: bool = True, textures: bool = True, expr=None):
        if geometry:
            self.update_geometry(v, cats=cats, expr=expr)
        if textures:
            self.update_textures(v, cats=cats, expr=expr)

    def render(
        self,
        v,
        out_path: str | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        cats: dict[str, str] | None = None,
        expr=None,
        intensity: float = 1.0,
        lighting: str | None = None,
        background: tuple[float, float, float] | None = None,
    ):
        if lighting is not None:
            self.set_lighting(lighting)
        if background is not None:
            self.set_background(background)
        e_vec = None if expr is None else normalize_expr(expr, intensity=intensity)
        self.update(v, cats=cats, expr=e_vec)
        self.set_pose(yaw_deg, pitch_deg, roll_deg=roll_deg, expr=e_vec)
        if out_path:
            self.scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            return out_path
        bpy.ops.render.render()
        return None

    def render_expression_clip(
        self,
        v,
        out_path: str,
        expr,
        peak: float = 1.0,
        n_frames: int = 20,
        fps: int = 20,
        mode: str = "pulse",
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        cats: dict[str, str] | None = None,
    ) -> str | list[str]:
        """Render a dynamic expression trajectory as an animated `.gif`/`.webp` or directory of frames."""
        import os
        import tempfile
        from PIL import Image

        weights = expression_envelope(n_frames=n_frames, peak=peak, mode=mode)
        base_e = normalize_expr(expr, intensity=1.0)
        ext_out = os.path.splitext(out_path)[1].lower()

        if ext_out in (".gif", ".webp"):
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            frames_pil = []
            img_ext = ".jpg" if self.s.file_format.upper() in ("JPG", "JPEG") else ".png"
            with tempfile.TemporaryDirectory() as td:
                for fi, w in enumerate(weights):
                    fp = os.path.join(td, f"f_{fi:04d}{img_ext}")
                    self.render(v, fp, yaw_deg=yaw_deg, pitch_deg=pitch_deg, cats=cats, expr=base_e * float(w))
                    frames_pil.append(Image.open(fp).convert("RGB"))
            dur_ms = max(20, int(round(1000.0 / max(1, fps))))
            if ext_out == ".gif":
                p0 = frames_pil[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
                rest = [im.quantize(palette=p0, dither=Image.Dither.FLOYDSTEINBERG) for im in frames_pil[1:]]
                p0.save(out_path, save_all=True, append_images=rest, duration=dur_ms, loop=0, optimize=False)
            else:
                frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=dur_ms, loop=0, quality=90)
            return out_path

        os.makedirs(out_path, exist_ok=True)
        img_ext = ".jpg" if self.s.file_format.upper() in ("JPG", "JPEG") else ".png"
        written = []
        for fi, w in enumerate(weights):
            fp = os.path.join(out_path, f"frame_{fi:04d}{img_ext}")
            self.render(v, fp, yaw_deg=yaw_deg, pitch_deg=pitch_deg, cats=cats, expr=base_e * float(w))
            written.append(fp)
        return written


def render_vector(v, out_path, cats: dict[str, str] | None = None, expr=None, intensity: float = 1.0, **kw):
    return AlienRenderer(RenderSettings(**kw)).render(v, out_path, cats=cats, expr=expr, intensity=intensity)
