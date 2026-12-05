"""EXO-GEN slider studio for Blender: 120 sliders in the 3D View sidebar (N panel, "EXO-GEN" tab),
live preview in the viewport, same mesh/texture/material code as the Python stimulus pipeline."""

import json
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .exogen import latent
from .exogen.render import AlienRenderer, RenderSettings, LIGHT_PRESETS, PREFIX

TEXTURE_DIMS = {21, 22, 23, 27} | set(range(75, 110))

_state = {"renderer": None, "suspend": False, "geom": False, "tex": False}


# ----------------------------------------------------------------------------- renderer + scheduling
def get_renderer(context):
    r = _state["renderer"]
    p = context.scene.exogen
    if r is None or r.scene != context.scene:
        settings = RenderSettings(engine=p.engine, size=p.resolution, samples=p.samples,
                                  texture_size=int(p.texture_size), lighting=p.lighting)
        r = AlienRenderer(settings, own_scene=False)
        _state["renderer"] = r
    return r


def get_vector(props):
    return np.array([getattr(props, f"d{i:03d}") for i in range(latent.N_DIMS)], dtype=np.float32)


def set_vector(props, v, label=None):
    _state["suspend"] = True
    try:
        for i, x in enumerate(np.clip(np.asarray(v, float), -1, 1)):
            setattr(props, f"d{i:03d}", float(x))
        if label:
            props.label = label
    finally:
        _state["suspend"] = False
    schedule(geometry=True, textures=True)


def _flush():
    ctx = bpy.context
    if ctx.scene is None or not hasattr(ctx.scene, "exogen"):
        return None
    try:
        r = get_renderer(ctx)
        v = get_vector(ctx.scene.exogen)
        if _state["geom"]:
            _state["geom"] = False
            r.update_geometry(v)
            r.set_pose(ctx.scene.exogen.yaw, 1.0)
        if _state["tex"]:
            _state["tex"] = False
            r.update_textures(v)
    except Exception as e:  # never let a failure kill the timer system
        print("[EXO-GEN] update failed:", e)
    for area in ctx.screen.areas if ctx.screen else []:
        if area.type == "VIEW_3D":
            area.tag_redraw()
    return None


def schedule(geometry=False, textures=False, delay=0.03):
    _state["geom"] |= geometry
    _state["tex"] |= textures
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    # textures take a few hundred ms; give drags a moment to settle before repainting them
    bpy.app.timers.register(_flush, first_interval=0.18 if _state["tex"] else delay)


def _dim_update(i):
    def fn(self, context):
        if _state["suspend"] or not self.live:
            return
        schedule(geometry=True, textures=i in TEXTURE_DIMS)
    return fn


# ----------------------------------------------------------------------------- properties
def _lighting_update(self, context):
    if _state["renderer"] is not None:
        _state["renderer"].set_lighting(self.lighting)


def _pose_update(self, context):
    if _state["renderer"] is not None:
        _state["renderer"].set_pose(self.yaw, 1.0)


def _make_props():
    ann = {
        "label": StringProperty(name="Specimen", default="untitled"),
        "species": EnumProperty(name="Species", items=[(s, s.capitalize(), "") for s in latent.SPECIES_NAMES], default="spire"),
        "seed": IntProperty(name="Seed", default=1, min=0),
        "live": BoolProperty(name="Live update", default=True),
        "engine": EnumProperty(name="Engine", items=[("EEVEE", "Eevee (fast)", ""), ("CYCLES", "Cycles (path traced)", "")], default="EEVEE"),
        "samples": IntProperty(name="Samples", default=32, min=1, max=4096),
        "resolution": IntProperty(name="Resolution", default=768, min=64, max=4096),
        "texture_size": EnumProperty(name="Texture", items=[("512", "512", ""), ("1024", "1024", ""), ("2048", "2048", "")], default="1024"),
        "lighting": EnumProperty(name="Lighting", items=[(k, k.capitalize(), "") for k in LIGHT_PRESETS], default="studio", update=_lighting_update),
        "yaw": FloatProperty(name="Head turn", default=0.0, min=-90, max=90, update=_pose_update),
        "mutate": FloatProperty(name="Mutation size", default=0.12, min=0.0, max=1.0),
        "out_dir": StringProperty(name="Save to", subtype="DIR_PATH", default="//exogen_renders/"),
    }
    for i, name in enumerate(latent.DIM_NAMES):
        ann[f"d{i:03d}"] = FloatProperty(name=name, min=-1.0, max=1.0, default=0.0, precision=2,
                                         description=f"D{i + 1:03d} {name}", update=_dim_update(i))
    return type("ExogenProps", (bpy.types.PropertyGroup,), {"__annotations__": ann})


ExogenProps = _make_props()


# ----------------------------------------------------------------------------- operators
class EXOGEN_OT_setup(bpy.types.Operator):
    bl_idname = "exogen.setup"
    bl_label = "Set Up Scene"
    bl_description = "Create the EXO-GEN head, camera, lights and materials and switch the viewport to a live render"

    def execute(self, context):
        p = context.scene.exogen
        _state["renderer"] = None
        for name in ("Cube", "Light"):  # hide the factory-startup objects if present
            ob = context.scene.objects.get(name)
            if ob is not None:
                ob.hide_render = ob.hide_viewport = True
        r = get_renderer(context)
        r.s.engine, r.s.samples, r.s.size = p.engine, p.samples, p.resolution
        r.apply_settings()
        if not any(getattr(p, f"d{i:03d}") for i in range(latent.N_DIMS)):
            set_vector(p, latent.sample(p.seed, p.species), f"{p.species}-{p.seed}")
        else:
            schedule(geometry=True, textures=True)
        for area in (context.screen.areas if context.screen else []):
            if area.type == "VIEW_3D":
                sp = area.spaces.active
                sp.shading.type = "RENDERED"
                sp.region_3d.view_perspective = "CAMERA"
        return {"FINISHED"}


class EXOGEN_OT_sample(bpy.types.Operator):
    bl_idname = "exogen.sample"
    bl_label = "Sample Species"
    bl_description = "Draw a new random alien of the chosen species"
    next_seed: BoolProperty(default=True)

    def execute(self, context):
        p = context.scene.exogen
        if self.next_seed:
            p.seed += 1
        set_vector(p, latent.sample(p.seed, p.species), f"{p.species}-{p.seed}")
        return {"FINISHED"}


class EXOGEN_OT_individual(bpy.types.Operator):
    bl_idname = "exogen.individual"
    bl_label = "New Individual (Same Species)"
    bl_description = "Keep species-level traits; redraw nose, mouth, jaw, ears, complexion and identity harmonics"

    def execute(self, context):
        p = context.scene.exogen
        p.seed += 1
        set_vector(p, latent.sample_individual(get_vector(p), p.seed), f"{p.label}/ind{p.seed}")
        return {"FINISHED"}


class EXOGEN_OT_mutate(bpy.types.Operator):
    bl_idname = "exogen.mutate"
    bl_label = "Mutate"

    def execute(self, context):
        p = context.scene.exogen
        rng = np.random.default_rng()
        set_vector(p, get_vector(p) + rng.uniform(-p.mutate, p.mutate, latent.N_DIMS))
        return {"FINISHED"}


class EXOGEN_OT_zero(bpy.types.Operator):
    bl_idname = "exogen.zero"
    bl_label = "Zero All"

    def execute(self, context):
        set_vector(context.scene.exogen, np.zeros(latent.N_DIMS), "zero")
        return {"FINISHED"}


class EXOGEN_OT_zero_category(bpy.types.Operator):
    bl_idname = "exogen.zero_category"
    bl_label = "Zero Section"
    category: IntProperty()

    def execute(self, context):
        p = context.scene.exogen
        v = get_vector(p)
        v[self.category * 15:(self.category + 1) * 15] = 0
        set_vector(p, v)
        return {"FINISHED"}


class EXOGEN_OT_copy(bpy.types.Operator):
    bl_idname = "exogen.copy_vector"
    bl_label = "Copy Vector"
    bl_description = "Copy the 120 numbers as JSON (works with the browser page and the Python scripts)"

    def execute(self, context):
        context.window_manager.clipboard = json.dumps([round(float(x), 4) for x in get_vector(context.scene.exogen)])
        self.report({"INFO"}, "Copied 120-D vector")
        return {"FINISHED"}


class EXOGEN_OT_paste(bpy.types.Operator):
    bl_idname = "exogen.paste_vector"
    bl_label = "Paste Vector"
    bl_description = "Load a 120-number JSON list from the clipboard"

    def execute(self, context):
        try:
            v = np.array(json.loads(context.window_manager.clipboard), float)
            assert v.shape == (latent.N_DIMS,)
        except Exception:
            self.report({"ERROR"}, "Clipboard does not hold a JSON list of 120 numbers")
            return {"CANCELLED"}
        set_vector(context.scene.exogen, v, "pasted")
        return {"FINISHED"}


class EXOGEN_OT_apply_render(bpy.types.Operator):
    bl_idname = "exogen.apply_render_settings"
    bl_label = "Apply Engine Settings"

    def execute(self, context):
        p = context.scene.exogen
        r = get_renderer(context)
        r.s.engine, r.s.samples, r.s.size, r.s.texture_size = p.engine, p.samples, p.resolution, int(p.texture_size)
        r.apply_settings()
        schedule(textures=True)
        return {"FINISHED"}


class EXOGEN_OT_save(bpy.types.Operator):
    bl_idname = "exogen.save_render"
    bl_label = "Render & Save"
    bl_description = "Render the current alien with the chosen engine and save PNG + vector JSON"

    def execute(self, context):
        p = context.scene.exogen
        _flush()
        out = bpy.path.abspath(p.out_dir)
        os.makedirs(out, exist_ok=True)
        stem = bpy.path.clean_name(p.label) or "alien"
        k = 0
        while os.path.exists(os.path.join(out, f"{stem}_{k:03d}.png")):
            k += 1
        path = os.path.join(out, f"{stem}_{k:03d}.png")
        context.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        with open(path[:-4] + ".json", "w") as f:
            json.dump(dict(label=p.label, species=p.species, seed=p.seed, yaw=p.yaw, lighting=p.lighting,
                           engine=p.engine, vector=[round(float(x), 5) for x in get_vector(p)]), f)
        self.report({"INFO"}, f"Saved {path}")
        return {"FINISHED"}


# ----------------------------------------------------------------------------- UI
class EXOGEN_PT_main(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "EXO-GEN Studio"

    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        if _state["renderer"] is None or PREFIX + "head" not in bpy.data.objects:
            col.operator("exogen.setup", icon="PLAY")
            return
        col.prop(p, "label")
        row = col.row(align=True)
        row.prop(p, "species", text="")
        row.prop(p, "seed")
        col.operator("exogen.sample", icon="FILE_REFRESH")
        col.operator("exogen.individual", icon="COMMUNITY")
        row = col.row(align=True)
        row.operator("exogen.mutate", icon="RNDCURVE")
        row.prop(p, "mutate", text="")
        row = col.row(align=True)
        row.operator("exogen.copy_vector", icon="COPYDOWN")
        row.operator("exogen.paste_vector", icon="PASTEDOWN")
        row = col.row(align=True)
        row.operator("exogen.zero", icon="LOOP_BACK")
        row.prop(p, "live", toggle=True)
        col.separator()
        col.prop(p, "yaw")
        col.prop(p, "lighting")


class EXOGEN_PT_render(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "Render"
    bl_parent_id = "EXOGEN_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        col.prop(p, "engine", text="")
        col.prop(p, "samples")
        col.prop(p, "resolution")
        col.prop(p, "texture_size")
        col.operator("exogen.apply_render_settings")
        col.separator()
        col.prop(p, "out_dir", text="")
        col.operator("exogen.save_render", icon="RENDER_STILL")


def _category_panel(ci, cid, title):
    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        for i in range(ci * 15, ci * 15 + 15):
            col.prop(p, f"d{i:03d}", slider=True)
        op = self.layout.operator("exogen.zero_category", text="Zero this section")
        op.category = ci
    return type(f"EXOGEN_PT_cat_{cid}", (bpy.types.Panel,), dict(
        bl_space_type="VIEW_3D", bl_region_type="UI", bl_category="EXO-GEN",
        bl_label=f"{ci + 1:02d}. {title}", bl_parent_id="EXOGEN_PT_main",
        bl_options={"DEFAULT_CLOSED"} if ci > 1 else set(), draw=draw))


CATEGORY_PANELS = [_category_panel(ci, cid, title) for ci, (cid, title, _) in enumerate(latent.CATEGORIES)]

CLASSES = [ExogenProps, EXOGEN_OT_setup, EXOGEN_OT_sample, EXOGEN_OT_individual, EXOGEN_OT_mutate, EXOGEN_OT_zero,
           EXOGEN_OT_zero_category, EXOGEN_OT_copy, EXOGEN_OT_paste, EXOGEN_OT_apply_render, EXOGEN_OT_save,
           EXOGEN_PT_main, EXOGEN_PT_render, *CATEGORY_PANELS]


@bpy.app.handlers.persistent
def _on_load(_):
    _state["renderer"] = None


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.exogen = PointerProperty(type=ExogenProps)
    bpy.app.handlers.load_post.append(_on_load)


def unregister():
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    del bpy.types.Scene.exogen
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
