"""EXO-GEN slider & bauplan studio for Blender:
10 categorical structural traits + 120 continuous sliders in the 3D View sidebar (N panel, "EXO-GEN" tab),
live preview in the viewport, same mesh/texture/material code as the Python stimulus & inversion pipeline."""

import json
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .exogen import expressions, latent
from .exogen.render import AlienRenderer, RenderSettings, LIGHT_PRESETS, PREFIX

# Dimensions that affect textures vs. 3D geometry (avoids unnecessary mesh rebuilds on pure pigment edits)
TEXTURE_DIMS = {16, 21, 22, 23, 27, 31, 36, 38, 41, 48, 49, 50, 55} | set(range(75, 110))
PURE_TEXTURE_DIMS = {21, 22, 23, 27, 75, 78, 79, 81, 84, 85, 86, 87, 88} | set(range(90, 110))
TEXTURE_ONLY_CATS = {"integument_only_unused"}  # most categorical traits affect geometry or both

_state = {"renderer": None, "suspend": False, "geom": False, "tex": False}


# ----------------------------------------------------------------------------- renderer + scheduling
def get_renderer(context):
    r = _state["renderer"]
    p = context.scene.exogen
    if r is None or r.scene != context.scene:
        settings = RenderSettings(
            engine=p.engine,
            size=p.resolution,
            samples=p.samples,
            texture_size=int(p.texture_size),
            lighting=p.lighting,
        )
        r = AlienRenderer(settings, own_scene=False)
        _state["renderer"] = r
    return r


def get_vector(props) -> np.ndarray:
    return np.array([getattr(props, f"d{i:03d}") for i in range(latent.N_DIMS)], dtype=np.float32)


def get_cats(props) -> dict[str, str]:
    return {cid: getattr(props, f"cat_{cid}") for cid in latent.CAT_NAMES}


def get_expr(props) -> np.ndarray:
    return np.array([getattr(props, f"e{i:02d}") for i in range(expressions.N_EXPRESSIONS)], dtype=np.float32)


def set_genome(props, v, cats: dict[str, str] | None = None, label: str | None = None):
    _state["suspend"] = True
    try:
        v_arr = np.clip(np.asarray(v, float), -1, 1)
        for i, x in enumerate(v_arr):
            setattr(props, f"d{i:03d}", float(x))
        norm_c = latent.normalize_cats(cats, v_arr) if cats is not None else None
        if norm_c is not None:
            for cid, val in norm_c.items():
                setattr(props, f"cat_{cid}", val)
        props.initialized = True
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
        p = ctx.scene.exogen
        v = get_vector(p)
        cats = get_cats(p)
        expr = get_expr(p)
        if _state["geom"]:
            _state["geom"] = False
            r.update_geometry(v, cats=cats, expr=expr)
            r.set_pose(p.yaw, 1.0, expr=expr)
        if _state["tex"]:
            _state["tex"] = False
            r.update_textures(v, cats=cats, expr=expr)
    except Exception as e:
        print("[EXO-GEN] update failed:", e)
    for area in (ctx.screen.areas if ctx.screen else []):
        if area.type == "VIEW_3D":
            area.tag_redraw()
    return None


def schedule(geometry: bool = False, textures: bool = False, delay: float = 0.025):
    _state["geom"] |= geometry
    _state["tex"] |= textures
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    bpy.app.timers.register(_flush, first_interval=0.10 if _state["tex"] else delay)


def _dim_update(i: int):
    def fn(self, context):
        if _state["suspend"] or not self.live:
            return
        if i == 110:
            return
        schedule(geometry=(i not in PURE_TEXTURE_DIMS), textures=(i in TEXTURE_DIMS))
    return fn


def _cat_update(cid: str):
    def fn(self, context):
        if _state["suspend"] or not self.live:
            return
        need_geom = cid != "biolum_pattern"
        need_tex = cid in {"eye_count", "eye_type", "nose_type", "mouth_type", "integument", "biolum_pattern"}
        schedule(geometry=need_geom, textures=need_tex)
    return fn


# ----------------------------------------------------------------------------- properties
def _lighting_update(self, context):
    if _state["renderer"] is not None:
        _state["renderer"].set_lighting(self.lighting)


def _pose_update(self, context):
    if _state["renderer"] is not None:
        _state["renderer"].set_pose(self.yaw, 1.0, expr=get_expr(self))


def _active_expr_update(self, context):
    if _state["suspend"]:
        return
    _state["suspend"] = True
    try:
        idx = expressions.EXPRESSION_INDEX.get(self.active_expr, -1)
        for i in range(expressions.N_EXPRESSIONS):
            setattr(self, f"e{i:02d}", float(self.expr_intensity) if i == idx else 0.0)
    finally:
        _state["suspend"] = False
    if self.live:
        schedule(geometry=True, textures=True)


def _expr_channel_update(self, context):
    if _state["suspend"] or not self.live:
        return
    schedule(geometry=True, textures=True)


def _make_props():
    ann = {
        "initialized": BoolProperty(default=False),
        "label": StringProperty(name="Specimen", default="untitled"),
        "species": EnumProperty(
            name="Species",
            items=[(s, s.capitalize(), "") for s in latent.SPECIES_NAMES],
            default="spire",
        ),
        "seed": IntProperty(name="Seed", default=1, min=0),
        "live": BoolProperty(name="Live update", default=True),
        "engine": EnumProperty(
            name="Engine",
            items=[("EEVEE", "Eevee (fast)", ""), ("CYCLES", "Cycles (path traced)", "")],
            default="EEVEE",
        ),
        "samples": IntProperty(name="Samples", default=32, min=1, max=4096),
        "resolution": IntProperty(name="Resolution", default=768, min=64, max=4096),
        "texture_size": EnumProperty(
            name="Texture",
            items=[("512", "512", ""), ("1024", "1024", ""), ("2048", "2048", "")],
            default="1024",
        ),
        "lighting": EnumProperty(
            name="Lighting",
            items=[(k, k.capitalize(), "") for k in LIGHT_PRESETS],
            default="studio",
            update=_lighting_update,
        ),
        "yaw": FloatProperty(name="Head turn", default=0.0, min=-90, max=90, update=_pose_update),
        "mutate": FloatProperty(name="Mutation size", default=0.12, min=0.0, max=1.0),
        "out_dir": StringProperty(name="Save to", subtype="DIR_PATH", default="//exogen_renders/"),
        "active_expr": EnumProperty(
            name="Display",
            items=[("neutral", "Neutral (0.00)", "Zero expression baseline")]
            + [(eid, f"{i + 1:02d}. {lbl}", desc) for i, (eid, lbl, desc) in enumerate(expressions.EXPRESSION_SPECS)],
            default="neutral",
            update=_active_expr_update,
        ),
        "expr_intensity": FloatProperty(
            name="Intensity",
            default=0.0,
            min=0.0,
            max=1.0,
            precision=2,
            update=_active_expr_update,
        ),
    }
    for i, (eid, lbl, desc) in enumerate(expressions.EXPRESSION_SPECS):
        ann[f"e{i:02d}"] = FloatProperty(
            name=f"{i + 1:02d} {lbl}",
            min=0.0,
            max=1.0,
            default=0.0,
            precision=2,
            description=desc,
            update=_expr_channel_update,
        )
    for cid, label, opts in latent.CATEGORICAL_TRAITS:
        ann[f"cat_{cid}"] = EnumProperty(
            name=label,
            items=[(o, o.replace("_", " ").title(), "") for o in opts],
            default=latent.DEFAULT_CATS[cid],
            update=_cat_update(cid),
        )
    for i, name in enumerate(latent.DIM_NAMES):
        ann[f"d{i:03d}"] = FloatProperty(
            name=name,
            min=-1.0,
            max=1.0,
            default=0.0,
            precision=2,
            description=f"D{i + 1:03d} {name}",
            update=_dim_update(i),
        )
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
        for name in ("Cube", "Light"):
            ob = context.scene.objects.get(name)
            if ob is not None:
                ob.hide_render = ob.hide_viewport = True
        r = get_renderer(context)
        r.s.engine, r.s.samples, r.s.size, r.s.texture_size = p.engine, p.samples, p.resolution, int(p.texture_size)
        r.apply_settings()
        if not p.initialized:
            v, cats = latent.sample_genome(p.seed, p.species)
            set_genome(p, v, cats, f"{p.species}-{p.seed}")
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
    bl_description = "Draw a new random alien genome (categorical bauplan + 120-D continuous) of the chosen species"
    next_seed: BoolProperty(default=True)

    def execute(self, context):
        p = context.scene.exogen
        if self.next_seed:
            p.seed += 1
        v, cats = latent.sample_genome(p.seed, p.species)
        set_genome(p, v, cats, f"{p.species}-{p.seed}")
        return {"FINISHED"}


class EXOGEN_OT_individual(bpy.types.Operator):
    bl_idname = "exogen.individual"
    bl_label = "New Individual (Same Species)"
    bl_description = "Keep categorical bauplan & macro traits; redraw individual facial proportions and eigen-identity"

    def execute(self, context):
        p = context.scene.exogen
        p.seed += 1
        v, cats = latent.sample_individual_genome(get_vector(p), get_cats(p), p.seed)
        base_lbl = p.label.split("/")[0]
        set_genome(p, v, cats, f"{base_lbl}/ind{p.seed}")
        return {"FINISHED"}


class EXOGEN_OT_mutate(bpy.types.Operator):
    bl_idname = "exogen.mutate"
    bl_label = "Mutate"
    bl_description = "Deterministically perturb continuous dimensions around the current specimen"

    def execute(self, context):
        p = context.scene.exogen
        p.seed += 1
        rng = latent._rng(f"mut|{p.seed}")
        set_genome(p, get_vector(p) + rng.uniform(-p.mutate, p.mutate, latent.N_DIMS), None)
        return {"FINISHED"}


class EXOGEN_OT_zero(bpy.types.Operator):
    bl_idname = "exogen.zero"
    bl_label = "Zero Continuous"
    bl_description = "Reset all 120 continuous dimensions to 0.0 (preserving current categorical bauplan)"

    def execute(self, context):
        set_genome(context.scene.exogen, np.zeros(latent.N_DIMS), None, "zero")
        return {"FINISHED"}


class EXOGEN_OT_reset_expr(bpy.types.Operator):
    bl_idname = "exogen.reset_expression"
    bl_label = "Reset Neutral Expression"
    bl_description = "Zero all 10 expression display channels while preserving specimen identity"

    def execute(self, context):
        p = context.scene.exogen
        _state["suspend"] = True
        try:
            p.active_expr = "neutral"
            p.expr_intensity = 0.0
            for i in range(expressions.N_EXPRESSIONS):
                setattr(p, f"e{i:02d}", 0.0)
        finally:
            _state["suspend"] = False
        schedule(geometry=True, textures=True)
        return {"FINISHED"}


class EXOGEN_OT_zero_category(bpy.types.Operator):
    bl_idname = "exogen.zero_category"
    bl_label = "Zero Section"
    category: IntProperty()

    def execute(self, context):
        p = context.scene.exogen
        v = get_vector(p)
        v[self.category * 15:(self.category + 1) * 15] = 0
        set_genome(p, v, None)
        return {"FINISHED"}


class EXOGEN_OT_copy(bpy.types.Operator):
    bl_idname = "exogen.copy_vector"
    bl_label = "Copy Genome"
    bl_description = "Copy categorical bauplan + 120 continuous numbers as JSON"

    def execute(self, context):
        p = context.scene.exogen
        payload = {
            "cats": get_cats(p),
            "vector": [round(float(x), 4) for x in get_vector(p)],
        }
        context.window_manager.clipboard = json.dumps(payload)
        self.report({"INFO"}, "Copied EXO-GEN genome (10 categorical + 120 continuous)")
        return {"FINISHED"}


class EXOGEN_OT_paste(bpy.types.Operator):
    bl_idname = "exogen.paste_vector"
    bl_label = "Paste Genome"
    bl_description = "Load a genome JSON object {'cats': ..., 'vector': [...]} or a 120-number JSON list"

    def execute(self, context):
        try:
            raw = json.loads(context.window_manager.clipboard)
            if isinstance(raw, dict) and "vector" in raw:
                v = np.array(raw["vector"], float)
                cats = raw.get("cats")
            else:
                v = np.array(raw, float)
                cats = latent.infer_cats_from_vector(v)
            assert v.shape == (latent.N_DIMS,)
        except Exception:
            self.report({"ERROR"}, "Clipboard must hold a genome JSON object or a 120-number list")
            return {"CANCELLED"}
        set_genome(context.scene.exogen, v, cats, "pasted")
        return {"FINISHED"}


def _sync_render_settings(context):
    p = context.scene.exogen
    r = get_renderer(context)
    tex_changed = r.s.texture_size != int(p.texture_size)
    r.s.engine, r.s.samples, r.s.size, r.s.texture_size = p.engine, p.samples, p.resolution, int(p.texture_size)
    r.s.lighting = p.lighting
    r.apply_settings()
    r.set_lighting(p.lighting)
    return tex_changed


class EXOGEN_OT_apply_render(bpy.types.Operator):
    bl_idname = "exogen.apply_render_settings"
    bl_label = "Apply Engine Settings"

    def execute(self, context):
        _sync_render_settings(context)
        schedule(textures=True)
        return {"FINISHED"}


class EXOGEN_OT_save(bpy.types.Operator):
    bl_idname = "exogen.save_render"
    bl_label = "Render & Save"
    bl_description = "Apply current render settings, render PNG, and save companion genome JSON"

    def execute(self, context):
        p = context.scene.exogen
        tex_changed = _sync_render_settings(context)
        if bpy.app.timers.is_registered(_flush):
            bpy.app.timers.unregister(_flush)
        if tex_changed:
            _state["tex"] = True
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
            json.dump(
                dict(
                    label=p.label,
                    species=p.species,
                    seed=p.seed,
                    yaw=p.yaw,
                    lighting=p.lighting,
                    engine=p.engine,
                    cats=get_cats(p),
                    expression={
                        expressions.EXPRESSION_NAMES[i]: round(float(x), 4)
                        for i, x in enumerate(get_expr(p))
                    },
                    vector=[round(float(x), 5) for x in get_vector(p)],
                ),
                f,
                indent=2,
            )
        self.report({"INFO"}, f"Saved {path}")
        return {"FINISHED"}


# ----------------------------------------------------------------------------- UI
class EXOGEN_PT_main(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "EXO-GEN Studio"

    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        if _state["renderer"] is None or PREFIX + "head" not in context.scene.objects:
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


class EXOGEN_PT_bauplan(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "00. Bauplan (10 Categorical)"
    bl_parent_id = "EXOGEN_PT_main"

    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        for cid, _, _ in latent.CATEGORICAL_TRAITS:
            col.prop(p, f"cat_{cid}")


class EXOGEN_PT_expressions(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "00b. Expression Display (10 States)"
    bl_parent_id = "EXOGEN_PT_main"

    def draw(self, context):
        p = context.scene.exogen
        col = self.layout.column(align=True)
        col.prop(p, "active_expr")
        col.prop(p, "expr_intensity", slider=True)
        col.operator("exogen.reset_expression", icon="LOOP_BACK")
        col.separator()
        col.label(text="10 Blendable State Channels:")
        for i in range(expressions.N_EXPRESSIONS):
            col.prop(p, f"e{i:02d}", slider=True)


class EXOGEN_PT_render(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category, bl_label = "VIEW_3D", "UI", "EXO-GEN", "Render & Export"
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

CLASSES = [
    ExogenProps,
    EXOGEN_OT_setup,
    EXOGEN_OT_sample,
    EXOGEN_OT_individual,
    EXOGEN_OT_mutate,
    EXOGEN_OT_zero,
    EXOGEN_OT_reset_expr,
    EXOGEN_OT_zero_category,
    EXOGEN_OT_copy,
    EXOGEN_OT_paste,
    EXOGEN_OT_apply_render,
    EXOGEN_OT_save,
    EXOGEN_PT_main,
    EXOGEN_PT_bauplan,
    EXOGEN_PT_expressions,
    EXOGEN_PT_render,
    *CATEGORY_PANELS,
]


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
