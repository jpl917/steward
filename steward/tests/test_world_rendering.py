"""World renderer selection and deferred mesh reads without an Ascend device."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
from PIL import Image

from steward import cli
from steward.authoring.service import restore_builtin_visuals
from steward.viewloop import ViewSettings
from steward.world.rendering import world_renderer
from steward.world.sim import HIDDEN_GROUP, WorldSim
from steward.world.world_view import WorldViewRenderer


@pytest.fixture
def backends(monkeypatch):
    for key in ("NPU_DEVICE", "STEWARD_RENDER_BACKEND", "STEWARD_HYBRID_MANIFEST",
                "STEWARD_HYBRID_SCENE", "STEWARD_HYBRID_ROOT"):
        monkeypatch.delenv(key, raising=False)
    hybrid = SimpleNamespace(HybridNpuRenderer=Mock())
    tex = SimpleNamespace(TexNpuRenderer=Mock())
    monkeypatch.setitem(sys.modules, "steward_npu.renderer_hybrid", hybrid)
    monkeypatch.setitem(sys.modules, "steward_npu.renderer_tex.tex_renderer", tex)
    return hybrid, tex


@pytest.mark.parametrize("command", ["up", "world", "demo", "shuttle", "chores", "cobot"])
def test_new_world_commands_default_to_textures_and_support_flat(command, monkeypatch):
    monkeypatch.setattr(cli, f"cmd_{command}", lambda args: args.appearance)
    assert cli.main([command]) == "textured"
    assert cli.main([command, "--appearance", "flat"]) == "flat"


def test_preview_resume_does_not_reuse_a_hybrid_frame(tmp_path, monkeypatch, backends):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from render_world_gallery import _can_resume

    Image.new("RGB", (8, 6)).save(tmp_path / "room.jpg")
    meta = dict(name="room", backend="npu_hybrid", appearance="textured", width=8, height=6)
    record = tmp_path / "room.json"
    record.write_text(json.dumps(meta))
    monkeypatch.setenv("NPU_DEVICE", "0")
    assert not _can_resume(tmp_path, "room", 8, 6)
    record.write_text(json.dumps(meta | {"backend": "npu_tex"}))
    assert _can_resume(tmp_path, "room", 8, 6)
    assert not _can_resume(tmp_path, "room", 16, 12)


def test_pre_texture_scenes_get_matching_visuals_without_overwriting_authored_geometry(kitchen_scene):
    scene = json.loads(json.dumps(kitchen_scene))
    for entity in scene["entities"]:
        for link in entity["body"]["links"]:
            link["geometry"].pop("visual", None)
    objects = {e["id"]: e["body"]["links"][0]["geometry"] for e in scene["entities"]}
    objects["w:plate-1"]["collision"][0]["size"][0] *= 2
    objects["w:cup-1"]["visual"] = [{"kind": "custom"}]
    restore_builtin_visuals("my-kitchen", scene)
    assert "visual" not in objects["w:table-1"]
    restore_builtin_visuals("phase0-kitchen", scene)
    assert objects["w:table-1"]["visual"][0]["when"] == "textured"
    assert "visual" not in objects["w:plate-1"]
    assert objects["w:cup-1"]["visual"] == [{"kind": "custom"}]


def test_world_keeps_local_rendering_and_accepts_explicit_backends(monkeypatch, backends):
    hybrid, tex = backends
    native = Mock()
    monkeypatch.setattr(mujoco, "Renderer", native)
    model = object()
    assert world_renderer(model, 120, 160, scene=None) is native.return_value
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "npu_hybrid")
    with pytest.raises(ValueError, match="NPU_DEVICE"):
        world_renderer(model, 120, 160, scene=None)
    monkeypatch.setenv("NPU_DEVICE", "0")
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "mujoco")
    assert world_renderer(model, 120, 160, scene=None) is native.return_value
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "npu_tex")
    assert world_renderer(model, 120, 160, scene=None) is tex.TexNpuRenderer.return_value
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "typo")
    with pytest.raises(ValueError, match="STEWARD_RENDER_BACKEND"):
        world_renderer(model, 120, 160, scene=None)
    hybrid.HybridNpuRenderer.assert_not_called()


def test_ascend_render_requires_a_card_and_uses_its_own_adapter(monkeypatch, backends):
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "ascend_render")
    model = object()
    with pytest.raises(ValueError, match="NPU_DEVICE"):
        world_renderer(model, 120, 160, scene=None)
    adapter = Mock()
    monkeypatch.setitem(sys.modules, "ascend_render.renderer.world", SimpleNamespace(AscendRenderer=adapter))
    monkeypatch.setenv("NPU_DEVICE", "0")
    assert world_renderer(model, 120, 160, scene=None) is adapter.return_value
    adapter.assert_called_once_with(model, 120, 160)


def test_assigned_npu_draws_mesh_even_with_previous_hybrid_settings(monkeypatch, backends):
    hybrid, tex = backends
    monkeypatch.setenv("NPU_DEVICE", "0")
    monkeypatch.setenv("STEWARD_HYBRID_MANIFEST", "unused.json")
    model = object()
    assert world_renderer(model, 120, 160, scene=None) is tex.TexNpuRenderer.return_value
    tex.TexNpuRenderer.assert_called_once_with(model, 120, 160)
    hybrid.HybridNpuRenderer.assert_not_called()


@pytest.mark.parametrize("source", [None, "STEWARD_HYBRID_MANIFEST", "STEWARD_HYBRID_SCENE"])
def test_explicit_hybrid_delegates_configuration_to_the_adapter(monkeypatch, backends, source):
    hybrid, tex = backends
    native = mujoco.Renderer
    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "npu_hybrid")
    monkeypatch.setenv("NPU_DEVICE", "1")
    if source:
        monkeypatch.setenv(source, "custom.json")
    model = object()
    result = world_renderer(model, 120, 160, scene=None)
    assert result is hybrid.HybridNpuRenderer.return_value
    hybrid.HybridNpuRenderer.assert_called_once_with(model, 120, 160)
    tex.TexNpuRenderer.assert_not_called()
    assert mujoco.Renderer is native


@pytest.mark.parametrize("backend", ["npu_hybrid", "npu_dynamic"])
def test_gallery_rejects_manual_backends_before_loading_scenes(monkeypatch, tmp_path, capsys, backend):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import render_world_gallery as gallery

    monkeypatch.setenv("STEWARD_RENDER_BACKEND", backend)
    out = tmp_path / "gallery"
    monkeypatch.setattr(sys, "argv", ["render_world_gallery.py", "--out", str(out), "--resume"])
    with pytest.raises(SystemExit) as error:
        gallery.main()
    assert error.value.code == 2 and not out.exists()
    assert "manual World run" in capsys.readouterr().err
    with pytest.raises(ValueError, match="npu_tex or mujoco"):
        gallery.render_frame("phase0-kitchen", tmp_path, out, 160, 120)


def test_fitted_visual_meshes_keep_contact_bounds_and_ideal_colours(kitchen_scene):
    flat = WorldSim(kitchen_scene, appearance="flat")
    textured = WorldSim(kitchen_scene)
    try:
        assert textured.model.nmesh > flat.model.nmesh
        np.testing.assert_array_equal(textured.model.body_mass, flat.model.body_mass)
        np.testing.assert_array_equal(textured.data.qpos, flat.data.qpos)
        for entity in flat.template.entities:
            assert textured._appearance(entity, None) == flat._appearance(entity, None)
            base, current = (sim.entity_obb(entity.id) for sim in (flat, textured))
            np.testing.assert_allclose(current.size, base.size, atol=1e-6)
            np.testing.assert_allclose(current.center, base.center, atol=1e-6)
    finally:
        textured.stop()
        flat.stop()


def test_free_camera_keeps_cutaway_until_deferred_render_finishes(monkeypatch, backends, kitchen_scene):
    _, tex = backends
    monkeypatch.setenv("NPU_DEVICE", "0")
    sim = WorldSim(kitchen_scene)
    assert sim.appearance == "textured"
    assert sim.model.nmesh > 0 and sim.model.ntex > 0
    camera = {"lookat": [0, 0, 0.5], "distance": 8, "azimuth": 90, "elevation": -50}
    walls = sim.cutaway_walls(camera)
    assert walls
    groups = sim.model.geom_group.copy()
    models = []

    def deferred(model, height, width):
        models.append(model)
        renderer = Mock()
        renderer.scene.flags = {}

        def render():
            assert (model.geom_group[walls] == HIDDEN_GROUP).all()
            return np.zeros((height, width, 3), dtype=np.uint8)

        renderer.render.side_effect = render
        return renderer

    tex.TexNpuRenderer.side_effect = deferred
    view = WorldViewRenderer(lambda: sim, lambda: sim.appearance)
    try:
        sim.render(camera, 160, 120)
        view.render(ViewSettings(camera, 1, 160, 120))
        assert len(models) == 2 and models[0] is sim.model and models[1] is not sim.model
        for model in models:
            np.testing.assert_array_equal(model.geom_group, groups)
    finally:
        view.close()
        sim.stop()


@pytest.mark.parametrize(("mode", "completed"), [("depth", 1), ("segmentation", 2)])
def test_rgbd_restores_the_camera_on_a_failed_pass(monkeypatch, backends, kitchen_scene, mode, completed):
    _, tex = backends
    monkeypatch.setenv("NPU_DEVICE", "0")
    monkeypatch.delenv("STEWARD_SEG_NOMSAA_FIX", raising=False)
    sim = WorldSim(kitchen_scene)
    near = sim.model.vis.map.znear
    renderer = tex.TexNpuRenderer.return_value
    renderer.scene.flags = {}
    renderer.render.side_effect = [np.zeros(1)] * completed + [RuntimeError("render failed")]
    try:
        with pytest.raises(RuntimeError, match="render failed"):
            sim.rgbd("w:robot-1", "wide_camera")
        getattr(renderer, f"disable_{mode}_rendering").assert_called_once_with()
        assert sim.model.vis.map.znear == near
    finally:
        sim.stop()


def test_ascend_benchmark_routing(monkeypatch, tmp_path):
    from steward import benchmark

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks/robot_ports"))
    import renderer_factory as factory

    monkeypatch.setenv("STEWARD_RENDER_BACKEND", "ascend_render")
    monkeypatch.delenv("STEWARD_BENCH_RENDERER", raising=False)
    monkeypatch.setenv("NPU_DEVICE", "2")
    assert factory.renderer_choice() == benchmark._benchmark_renderer("aloha") == "ascend_render"
    assert benchmark._benchmark_renderer("calvin") == "native"
    monkeypatch.setitem(sys.modules, "ascend_render.renderer.world", SimpleNamespace(AscendRenderer=Mock))
    renderer = factory.load_mujoco_renderer(object(), hide_groups=())
    assert renderer.renderer_cls is Mock
    assert renderer.option.geomgroup[0]
    _, env = benchmark._command(
        tmp_path, {"python": "python", "port": ["port.py"]}, {}, "test", 8000, tmp_path, "ascend_render"
    )
    assert env["NPU_DEVICE"] == "2"
    assert factory.parse_renderer(env["STEWARD_BENCH_RENDERER"])[0] == "plugin"
    monkeypatch.setenv("STEWARD_BENCH_RENDERER", "native")
    assert factory.is_native() and benchmark._benchmark_renderer("aloha") == "native"
    assert factory.parse_renderer("t2")[0] == "npu_tex"


def test_ascend_primitive_geometry(monkeypatch):
    # Geometry construction is independent of the device kernels.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from ascend_render.renderer.assets import primitive

    for kind, size, expected in [
        ("plane", "0 2 .1", [6, 2, 0]),
        ("sphere", ".2", [.2, .2, .2]),
        ("capsule", ".1 .3", [.1, .1, .4]),
        ("ellipsoid", ".2 .3 .4", [.2, .3, .4]),
    ]:
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><statistic extent="3"/><worldbody><geom type="{kind}" size="{size}"/></worldbody></mujoco>'
        )
        vertices, normals, uv, faces = primitive(model, 0)
        np.testing.assert_allclose(np.max(np.abs(vertices), axis=0), expected)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
        assert np.isfinite(uv).all() and 0 <= faces.min() <= faces.max() < len(vertices)
