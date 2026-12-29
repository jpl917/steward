"""NPU regression for shared textures, scene lights, background and instance IDs."""

import mujoco as mj
import numpy as np

from renderer.world import AscendRenderer


def check_clipping():
    # In a 10 m scene the default frustum clips a grasp 7 cm from the camera.
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <statistic extent="10"/>
      <worldbody>
        <camera name="wrist"/>
        <geom type="box" size=".02 .02 .005" pos="0 0 -.075" rgba="1 0 0 1"/>
        <geom type="box" size="1 1 .01" pos="0 0 -.51" rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>
    """)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    default = model.vis.map.znear
    with AscendRenderer(model, 96, 128) as r:
        # Changing the sensor clip plane must also refresh the cached graph.
        for ratio, expected_id, distance in [(default, 0, 0.07), (0.008, 1, 0.5), (default, 0, 0.07)]:
            model.vis.map.znear = ratio
            original = model.vis.map.znear
            r.update_scene(data, camera="wrist")
            r.enable_depth_rendering()
            depth = r.render()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            ids = r.render()
            r.disable_segmentation_rendering()
            assert model.vis.map.znear == original
            assert ids[48, 64, 0] == expected_id
            np.testing.assert_allclose(depth[48, 64], distance, atol=1e-5)


def check_worktop():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <camera name="cam" pos="0 0 2"/>
        <light name="ascend_key" pos="0 0 6" diffuse="1 .1 0" ambient=".1 .1 .1"/>
        <light name="ascend_fill_left" pos="-1 0 1" diffuse=".5 0 0"/>
        <light name="ascend_fill_right" pos="1 0 1" diffuse="0 0 0"/>
        <geom name="ascend_worktop" type="box" size=".6 .35 .025" rgba=".8 .8 .8 1"/>
      </worldbody>
    </mujoco>
    """)
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    with AscendRenderer(model, 64, 64) as r:
        for channel in (0, 2):
            r.update_scene(d, camera="cam")
            rgb = r.render()[32, 32]
            assert rgb[channel] > rgb[2 - channel] + 50
            model.light_diffuse[:] = model.light_diffuse[:, ::-1].copy()


def check_cube():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <visual><headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>
      <asset>
        <texture name="cube" type="cube" builtin="flat" width="8" height="8"/>
        <material name="paint" texture="cube"/>
      </asset>
      <worldbody>
        <camera name="top" pos="0 0 2"/>
        <camera name="side" pos="2 0 0" xyaxes="0 1 0 0 0 1"/>
        <geom type="box" size=".4 .4 .4" material="paint"/>
      </worldbody>
    </mujoco>
    """)
    model.tex_data.reshape(6, -1, 3)[[0, 4]] = [[[220, 0, 0]], [[0, 220, 0]]]
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    with AscendRenderer(model, 64, 64) as r:
        for camera, expected in (("top", [0, 220, 0]), ("side", [220, 0, 0])):
            r.update_scene(d, camera=camera)
            np.testing.assert_allclose(r.render()[32, 32], expected, atol=2)


def check_highlights():
    # A neutral highlight must remain visible on a black surface.
    xml = """
    <mujoco>
      <visual><headlight active="0"/></visual>
      <worldbody>
        <camera name="cam" pos="0 0 2"/>
        <light type="directional" dir="0 0 -1" diffuse="0 0 0" specular="1 1 1" castshadow="false"/>
        {extra}
        <geom type="box" size=".5 .5 .01" rgba="0 0 0 1"/>
      </worldbody>
    </mujoco>
    """

    def render(extra):
        model = mj.MjModel.from_xml_string(xml.format(extra=extra))
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        with AscendRenderer(model, 64, 64) as r:
            r.update_scene(d, camera="cam")
            return r.render()

    rgb = render("")
    np.testing.assert_allclose(rgb[32, 32], 127, atol=2)
    assert rgb[32, 32, 0] > rgb[32, 16, 0]

    # The three-light rig interpolates four equal corner highlights across this face.
    off = '<light type="directional" diffuse="0 0 0" specular="0 0 0" castshadow="{}"/>'
    rgb = render(off.format("true") + off.format("false"))
    cosine = 1.99 / np.sqrt(1.99**2 + 2 * 0.5**2)
    expected = 127.5 * ((1 + cosine) / 2) ** 32
    np.testing.assert_allclose(rgb[32, [16, 32]], expected, atol=2)


def check():
    check_highlights()
    check_worktop()
    check_cube()
    check_clipping()
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <visual><headlight active="0"/></visual>
      <asset>
        <texture type="skybox" builtin="flat" rgb1=".2 .3 .4" rgb2=".4 .3 .2" width="16" height="16"/>
        <texture name="paint" type="2d" builtin="flat" rgb1=".8 .8 .8" width="16" height="16"/>
        <material name="left" texture="paint" rgba="1 .25 .25 1" roughness="0" metallic="0"/>
        <material name="right" texture="paint" rgba=".25 .25 1 1" roughness="1" metallic="0"/>
      </asset>
      <worldbody>
        <camera name="cam" pos="0 0 2" fovy="55"/>
        <light type="directional" diffuse=".5 .2 .5" specular="0 0 0" castshadow="false"/>
        <body pos="-.45 0 1">
          <joint type="slide" axis="1 0 0"/>
          <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          <light diffuse=".4 .4 .4" specular="0 0 0" cutoff="16" castshadow="false"/>
        </body>
        <geom type="box" size=".32 .4 .05" pos="-.45 0 0" material="left"/>
        <geom type="box" size=".32 .4 .05" pos=".45 0 0" material="right"/>
      </worldbody>
    </mujoco>
    """)
    d = mj.MjData(model)
    original = model.mat_rgba.copy()
    frames = []
    with AscendRenderer(model, 128, 128) as r:
        for x in (0.0, 0.9):
            d.qpos[0] = x
            mj.mj_forward(model, d)
            r.update_scene(d, camera="cam")
            rgb = r.render()
            r.enable_segmentation_rendering()
            ids = r.render()
            r.disable_segmentation_rendering()
            np.testing.assert_array_equal(ids[64, [36, 92], 0], [0, 1])
            assert ids[0, 0, 0] == -1
            np.testing.assert_allclose(rgb[0, 0], [102, 76, 51], atol=2)
            frames.append(rgb[64, [36, 92]].astype(float))
        # Task labels merge static scenery without changing MuJoCo's default IDs.
        r.enable_segmentation_rendering(task=True)
        task = r.render()
        assert task.shape == (128, 128) and task[0, 0] == -1
        np.testing.assert_array_equal(task[64, [36, 92]], [0, 0])
        r.enable_segmentation_rendering()
        np.testing.assert_array_equal(r.render(), ids)
        r.disable_segmentation_rendering()
        # Lighting changes between episodes must invalidate the cached shading.
        model.light_diffuse[0] = 0
        r.update_scene(d, camera="cam")
        np.testing.assert_array_equal(r.render()[64, 36], [0, 0, 0])
    left, right = frames
    assert left[0, 0] > right[0, 0] + 50 and right[1, 2] > left[1, 2] + 50
    np.testing.assert_allclose(right[0], [102, 10, 26], atol=3)
    np.testing.assert_allclose(left[1], [26, 10, 102], atol=3)
    np.testing.assert_array_equal(model.mat_rgba, original)


if __name__ == "__main__":
    check()
    print("Appearance checks passed")
