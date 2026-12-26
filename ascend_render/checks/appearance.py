"""NPU regression for shared textures, scene lights, background and instance IDs."""

import mujoco as mj
import numpy as np

from renderer.world import AscendRenderer


def check():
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
