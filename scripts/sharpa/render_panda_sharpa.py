"""Render the mounted Sharpa Wave and Panda in the official arm home pose."""

from render_utils import mujoco, orbit_camera, save_views, wrist_view
from build_panda_sharpa import MODEL_XML, PREFIX, assert_dimensions, home_data


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    assert_dimensions(model)
    data = home_data(model)
    wrist = PREFIX + "wrist_site"
    save_views(model, data, {
        "panda_sharpa_mounted_full.png": orbit_camera(model, [.29, 0, .44], [1.1, -2, .69], 1.55),
    })
    # Keep the wrist and flange as context in the two hand close-ups.
    for link in range(7):
        model.geom_group[model.geom_bodyid == model.body(f"link{link}").id] = 5
    save_views(model, data, {
        "panda_sharpa_mounted_palm.png": wrist_view(model, data, wrist, (1, 0, -.085)),
        "panda_sharpa_mounted_side.png": wrist_view(model, data, wrist, (.22, -1, -.14)),
    })


if __name__ == "__main__":
    main()
