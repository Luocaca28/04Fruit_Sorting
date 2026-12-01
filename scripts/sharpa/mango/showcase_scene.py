"""Dress an archived Day 9 model for MuJoCo pose replay."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET


def xyz(values):
    return " ".join(f"{value:.8g}" for value in values)


def build_scene(run: Path, output: Path) -> Path:
    tree = ET.parse(run / "scene.xml")
    root = tree.getroot()
    root.set("model", "Mango grading workstation - Day 9 visualization")
    for element in root.iter():
        for key, value in element.attrib.copy().items():
            if key.startswith("file"):
                element.set(key, os.path.relpath((run / value).resolve(), output.resolve()))

    visual = root.find("visual")
    visual.find("global").attrib.update(offwidth="1920", offheight="1080", fovy="39")
    visual.find("headlight").attrib.update(ambient=".29 .30 .32", diffuse=".44 .46 .48", specular=".17 .17 .17")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "map", znear=".004", zfar="12", fogstart="5", fogend="10")
    ET.SubElement(visual, "rgba", haze=".37 .44 .47 1")
    assets = root.find("asset")
    world = root.find("worldbody")
    finishes = {
        "bench_top": (".38 .47 .50 1", ".25", ".36"),
        "bench_leg": (".53 .60 .62 1", ".27", ".38"),
        "bench_rail": (".35 .43 .45 1", ".25", ".31"),
    }
    for name, (color, specular, shininess) in finishes.items():
        material = assets.find(f"material[@name='{name}']")
        material.attrib.pop("texture")
        material.attrib.update(rgba=color, specular=specular, shininess=shininess)

    world.find("geom[@name='floor']").set("rgba", ".39 .45 .47 1")
    world.find("geom[@name='panda_mount']").set("rgba", ".16 .23 .26 1")
    world.find("light[@name='overhead_key']").attrib.update(
        pos="-.65 -1.65 2.60", dir=".40 .63 -.80", diffuse=".67 .66 .59",
        ambient=".07 .065 .061", specular=".19 .19 .18",
    )
    world.find("light[@name='overhead_fill']").attrib.update(
        pos="1.2 1.4 2.4", dir="-.23 -.45 -.73", diffuse=".31 .36 .40",
    )

    def box(name, center, half, color, **attributes):
        return ET.SubElement(world, "geom", name="showcase_" + name, type="box", pos=xyz(center),
                             size=xyz(half), rgba=color, contype="0", conaffinity="0", group="2", **attributes)

    dark = ".10 .16 .18 1"
    steel = ".54 .63 .66 1"
    teak = ".17 .45 .44 1"
    floor_mark = ".62 .50 .27 1"
    # Background architecture lies outside the working envelope.
    box("wall", (.55, .95, 1.10), (2.60, .055, 1.10), ".60 .68 .72 1")
    box("wall_skirt", (.55, .884, .145), (2.60, .010, .145), ".34 .44 .47 1")
    box("wall_rail", (.55, .881, .82), (2.60, .018, .015), ".35 .47 .50 1")
    box("wall_top_rail", (.55, .881, 1.58), (2.60, .018, .010), ".63 .72 .75 1")
    for index in range(10):
        x = -1.88 + index * .53
        box(f"wall_joint_{index}", (x, .891, 1.31), (.005, .006, .93), ".48 .58 .61 1")
    # Floor lines are sub-millimetre paint geometry. The table, pedestal and their collision bodies are retained.
    for index, x in enumerate((-.28, 1.69)):
        box(f"floor_lane_end_{index}", (x, .12, .0004), (.011, .67, .0004), floor_mark)
    for index, y in enumerate((-.55, .79)):
        box(f"floor_lane_side_{index}", (.705, y, .0004), (.985, .011, .0004), floor_mark)
    for index, y in enumerate((-1.18, -.78, .61)):
        box(f"floor_joint_{index}", (.6, y, .00005), (3.1, .0011, .00005), ".25 .31 .33 1")
    box("table_fascia_front", (.87, -.345, .684), (.617, .005, .012), teak)
    box("table_fascia_back", (.87, .545, .684), (.617, .005, .012), teak)
    box("table_fascia_end", (1.497, .10, .684), (.007, .438, .012), teak)
    box("lower_shelf", (.87, .10, .19), (.554, .35, .021), dark)
    box("lower_shelf_lip", (.87, -.252, .196), (.557, .006, .018), steel)
    box("electronics_enclosure", (1.173, .045, .365), (.18, .235, .155), ".19 .26 .29 1")
    box("electronics_door", (1.173, -.193, .365), (.164, .005, .138), ".28 .37 .40 1")
    box("electronics_handle", (1.285, -.202, .407), (.006, .009, .039), steel)
    for index in range(7):
        box(f"electronics_vent_{index}", (1.123 + .014 * index, -.199, .298), (.004, .001, .019), dark)
    for index, y in enumerate((-.285, .485)):
        for side, x in enumerate((.305, 1.435)):
            box(f"leg_slot_{index}_{side}", (x, y - .042, .34), (.004, .001, .29), dark)
            box(f"leg_foot_{index}_{side}", (x, y, .016), (.056, .053, .016), dark)
    box("panda_pedestal_stripe", (0, -.149, .264), (.145, .004, .020), teak)
    box("panda_pedestal_plate", (0, 0, .015), (.164, .164, .015), dark)

    # The route pockets use the existing physical lips. Their lower insert joins the table surface flush.
    tray_colors = {
        "small": (".19 .72 .63 1", ".25 .47 .45 1"),
        "medium": (".37 .57 .66 1", ".26 .37 .43 1"),
        "large": (".41 .63 .52 1", ".27 .42 .38 1"),
        "review": (".94 .69 .33 1", ".47 .41 .30 1"),
        "reject": (".86 .32 .27 1", ".46 .32 .34 1"),
    }
    # Raise render-only inserts by 20 µm to avoid z-fighting with the original table.
    for route, (edge, center) in tray_colors.items():
        lip = world.find(f"geom[@name='bin_{route}_x0']")
        y = float(lip.attrib["pos"].split()[1])
        for side in ("x0", "x1", "y0", "y1"):
            world.find(f"geom[@name='bin_{route}_{side}']").set("rgba", edge)
        box(f"{route}_insert", (.695, y, .71962), (.065, .061, .0004), center)
        for index, oy in enumerate((-.053, -.045, .045, .053)):
            box(f"{route}_rib_{index}", (.695, y + oy, .71998), (.056, .0011, .00008), edge)
        # External color swatches sit flat and outside the contact perimeter.
        box(f"{route}_badge", (.791, y, .71962), (.017, .022, .0004), edge)
    # Infeed and field-of-view guides are also painted onto the deck.
    for index, y in enumerate((.036, .310)):
        box(f"infeed_edge_y{index}", (.493, y, .71964), (.104, .0014, .0004), ".59 .74 .75 1")
    for index, x in enumerate((.389, .597)):
        for section, y in enumerate((.073, .273)):
            box(f"infeed_edge_x{index}_{section}", (x, y, .71964), (.0014, .037, .0004), ".59 .74 .75 1")
    for index in range(8):
        box(f"infeed_gauge_{index}", (.412 + index * .020, .046, .71964),
            (.0008, .006 if index % 2 else .009, .0004), ".50 .65 .67 1")
    for index, x in enumerate((.826, 1.003)):
        for section, y in enumerate((.051, .209)):
            box(f"review_overlay_x{index}_{section}", (x, y, .71964), (.0014, .022, .0004), ".91 .66 .31 1")
    for index, y in enumerate((.029, .231)):
        for section, x in enumerate((.847, .982)):
            box(f"review_overlay_y{index}_{section}", (x, y, .71964), (.022, .0014, .0004), ".91 .66 .31 1")

    # Unpowered panel and enclosure occupy the far side of the deck, beyond the archive's moving geometry.
    box("panel_base", (1.255, .30, .732), (.117, .077, .012), dark)
    box("panel_support", (1.255, .313, .776), (.032, .030, .035), steel)
    box("panel_housing", (1.255, .296, .871), (.119, .021, .078), ".22 .30 .33 1", euler="-.20 0 0")
    box("panel_glass", (1.255, .274, .876), (.106, .002, .059), ".11 .20 .24 1", euler="-.20 0 0")
    box("panel_fascia", (1.255, .26, .806), (.107, .003, .009), steel, euler="-.20 0 0")
    for index, x in enumerate((1.191, 1.215, 1.239)):
        ET.SubElement(world, "geom", name=f"showcase_panel_button_{index}", type="cylinder",
                      pos=xyz((x, .257, .807)), euler="1.3708 0 0", size=".006 .003",
                      rgba=teak if index == 1 else dark, contype="0", conaffinity="0", group="2")

    # The fixed inspection head is placed over the original RGB-D optical center.
    box("inspection_upright", (.82, .739, .965), (.032, .028, .965), steel)
    box("inspection_upright_slot", (.82, .709, .965), (.006, .003, .96), dark)
    box("inspection_crossbar", (.82, .43, 1.91), (.025, .335, .026), steel)
    box("inspection_crossbar_slot", (.82, .43, 1.882), (.007, .329, .004), dark)
    box("inspection_drop", (.82, .12, 1.811), (.016, .016, .073), steel)
    box("inspection_head", (.82, .12, 1.729), (.061, .026, .024), dark)
    box("inspection_head_trim", (.82, .092, 1.735), (.060, .003, .015), teak)
    for index, x in enumerate((.782, .82, .858)):
        ET.SubElement(world, "geom", name=f"showcase_inspection_lens_{index}", type="cylinder",
                      pos=xyz((x, .12, 1.703)), size=".008 .002", rgba=".17 .42 .44 1",
                      contype="0", conaffinity="0", group="2")

    path = output / "industrial_scene.xml"
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path
