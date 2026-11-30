"""Import released mango scans without changing their shapes or colors."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull, cKDTree
import trimesh


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_glb(path, extracted):
    """Read the official single-primitive, Draco and image-embedded exports."""
    import DracoPy

    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
        if (magic, version, length) != (b"glTF", 2, path.stat().st_size):
            raise ValueError(f"Invalid glTF container: {path}")
        size, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"JSON":
            raise ValueError(f"Missing GLB manifest: {path}")
        manifest = json.loads(stream.read(size))
        size, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"BIN\0":
            raise ValueError(f"Missing GLB binary chunk: {path}")
        data = stream.read(size)

    if len(manifest["meshes"]) != 1 or any(
            {"matrix", "scale", "rotation", "translation"} & node.keys()
            for node in manifest["nodes"]):
        raise ValueError(f"Expected one mesh in the root coordinate frame: {path}")
    primitive, = manifest["meshes"][0]["primitives"]
    if primitive.get("mode", 4) != 4:
        raise ValueError(f"Expected triangle geometry: {path}")

    def view(index):
        part = manifest["bufferViews"][index]
        offset = part.get("byteOffset", 0)
        return data[offset:offset + part["byteLength"]]

    draco = primitive["extensions"]["KHR_draco_mesh_compression"]
    mesh = DracoPy.decode(view(draco["bufferView"]))
    texture_files = []
    for index, image in enumerate(manifest["images"]):
        suffix = {"image/webp": ".webp", "image/png": ".png", "image/jpeg": ".jpg"}[image["mimeType"]]
        image_path = extracted / f"image_{index:02d}{suffix}"
        image_path.write_bytes(view(image["bufferView"]))
        texture_files.append(image_path)
    material = manifest["materials"][primitive["material"]]["pbrMetallicRoughness"]
    if material.get("baseColorFactor", [1, 1, 1, 1]) != [1, 1, 1, 1]:
        raise ValueError(f"Unexpected base color tint in {path}")
    binding = material["baseColorTexture"]
    if binding.get("extensions"):
        raise ValueError(f"Unexpected texture-coordinate transform in {path}")
    texture = manifest["textures"][binding["index"]]
    image_id = texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source", texture.get("source"))
    uv_id = draco["attributes"][f"TEXCOORD_{binding.get('texCoord', 0)}"]
    uv = np.array(mesh.get_attribute_by_unique_id(uv_id)["data"], dtype=float)
    uv[:, 1] = 1 - uv[:, 1]  # GLB image origin -> OBJ texture origin.
    visual = trimesh.visual.texture.TextureVisuals(uv=uv)
    return (trimesh.Trimesh(mesh.points, mesh.faces, visual=visual, process=False),
            texture_files[image_id], manifest["meshes"][0]["name"])


def normalize(source, target_length):
    """Put longest PCA axis on X and shortest on Z with a single metric scale."""
    sampled = source.sample(16000, seed=37)
    center = sampled.mean(axis=0)
    _, _, basis = np.linalg.svd(sampled - center, full_matrices=False)
    if np.linalg.det(basis) < 0:
        basis[2] *= -1
    mesh = source.copy()
    local = (source.vertices - center) @ basis.T
    midpoint = (local.min(axis=0) + local.max(axis=0)) / 2
    length = float(np.ptp(local[:, 0]))
    factor = target_length / length if target_length is not None else 1.0
    mesh.vertices = (local - midpoint) * factor
    return mesh, {
        "source_pca_extents": np.ptp(local, axis=0).tolist(),
        "origin_source": (center + midpoint @ basis).tolist(),
        "rotation_source_to_local": basis.tolist(),
        "uniform_scale_m_per_source_unit": factor,
    }


def hull_mesh(mesh):
    return mesh.convex_hull


def collision_shapes(mesh, sections):
    """Clip the sampled fruit geometry into convex long-axis sections."""
    if sections == 1:
        hull = hull_mesh(mesh)
        return [hull], hull

    positions = mesh.vertices
    edges_a, edges_b = positions[mesh.edges_unique].transpose(1, 0, 2)
    bounds = np.linspace(mesh.bounds[0, 0], mesh.bounds[1, 0], sections + 1)
    boundaries = []
    for cut in bounds:
        crosses = (edges_a[:, 0] - cut) * (edges_b[:, 0] - cut) < 0
        a, b = edges_a[crosses], edges_b[crosses]
        fraction = (cut - a[:, 0]) / (b[:, 0] - a[:, 0])
        boundaries.append(a + fraction[:, None] * (b - a))

    parts, exterior = [], []
    for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        contained = (positions[:, 0] >= left) & (positions[:, 0] <= right)
        points = np.concatenate((positions[contained], boundaries[i], boundaries[i + 1]))
        hull = trimesh.convex.convex_hull(points)
        parts.append(hull)
        outer = np.ones(len(hull.faces), dtype=bool)
        for cut in bounds[max(1, i):min(sections, i + 2)]:
            outer &= ~np.all(np.isclose(hull.triangles[:, :, 0], cut, atol=1e-9, rtol=0), axis=1)
        shell = hull.copy()
        shell.update_faces(outer)
        exterior.append(shell)
    return parts, trimesh.util.concatenate(exterior)


def surface_gap(hull, points):
    """Shortest distance from each point inside the convex hull to its boundary, in mm."""
    planes = ConvexHull(hull.vertices).equations
    return 1000 * np.concatenate([
        np.maximum(0, -(chunk @ planes[:, :3].T + planes[:, 3]).max(axis=1))
        for chunk in np.array_split(points, max(1, (len(points) + 1023) // 1024))
    ])


def stats(values):
    return dict(n=len(values), p50=float(np.median(values)),
                p95=float(np.quantile(values, .95)), max=float(max(values)))


def contact_geometry(visual, collision, sections):
    points, face_ids = visual.sample(20000, return_index=True, seed=42)
    normals = visual.face_normals[face_ids]
    band = (np.abs(points[:, 0]) < .30 * visual.extents[0]) & (np.abs(normals[:, 2]) < .75)
    hull_points = collision.sample(8000, seed=314)
    hull_band = (np.abs(hull_points[:, 0]) < .30 * visual.extents[0])
    _, dists, _ = trimesh.proximity.closest_point(visual, hull_points[hull_band])
    error = (surface_gap(collision, points) if sections == 1
             else 1000 * trimesh.proximity.closest_point(collision, points)[1])
    return {
        "grip_band_definition": "middle 60% of the long axis; visual side faces abs(n_z)<0.75",
        "all_visual_to_collision_mm": stats(error),
        "grip_side_visual_to_collision_mm": stats(error[band]),
        "grip_band_collision_to_visual_mm": stats(dists * 1000),
    }


def export_specimen(entry, folder, density):
    originals = folder / "original"
    derived = folder / "mujoco"
    derived.mkdir(exist_ok=True)
    glb = next(originals.glob("*.glb"), None)
    if glb:
        source, color, mesh_name = read_glb(glb, originals)
        geometry_file = glb
        native_format = "BLEND (native), GLB (official compatible export)"
    else:
        geometry_file, = (originals / "visual_release").glob("*.obj")
        color, = (originals / "visual_release").glob("*_Color.jpg")
        source = trimesh.load_mesh(geometry_file, process=False)
        mesh_name = geometry_file.stem
        native_format = "OBJ + MTL + JPEG, ambientCG HQ and SQ releases"

    # GLB defines meters, but an author's export dimensions are not measurements of fruit.
    source_length = np.ptp(source.vertices, axis=0).max()
    plausible_export_scale = .06 < source_length < .24
    default_length = None if plausible_export_scale else entry["target_long_axis_m_if_unscaled"]
    length = entry.get("simulation_length_m", default_length)
    visual, conversion = normalize(source, length)
    sections = entry.get("convex_x_sections", 1)
    collisions, exterior = collision_shapes(visual, sections)
    paths = ["collision.obj"] if sections == 1 else [f"collision_part_{i:02d}.obj" for i in range(sections)]
    visual.export(derived / "visual.obj", include_texture=True, write_texture=False)
    for collision, name in zip(collisions, paths, strict=True):
        collision.export(derived / name, include_texture=False)
    with Image.open(color) as image:
        image.convert("RGB").save(derived / "base_color.png")
        texture_size = list(image.size)

    properties = trimesh.util.concatenate(collisions).mass_properties
    native = entry["downloads"].get("blend", entry["downloads"].get("native"))["filename"]
    metadata = {
        **entry,
        "physical_scan": True,
        "provenance_level": "publisher or creator attribution plus independent geometry comparison; no raw capture audit",
        "cultivar": "unknown_cultivar",
        "geographic_origin": None,
        "defect_label": "unlabeled",
        "synthetic_defect": False,
        "measured_dimensions_m": None,
        "measured_mass_kg": None,
        "format": native_format,
        "source_geometry": str(geometry_file.relative_to(folder)),
        "source_color": str(color.relative_to(folder)),
        "source_mesh_name": mesh_name,
        "color_texture_pixels": texture_size,
        "original_hashes_sha256": {
            str(path.relative_to(folder)): sha256(path)
            for path in sorted(originals.rglob("*")) if path.is_file()
        },
        "native_archive_preserved": native if (originals / native).is_file() else None,
        "mujoco_hashes_sha256": {
            str(path.relative_to(folder)): sha256(path)
            for path in [derived / "visual.obj", derived / "base_color.png", *(derived / name for name in paths)]
        },
        "vertices": len(visual.vertices),
        "triangles": len(visual.faces),
        "visual_area_m2": float(visual.area),
        "collision_files": paths,
        "collision_vertices": sum(len(collision.vertices) for collision in collisions),
        "collision_triangles": sum(len(collision.faces) for collision in collisions),
        "collision_volume_m3": float(properties.volume),
        "dimensions_m": visual.extents.tolist(),
        "aspect_ratios_to_long_axis": (visual.extents / visual.extents[0]).tolist(),
        "mesh_bounds_m": visual.bounds.tolist(),
        "units_policy": "plausible author-export scale retained; physical scale unverified" if length is None
                        else "single isotropic factor to an estimated representative length",
        "conversion": conversion,
        "estimated_density_kg_m3": density,
        "estimated_mass_kg": density * float(properties.volume),
        "estimated_center_of_mass_m": properties.center_mass.tolist(),
        "estimated_inertia_kg_m2": (properties.inertia * density).tolist(),
        "mass_model": "uniform estimated density inside the convex collision proxy",
        "fit": contact_geometry(visual, exterior, sections),
    }
    write_json(folder / "metadata.json", metadata)
    return visual, metadata


def shape_comparisons(meshes):
    """Remove translation, rotation and one global scale before comparing samples."""
    shape_points = {
        name: mesh.sample(6000, seed=8) / mesh.extents[0]
        for name, mesh in meshes.items()
    }
    meshes_normalized = {}
    for name, mesh in meshes.items():
        unit = mesh.copy()
        unit.vertices /= mesh.extents[0]
        meshes_normalized[name] = unit
    results = []
    for first, second in combinations(meshes, 2):
        a, b = shape_points[first], shape_points[second]
        tree = cKDTree(b)
        best = (np.inf, None, None, None)
        for diagonal in ([1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]):
            rotation = np.diag(diagonal).astype(float)
            translation = np.zeros(3)
            for _ in range(16):
                moved = a @ rotation + translation
                pairs = b[tree.query(moved)[1]]
                left, right = a.mean(axis=0), pairs.mean(axis=0)
                u, _, v = np.linalg.svd((a-left).T @ (pairs-right))
                parity = np.eye(3)
                parity[-1, -1] = np.linalg.det(u @ v)
                rotation = u @ parity @ v
                translation = right - left @ rotation
            moved = a @ rotation + translation
            distance = tree.query(moved)[0]
            rms = np.sqrt(np.mean(distance**2))
            if rms < best[0]:
                best = rms, rotation, translation, moved
        _, rotation, translation, moved = best
        _, ab, _ = trimesh.proximity.closest_point(meshes_normalized[second], moved)
        _, ba, _ = trimesh.proximity.closest_point(meshes_normalized[first], (b - translation) @ rotation.T)
        both = np.r_[ab, ba] * 100
        results.append({
            "first": first, "second": second,
            "distance_percent_of_PCA_long_length": stats(both),
            "rms_percent_of_PCA_long_length": float(np.sqrt(np.mean(both**2))),
            "sample_points_per_direction": len(a),
        })
    return results
