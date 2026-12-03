# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual-mesh topology for deformable bodies."""

from __future__ import annotations

import numpy as np

from pxr import Usd, UsdGeom


def sync_deformable_visual_mesh(
    deformable_type: str, sim_mesh_prim: Usd.Prim, vis_mesh_prim: Usd.Prim, prim_path: str
) -> None:
    """Keep an authored visual mesh, or copy the simulation surface when the visual mesh has none.

    A mesh that already has points and faces keeps that topology and its primvars. Replacing it
    leaves UV coordinates and normals sized for the previous mesh. Callers that drive the render
    vertices from the simulation nodes can then deform this mesh without reauthoring texture data.
    A visual mesh without a surface receives the simulation surface. Primvars that do not match
    the copied topology are removed so their sizes stay consistent with the mesh.

    Args:
        deformable_type: Deformable kind, ``"volume"`` or ``"surface"``.
        sim_mesh_prim: Simulation mesh. A ``TetMesh`` for volume and a triangle ``Mesh`` for surface.
        vis_mesh_prim: Visual ``Mesh`` prim.
        prim_path: Deformable body prim path, included in errors.

    Raises:
        ValueError: The volume simulation mesh has no surface faces to copy onto an empty visual mesh.
    """
    vis_mesh = UsdGeom.Mesh(vis_mesh_prim)
    if _has_authored_surface(vis_mesh):
        return
    if deformable_type == "volume":
        tet_mesh = UsdGeom.TetMesh(sim_mesh_prim)
        surface_indices = tet_mesh.GetSurfaceFaceVertexIndicesAttr().Get()
        if surface_indices is None or len(surface_indices) == 0:
            raise ValueError(
                f"Deformable body at '{prim_path}' has no surface indices on its TetMesh"
                " prim; cannot sync to visual mesh."
            )
        vis_mesh.GetPointsAttr().Set(tet_mesh.GetPointsAttr().Get())
        vis_mesh.GetFaceVertexIndicesAttr().Set(np.asarray(surface_indices).flatten())
        vis_mesh.GetFaceVertexCountsAttr().Set([3] * len(surface_indices))
    else:
        sim_mesh = UsdGeom.Mesh(sim_mesh_prim)
        vis_mesh.GetFaceVertexIndicesAttr().Set(sim_mesh.GetFaceVertexIndicesAttr().Get())
        vis_mesh.GetFaceVertexCountsAttr().Set(sim_mesh.GetFaceVertexCountsAttr().Get())
    _remove_mismatched_primvars(vis_mesh)


def _has_authored_surface(mesh: UsdGeom.Mesh) -> bool:
    """Return whether the mesh has points, face vertex indices, and face vertex counts."""
    return all(
        _element_count(attr.Get()) > 0
        for attr in (mesh.GetPointsAttr(), mesh.GetFaceVertexIndicesAttr(), mesh.GetFaceVertexCountsAttr())
    )


def _remove_mismatched_primvars(mesh: UsdGeom.Mesh) -> None:
    """Drop primvars whose authored size does not match the mesh interpolation domain.

    Mesh normals are a separate attribute, not a ``primvars:`` primvar, so they are checked on their own.
    """
    point_count = _element_count(mesh.GetPointsAttr().Get())
    corner_count = _element_count(mesh.GetFaceVertexIndicesAttr().Get())
    face_count = _element_count(mesh.GetFaceVertexCountsAttr().Get())
    api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    for primvar in list(api.GetPrimvars()):
        if not primvar.GetAttr().HasAuthoredValue() and _element_count(primvar.GetIndices()) == 0:
            continue
        expected = _expected_primvar_count(primvar.GetInterpolation(), point_count, corner_count, face_count)
        size = _authored_primvar_count(primvar)
        if expected is not None and size is not None and size != expected:
            api.RemovePrimvar(primvar.GetPrimvarName())
    normals = mesh.GetNormalsAttr()
    if not normals.HasAuthoredValue():
        return
    expected = _expected_primvar_count(mesh.GetNormalsInterpolation(), point_count, corner_count, face_count)
    if expected is not None and _element_count(normals.Get()) != expected:
        # Clear() leaves the interpolation metadata on an empty attribute. Remove the property
        # so the renderer does not keep a face-varying normal buffer of the wrong size.
        mesh.GetPrim().RemoveProperty(normals.GetName())


def _expected_primvar_count(interpolation: str, point_count: int, corner_count: int, face_count: int) -> int | None:
    """Return the element count required by a primvar interpolation, or ``None`` when it is unknown."""
    if interpolation == UsdGeom.Tokens.constant:
        return 1
    if interpolation == UsdGeom.Tokens.uniform:
        return face_count
    if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        return point_count
    if interpolation == UsdGeom.Tokens.faceVarying:
        return corner_count
    return None


def _authored_primvar_count(primvar: UsdGeom.Primvar) -> int | None:
    """Return the indexed element count, or the value count when the primvar is not indexed."""
    indices = primvar.GetIndices()
    if _element_count(indices) > 0:
        return len(indices)
    values = primvar.Get()
    if values is None:
        return None
    return len(values)


def _element_count(values) -> int:
    """Return the number of elements in a USD array, or zero when it is missing."""
    if values is None:
        return 0
    return len(values)
