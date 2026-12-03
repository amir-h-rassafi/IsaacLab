# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for deformable visual-mesh UVs and normals."""

from __future__ import annotations

import pytest
from isaaclab_newton.physics.newton_manager import NewtonManager

from pxr import Sdf, Usd, UsdGeom

pytestmark = [pytest.mark.kitless, pytest.mark.unit]


@pytest.mark.parametrize("kind", ["volume", "surface"])
def test_authored_visual_mesh_keeps_uvs_and_normals(kind):
    """An authored render mesh keeps texture coordinates on the same vertices.

    Replacing the visual topology with the simulation surface leaves ``primvars:st`` and
    face-varying normals sized for the original mesh. The render mesh stays in place so each
    vertex keeps the UV authored for it.
    """
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Body")
    visual, uvs, corner_count = _author_textured_mesh(stage, "/Body/visual")
    point_count = len(uvs)
    _author_simulation_mesh(stage, "/Body/sim", kind)

    NewtonManager.setup_deformable_body(body.GetPrim(), kind, stage.GetPrimAtPath("/Body/sim"), visual.GetPrim())

    points = visual.GetPointsAttr().Get()
    indices = visual.GetFaceVertexIndicesAttr().Get()
    counts = visual.GetFaceVertexCountsAttr().Get()
    assert len(points) == point_count
    assert len(indices) == corner_count
    assert sum(counts) == corner_count
    st = UsdGeom.PrimvarsAPI(visual).GetPrimvar("st")
    assert st.GetInterpolation() == UsdGeom.Tokens.vertex
    st_indices = st.GetIndices()
    assert len(st_indices) == len(points)
    values = st.Get()
    for vertex, uv in enumerate(uvs):
        stored = values[st_indices[vertex]]
        assert (stored[0], stored[1]) == pytest.approx(uv)
    assert visual.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    normals = visual.GetNormalsAttr().Get()
    assert len(normals) == len(indices)
    assert (normals[0][0], normals[0][1], normals[0][2]) == pytest.approx((0.0, 0.0, 1.0))


def test_missing_visual_surface_drops_primvars_that_do_not_match_the_copy():
    """Copying a tet surface onto an empty visual mesh must not keep the previous primvars."""
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Body")
    visual = UsdGeom.Mesh.Define(stage, "/Body/visual")
    st = UsdGeom.PrimvarsAPI(visual).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)])
    st.SetIndices([0, 1, 2, 3, 4])
    visual.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 9)
    visual.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    _author_simulation_mesh(stage, "/Body/sim", "volume")

    NewtonManager.setup_deformable_body(body.GetPrim(), "volume", stage.GetPrimAtPath("/Body/sim"), visual.GetPrim())

    assert len(visual.GetPointsAttr().Get()) == 4
    assert len(visual.GetFaceVertexIndicesAttr().Get()) == 12
    assert list(visual.GetFaceVertexCountsAttr().Get()) == [3, 3, 3, 3]
    st = UsdGeom.PrimvarsAPI(visual).GetPrimvar("st")
    assert not st.IsDefined()
    assert visual.GetNormalsAttr().Get() is None


def _author_textured_mesh(stage: Usd.Stage, path: str) -> tuple[UsdGeom.Mesh, list[tuple[float, float]], int]:
    """Build a small triangle mesh with vertex UVs and face-varying normals."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    # Points lie inside the unit tetrahedron used as the volume simulation mesh.
    points = [
        (0.05, 0.05, 0.05),
        (0.40, 0.05, 0.05),
        (0.30, 0.30, 0.05),
        (0.05, 0.40, 0.05),
        (0.20, 0.20, 0.20),
        (0.10, 0.10, 0.40),
        (0.25, 0.10, 0.05),
        (0.10, 0.25, 0.15),
    ]
    indices = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4, 0, 4, 5, 1, 6, 7]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    mesh.CreateFaceVertexIndicesAttr(indices)
    uvs = [(point[0], point[1]) for point in points]
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    primvar.Set(uvs)
    primvar.SetIndices(list(range(len(points))))
    mesh.CreateNormalsAttr([(0.0, 0.0, 1.0)] * len(indices))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return mesh, uvs, len(indices)


def _author_simulation_mesh(stage: Usd.Stage, path: str, kind: str) -> None:
    """Author a coarse simulation mesh whose topology differs from the textured render mesh."""
    if kind == "volume":
        tet = UsdGeom.TetMesh.Define(stage, path)
        tet.CreatePointsAttr([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
        tet.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
        faces = UsdGeom.TetMesh.ComputeSurfaceFaces(tet, Usd.TimeCode.Default())
        tet.CreateSurfaceFaceVertexIndicesAttr(faces)
        return
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateFaceVertexCountsAttr([3])
