"""Closed planar contours traced along exact voxel boundaries.

RTSTRUCT carries polygons, not voxels, so a mask has to become outlines. Two
approaches were available and the choice matters clinically:

* **marching squares** interpolates the boundary between pixel centres and gives
  a smooth outline. It also asserts sub-voxel precision that a nearest-neighbour
  label map does not have.
* **voxel-boundary tracing**, used here, walks the edges *between* a labelled and
  an unlabelled pixel. The polygon is rectilinear, so it looks like a staircase
  in a treatment planning system, and it is exactly the mask -- no more and no
  less.

The staircase is deliberate. A smoothed contour would be a different shape from
the one the reader approved in the viewer, and the difference would be invisible
to whoever imported it.

Holes are emitted as separate closed polygons on the same slice. DICOM has no
parent/child relationship between contours in a single ROI, so an interior
boundary arrives as another ``CLOSED_PLANAR`` item; planning systems resolve
interiors by even-odd winding.
"""

from __future__ import annotations

import numpy as np

# Edges of pixel (i, j) as (start, end) corner pairs, wound counter-clockwise in
# index space. Corner (a, b) is the grid point at index offset (a, b).
_EDGES = {
    "up": ((0, 0), (0, 1)),       # neighbour at i-1
    "right": ((0, 1), (1, 1)),    # neighbour at j+1
    "down": ((1, 1), (1, 0)),     # neighbour at i+1
    "left": ((1, 0), (0, 0)),     # neighbour at j-1
}
_NEIGHBOUR = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}


def _boundary_edges(plane: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Directed corner-to-corner edges that separate inside from outside."""
    inside = plane.astype(bool)
    padded = np.pad(inside, 1, mode="constant", constant_values=False)
    adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {}
    rows, cols = inside.shape
    for name, (start_off, end_off) in _EDGES.items():
        di, dj = _NEIGHBOUR[name]
        neighbour = padded[1 + di : 1 + di + rows, 1 + dj : 1 + dj + cols]
        mask = inside & ~neighbour
        for i, j in zip(*np.nonzero(mask)):
            start = (int(i) + start_off[0], int(j) + start_off[1])
            end = (int(i) + end_off[0], int(j) + end_off[1])
            adjacency.setdefault(start, []).append(end)
    return adjacency


def trace_plane(plane: np.ndarray) -> list[list[tuple[int, int]]]:
    """Closed loops of grid-corner indices for one 2-D binary plane.

    Each loop is a list of ``(i, j)`` corner indices without the closing repeat.
    Collinear points are removed, so a straight run of pixels is two points, not
    one per pixel.
    """
    adjacency = _boundary_edges(np.asarray(plane))
    loops: list[list[tuple[int, int]]] = []
    for start in sorted(adjacency):
        while adjacency.get(start):
            loop: list[tuple[int, int]] = []
            node = start
            while True:
                options = adjacency.get(node)
                if not options:
                    break
                nxt = options.pop(0)
                if not options:
                    adjacency.pop(node, None)
                loop.append(node)
                node = nxt
                if node == start:
                    break
            if len(loop) >= 4:
                loops.append(_drop_collinear(loop))
    return loops


def _drop_collinear(loop: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(loop) < 3:
        return loop
    kept: list[tuple[int, int]] = []
    count = len(loop)
    for index in range(count):
        prev = loop[index - 1]
        here = loop[index]
        nxt = loop[(index + 1) % count]
        cross = (here[0] - prev[0]) * (nxt[1] - here[1]) - (here[1] - prev[1]) * (
            nxt[0] - here[0]
        )
        if cross != 0:
            kept.append(here)
    return kept or loop


def contours_for_slice(
    plane: np.ndarray,
    affine: np.ndarray,
    slice_index: int,
) -> list[list[tuple[float, float, float]]]:
    """Closed contours for one slice, in LPS patient millimetres.

    ``plane`` is indexed ``[column, row]`` to match the assembled volume's axes.
    ``affine`` is the series voxel-to-RAS affine. A corner at index ``(i, j)``
    sits half a voxel before the centre of pixel ``(i, j)``, so corners map
    through ``index - 0.5``; that is what makes the polygon the boundary of the
    painted voxels rather than a line through their centres.
    """
    loops = trace_plane(plane)
    if not loops:
        return []
    matrix = np.asarray(affine, dtype=np.float64)
    out: list[list[tuple[float, float, float]]] = []
    for loop in loops:
        if len(loop) < 3:
            continue
        corners = np.asarray(loop, dtype=np.float64)
        coords = np.stack(
            [
                corners[:, 0] - 0.5,
                corners[:, 1] - 0.5,
                np.full(len(corners), float(slice_index)),
                np.ones(len(corners)),
            ]
        )
        ras = matrix @ coords
        # RAS back to the LPS that DICOM ContourData uses.
        points = [
            (round(-float(x), 4), round(-float(y), 4), round(float(z), 4))
            for x, y, z in zip(ras[0], ras[1], ras[2])
        ]
        out.append(points)
    return out
