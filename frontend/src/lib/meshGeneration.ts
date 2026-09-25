/**
 * 3D mesh generation from NIfTI volumes using marching cubes.
 *
 * Two pipelines share the same marching-cubes core and the same
 * voxel → world transform:
 *   - Segmentation → label mask → marching cubes (voxel-index space)
 *     → NIfTI affine → world mm (generateMeshForLabel)
 *   - MRI volume → skull-stripped tissue mask (downsampled by `stride`)
 *     → marching cubes (original voxel-index space) → NIfTI affine → world mm
 *     (generateBrainMesh)
 *
 * Vertices are therefore in the NIfTI world frame (RAS+, millimetres),
 * obtained by applying each volume's own 4×4 affine — origin, spacing, axis
 * directions and any rotation included. The MRI and its segmentation share one
 * voxel grid and one affine (checked by the viewer before composing them), so
 * brain and tumor meshes land in the same coordinate frame with no extra
 * alignment. Meshes above the triangle budget are simplified by vertex
 * clustering (simplifyMesh), which keeps closed surfaces closed.
 */

import type { NiftiVolume, MeshData } from "../types/viewer";
import {
  MAX_TRIANGLES_PER_REGION,
  FOREGROUND_LABELS,
  BRAIN_MESH_LABEL,
  BRAIN_MESH_STRIDE,
  BRAIN_INTENSITY_THRESHOLD,
} from "../types/viewer";

// ─── Marching Cubes lookup tables ────────────────────────────────────────────

// Edge table: for each of 256 cube configurations, which edges are intersected
// prettier-ignore
const EDGE_TABLE: number[] = [
  0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c, 0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
  0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c, 0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
  0x230, 0x339, 0x33, 0x13a, 0x636, 0x73f, 0x435, 0x53c, 0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
  0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac, 0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
  0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c, 0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
  0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff, 0x3f5, 0x2fc, 0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
  0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c, 0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
  0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc, 0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
  0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc, 0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
  0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c, 0x15c, 0x55, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
  0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc, 0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
  0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c, 0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
  0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac, 0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa, 0x1a3, 0x2a9, 0x3a0,
  0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c, 0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230,
  0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c, 0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99, 0x190,
  0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c, 0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0
];

// Triangle table: for each of 256 cube configurations, list of edge triples forming triangles
// Each entry is terminated by -1. This is the standard marching cubes LUT.
// For brevity, we use a compact representation.

// Edge vertices: each edge connects two corners of the unit cube
const EDGE_VERTICES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

// Corner positions of the unit cube
const CORNER_OFFSETS: [number, number, number][] = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

// prettier-ignore
const TRI_TABLE: number[][] = [
  [], [0, 8, 3], [0, 1, 9], [1, 8, 3, 9, 8, 1], [1, 2, 10], [0, 8, 3, 1, 2, 10], [9, 2, 10, 0, 2, 9], [2, 8, 3, 2, 10, 8, 10, 9, 8], [3, 11, 2], [0, 11, 2, 8, 11, 0], [1, 9, 0, 2, 3, 11], [1, 11, 2, 1, 9, 11, 9, 8, 11], [3, 10, 1, 11, 10, 3], [0, 10, 1, 0, 8, 10, 8, 11, 10], [3, 9, 0, 3, 11, 9, 11, 10, 9], [9, 8, 10, 10, 8, 11],
  [4, 7, 8], [4, 3, 0, 7, 3, 4], [0, 1, 9, 8, 4, 7], [4, 1, 9, 4, 7, 1, 7, 3, 1], [1, 2, 10, 8, 4, 7], [3, 4, 7, 3, 0, 4, 1, 2, 10], [9, 2, 10, 9, 0, 2, 8, 4, 7], [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4], [8, 4, 7, 3, 11, 2], [11, 4, 7, 11, 2, 4, 2, 0, 4], [9, 0, 1, 8, 4, 7, 2, 3, 11], [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1], [3, 10, 1, 3, 11, 10, 7, 8, 4], [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4], [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3], [4, 7, 11, 4, 11, 9, 9, 11, 10],
  [9, 5, 4], [9, 5, 4, 0, 8, 3], [0, 5, 4, 1, 5, 0], [8, 5, 4, 8, 3, 5, 3, 1, 5], [1, 2, 10, 9, 5, 4], [3, 0, 8, 1, 2, 10, 4, 9, 5], [5, 2, 10, 5, 4, 2, 4, 0, 2], [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8], [9, 5, 4, 2, 3, 11], [0, 11, 2, 0, 8, 11, 4, 9, 5], [0, 5, 4, 0, 1, 5, 2, 3, 11], [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5], [10, 3, 11, 10, 1, 3, 9, 5, 4], [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10], [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3], [5, 4, 8, 5, 8, 10, 10, 8, 11],
  [9, 7, 8, 5, 7, 9], [9, 3, 0, 9, 5, 3, 5, 7, 3], [0, 7, 8, 0, 1, 7, 1, 5, 7], [1, 5, 3, 3, 5, 7], [9, 7, 8, 9, 5, 7, 10, 1, 2], [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3], [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2], [2, 10, 5, 2, 5, 3, 3, 5, 7], [7, 9, 5, 7, 8, 9, 3, 11, 2], [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11], [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7], [11, 2, 1, 11, 1, 7, 7, 1, 5], [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11], [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0], [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0], [11, 10, 5, 7, 11, 5],
  [10, 6, 5], [0, 8, 3, 5, 10, 6], [9, 0, 1, 5, 10, 6], [1, 8, 3, 1, 9, 8, 5, 10, 6], [1, 6, 5, 2, 6, 1], [1, 6, 5, 1, 2, 6, 3, 0, 8], [9, 6, 5, 9, 0, 6, 0, 2, 6], [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8], [2, 3, 11, 10, 6, 5], [11, 0, 8, 11, 2, 0, 10, 6, 5], [0, 1, 9, 2, 3, 11, 5, 10, 6], [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11], [6, 3, 11, 6, 5, 3, 5, 1, 3], [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6], [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9], [6, 5, 9, 6, 9, 11, 11, 9, 8],
  [5, 10, 6, 4, 7, 8], [4, 3, 0, 4, 7, 3, 6, 5, 10], [1, 9, 0, 5, 10, 6, 8, 4, 7], [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4], [6, 1, 2, 6, 5, 1, 4, 7, 8], [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7], [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6], [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9], [3, 11, 2, 7, 8, 4, 10, 6, 5], [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11], [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6], [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6], [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6], [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11], [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7], [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9],
  [10, 4, 9, 6, 4, 10], [4, 10, 6, 4, 9, 10, 0, 8, 3], [10, 0, 1, 10, 6, 0, 6, 4, 0], [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10], [1, 4, 9, 1, 2, 4, 2, 6, 4], [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4], [0, 2, 4, 4, 2, 6], [8, 3, 2, 8, 2, 4, 4, 2, 6], [10, 4, 9, 10, 6, 4, 11, 2, 3], [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6], [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10], [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1], [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3], [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1], [3, 11, 6, 3, 6, 0, 0, 6, 4], [6, 4, 8, 11, 6, 8],
  [7, 10, 6, 7, 8, 10, 8, 9, 10], [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10], [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0], [10, 6, 7, 10, 7, 1, 1, 7, 3], [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7], [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9], [7, 8, 0, 7, 0, 6, 6, 0, 2], [7, 3, 2, 6, 7, 2], [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7], [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7], [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11], [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1], [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6], [0, 9, 1, 11, 6, 7], [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0], [7, 11, 6],
  [7, 6, 11], [3, 0, 8, 11, 7, 6], [0, 1, 9, 11, 7, 6], [8, 1, 9, 8, 3, 1, 11, 7, 6], [10, 1, 2, 6, 11, 7], [1, 2, 10, 3, 0, 8, 6, 11, 7], [2, 9, 0, 2, 10, 9, 6, 11, 7], [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8], [7, 2, 3, 6, 2, 7], [7, 0, 8, 7, 6, 0, 6, 2, 0], [2, 7, 6, 2, 3, 7, 0, 1, 9], [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6], [10, 7, 6, 10, 1, 7, 1, 3, 7], [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8], [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7], [7, 6, 10, 7, 10, 8, 8, 10, 9],
  [6, 8, 4, 11, 8, 6], [3, 6, 11, 3, 0, 6, 0, 4, 6], [8, 6, 11, 8, 4, 6, 9, 0, 1], [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6], [6, 8, 4, 6, 11, 8, 2, 10, 1], [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6], [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9], [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3], [8, 2, 3, 8, 4, 2, 4, 6, 2], [0, 4, 2, 4, 6, 2], [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8], [1, 9, 4, 1, 4, 2, 2, 4, 6], [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1], [10, 1, 0, 10, 0, 6, 6, 0, 4], [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3], [10, 9, 4, 6, 10, 4],
  [4, 9, 5, 7, 6, 11], [0, 8, 3, 4, 9, 5, 11, 7, 6], [5, 0, 1, 5, 4, 0, 7, 6, 11], [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5], [9, 5, 4, 10, 1, 2, 7, 6, 11], [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5], [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2], [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6], [7, 2, 3, 7, 6, 2, 5, 4, 9], [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7], [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0], [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8], [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7], [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4], [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10], [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10],
  [6, 9, 5, 6, 11, 9, 11, 8, 9], [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5], [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11], [6, 11, 3, 6, 3, 5, 5, 3, 1], [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6], [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10], [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5], [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3], [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2], [9, 5, 6, 9, 6, 0, 0, 6, 2], [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8], [1, 5, 6, 2, 1, 6], [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6], [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0], [0, 3, 8, 5, 6, 10], [10, 5, 6],
  [11, 5, 10, 7, 5, 11], [11, 5, 10, 11, 7, 5, 8, 3, 0], [5, 11, 7, 5, 10, 11, 1, 9, 0], [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1], [11, 1, 2, 11, 7, 1, 7, 5, 1], [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11], [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7], [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2], [2, 5, 10, 2, 3, 5, 3, 7, 5], [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5], [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2], [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2], [1, 3, 5, 3, 7, 5], [0, 8, 7, 0, 7, 1, 1, 7, 5], [9, 0, 3, 9, 3, 5, 5, 3, 7], [9, 8, 7, 5, 9, 7],
  [5, 8, 4, 5, 10, 8, 10, 11, 8], [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0], [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5], [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4], [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8], [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11], [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5], [9, 4, 5, 2, 11, 3], [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4], [5, 10, 2, 5, 2, 4, 4, 2, 0], [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9], [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2], [8, 4, 5, 8, 5, 3, 3, 5, 1], [0, 4, 5, 1, 0, 5], [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5], [9, 4, 5],
  [4, 11, 7, 4, 9, 11, 9, 10, 11], [0, 8, 3, 4, 9, 11, 4, 11, 7, 9, 10, 11], [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11], [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4], [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2], [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3], [11, 7, 4, 11, 4, 2, 2, 4, 0], [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4], [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9], [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7], [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10], [1, 10, 2, 8, 7, 4], [4, 9, 1, 4, 1, 7, 7, 1, 3], [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1], [4, 0, 3, 7, 4, 3], [4, 8, 7],
  [9, 10, 8, 10, 11, 8], [3, 0, 9, 3, 9, 11, 11, 9, 10], [0, 1, 10, 0, 10, 8, 8, 10, 11], [3, 1, 10, 11, 3, 10], [1, 2, 11, 1, 11, 9, 9, 11, 8], [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9], [0, 2, 11, 8, 0, 11], [3, 2, 11], [2, 3, 8, 2, 8, 10, 10, 8, 9], [9, 10, 2, 0, 9, 2], [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8], [1, 10, 2], [1, 3, 8, 9, 1, 8], [0, 9, 1], [0, 3, 8], []
];

// ─── Public API ──────────────────────────────────────────────────────────────

/**
 * Generate meshes for all foreground labels in a segmentation volume.
 *
 * @param segVolume - Segmentation NIfTI volume with BraTS labels
 * @returns Array of MeshData, one per non-empty foreground label
 */
export function generateAllMeshes(segVolume: NiftiVolume): MeshData[] {
  const meshes: MeshData[] = [];

  for (const label of FOREGROUND_LABELS) {
    const mesh = generateMeshForLabel(segVolume, label);
    if (mesh !== null) {
      meshes.push(mesh);
    }
  }

  return meshes;
}

/**
 * Generate a triangle mesh for a single label using marching cubes.
 *
 * @param segVolume - Segmentation volume
 * @param label     - BraTS label value (1, 2, or 4)
 * @returns MeshData or null if the label has no voxels
 */
export function generateMeshForLabel(
  segVolume: NiftiVolume,
  label: number,
): MeshData | null {
  return generateMeshForLabelSet(segVolume, [label], label);
}

/**
 * Generate one closed surface around every voxel whose label is in `labels`,
 * e.g. [1, 2, 4] for the BraTS whole tumor (WT) or [1, 4] for the tumor core
 * (TC). The mask is exactly the union of those segmentation labels — no
 * dilation, filling or thresholding — so the surface encloses the same voxels
 * the measurements count.
 *
 * @param meshLabel - Identifier stored on the returned mesh.
 */
export function generateMeshForLabelSet(
  segVolume: NiftiVolume,
  labels: readonly number[],
  meshLabel: number,
): MeshData | null {
  const { data, shape } = segVolume;
  const [nx, ny, nz] = shape;
  const wanted = new Set(labels);

  // Create binary volume (1 inside the label set, 0 outside)
  const binary = new Uint8Array(data.length);
  let any = false;
  for (let i = 0; i < data.length; i++) {
    if (wanted.has(Math.round(data[i] ?? 0))) {
      binary[i] = 1;
      any = true;
    }
  }
  if (!any) return null;

  // Run marching cubes in voxel-index space, then map through the affine.
  const result = marchingCubes(binary, nx, ny, nz, [1, 1, 1]);

  if (result.vertices.length === 0) return null;
  return finalizeMesh(result, segVolume, meshLabel);
}

/**
 * Extract the patient's own brain surface directly from their MRI volume
 * using marching cubes, so the 3D viewer shows this patient's anatomy (no
 * static or template brain model is used anywhere in the medical viewer).
 *
 * BraTS MRI volumes are skull-stripped: any voxel with intensity above a
 * small noise floor is brain tissue, everything else is background. To stay
 * smooth and interactive on full 240×240×155 volumes, the volume is
 * downsampled by `stride` before marching cubes runs (default 2× — half
 * resolution on each axis, ~1/8th the cubes to process).
 *
 * Vertices are mapped through the volume's NIfTI affine (after undoing the
 * downsampling stride), so the brain lives in the same world-mm frame as the
 * tumor meshes built from the co-registered segmentation by
 * {@link generateMeshForLabel}.
 *
 * @param mriVolume - Skull-stripped MRI volume (any modality)
 * @param stride    - Voxel stride for downsampling (default: BRAIN_MESH_STRIDE)
 * @returns MeshData for the brain surface, or null if the volume is empty
 */
export function generateBrainMesh(
  mriVolume: NiftiVolume,
  stride: number = BRAIN_MESH_STRIDE,
): MeshData | null {
  const { data, shape } = mriVolume;
  const [nx, ny, nz] = shape;
  const safeStride = Math.max(1, Math.floor(stride));

  // Downsampled grid dimensions: covers [0, (dn-1)*safeStride] ⊆ [0, n-1].
  const dnx = Math.floor((nx - 1) / safeStride) + 1;
  const dny = Math.floor((ny - 1) / safeStride) + 1;
  const dnz = Math.floor((nz - 1) / safeStride) + 1;

  // Binary brain-tissue mask on the downsampled grid.
  const binary = new Uint8Array(dnx * dny * dnz);
  let hasTissue = false;

  for (let dz = 0; dz < dnz; dz++) {
    const z = dz * safeStride;
    for (let dy = 0; dy < dny; dy++) {
      const y = dy * safeStride;
      for (let dx = 0; dx < dnx; dx++) {
        const x = dx * safeStride;
        const intensity = data[x + y * nx + z * nx * ny] ?? 0;
        const inside = intensity > BRAIN_INTENSITY_THRESHOLD ? 1 : 0;
        if (inside) hasTissue = true;
        binary[dx + dy * dnx + dz * dnx * dny] = inside;
      }
    }
  }

  if (!hasTissue) return null;

  // Each downsampled voxel spans `safeStride` original voxels; scaling by the
  // stride returns vertices to ORIGINAL voxel-index space, so the brain goes
  // through exactly the same affine as the full-resolution tumor meshes.
  const result = marchingCubes(binary, dnx, dny, dnz, [safeStride, safeStride, safeStride]);
  if (result.vertices.length === 0) return null;
  return finalizeMesh(result, mriVolume, BRAIN_MESH_LABEL);
}

// ─── Voxel → world transform ────────────────────────────────────────────────

/**
 * The volume's voxel-to-world matrix (row-major 4×4). Falls back to a
 * spacing-scaled identity only when the stored affine is unusable
 * (non-finite or singular); the viewer reports such volumes separately.
 */
export function voxelToWorldMatrix(volume: NiftiVolume): Float64Array {
  const m = volume.affine;
  const finite = m.length === 16 && Array.from(m).every(Number.isFinite);
  if (finite && Math.abs(determinant3(m)) > 1e-12) return m;
  const [sx, sy, sz] = volume.spacing;
  return new Float64Array([sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, 0, 0, 0, 1]);
}

function determinant3(m: Float64Array): number {
  const a = m[0]!, b = m[1]!, c = m[2]!;
  const d = m[4]!, e = m[5]!, f = m[6]!;
  const g = m[8]!, h = m[9]!, i = m[10]!;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

/** Apply a row-major 4×4 affine to voxel-index vertices, in place. */
export function applyAffine(vertices: number[], matrix: Float64Array): void {
  for (let v = 0; v < vertices.length; v += 3) {
    const i = vertices[v]!, j = vertices[v + 1]!, k = vertices[v + 2]!;
    vertices[v] = matrix[0]! * i + matrix[1]! * j + matrix[2]! * k + matrix[3]!;
    vertices[v + 1] = matrix[4]! * i + matrix[5]! * j + matrix[6]! * k + matrix[7]!;
    vertices[v + 2] = matrix[8]! * i + matrix[9]! * j + matrix[10]! * k + matrix[11]!;
  }
}

/** Voxel-index mesh → world mm, winding fixed, triangle budget applied. */
function finalizeMesh(
  mesh: { vertices: number[]; indices: number[] },
  volume: NiftiVolume,
  label: number,
): MeshData {
  const matrix = voxelToWorldMatrix(volume);
  applyAffine(mesh.vertices, matrix);

  // A reflecting affine (negative determinant) reverses triangle orientation;
  // swap two corners so normals keep pointing out of the structure.
  if (determinant3(matrix) < 0) {
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const tmp = mesh.indices[t + 1]!;
      mesh.indices[t + 1] = mesh.indices[t + 2]!;
      mesh.indices[t + 2] = tmp;
    }
  }

  const simplified = simplifyMesh(mesh.vertices, mesh.indices, MAX_TRIANGLES_PER_REGION);
  return {
    vertices: new Float32Array(simplified.vertices),
    indices: new Uint32Array(simplified.indices),
    triangleCount: simplified.indices.length / 3,
    label,
  };
}

// ─── Marching Cubes Implementation ──────────────────────────────────────────

/**
 * Marching cubes over a binary grid. `scale` multiplies grid coordinates to
 * produce voxel-index coordinates of the ORIGINAL volume (1 at full
 * resolution, the stride for a downsampled grid); world placement is applied
 * afterwards by the affine.
 */
function marchingCubes(
  binary: Uint8Array,
  nx: number,
  ny: number,
  nz: number,
  scale: [number, number, number],
): { vertices: number[]; indices: number[] } {
  const vertices: number[] = [];
  const indices: number[] = [];
  // Edge-to-vertex index cache for shared vertices
  const edgeCache = new Map<string, number>();

  const getIdx = (x: number, y: number, z: number) =>
    x + y * nx + z * nx * ny;

  const getVal = (x: number, y: number, z: number): number => {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0;
    return binary[getIdx(x, y, z)] ?? 0;
  };

  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        // Build cube index from 8 corners
        let cubeIndex = 0;
        const cornerVals: number[] = [];
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CORNER_OFFSETS[c]!;
          const val = getVal(x + dx, y + dy, z + dz);
          cornerVals.push(val);
          if (val > 0) {
            cubeIndex |= 1 << c;
          }
        }

        const edgeMask = EDGE_TABLE[cubeIndex]!;
        if (edgeMask === 0) continue;

        const triList = TRI_TABLE[cubeIndex]!;
        if (triList.length === 0) continue;

        // Process triangles
        for (let t = 0; t < triList.length; t += 3) {
          const e0 = triList[t]!;
          const e1 = triList[t + 1]!;
          const e2 = triList[t + 2]!;

          const i0 = getOrCreateVertex(e0, x, y, z, cornerVals, scale, vertices, edgeCache);
          const i1 = getOrCreateVertex(e1, x, y, z, cornerVals, scale, vertices, edgeCache);
          const i2 = getOrCreateVertex(e2, x, y, z, cornerVals, scale, vertices, edgeCache);

          indices.push(i0, i1, i2);
        }
      }
    }
  }

  return { vertices, indices };
}

function getOrCreateVertex(
  edgeIndex: number,
  x: number,
  y: number,
  z: number,
  cornerVals: number[],
  scale: [number, number, number],
  vertices: number[],
  cache: Map<string, number>,
): number {
  const [c0Idx, c1Idx] = EDGE_VERTICES[edgeIndex]!;
  const c0 = CORNER_OFFSETS[c0Idx]!;
  const c1 = CORNER_OFFSETS[c1Idx]!;

  // Global edge key for deduplication
  const gx0 = x + c0[0], gy0 = y + c0[1], gz0 = z + c0[2];
  const gx1 = x + c1[0], gy1 = y + c1[1], gz1 = z + c1[2];

  // Canonical order
  const key =
    gx0 < gx1 || (gx0 === gx1 && (gy0 < gy1 || (gy0 === gy1 && gz0 <= gz1)))
      ? `${gx0},${gy0},${gz0}-${gx1},${gy1},${gz1}`
      : `${gx1},${gy1},${gz1}-${gx0},${gy0},${gz0}`;

  const existing = cache.get(key);
  if (existing !== undefined) return existing;

  // Interpolate vertex position (binary field → midpoint)
  const v0 = cornerVals[c0Idx] ?? 0;
  const v1 = cornerVals[c1Idx] ?? 0;
  let t = 0.5;
  if (Math.abs(v1 - v0) > 1e-6) {
    t = (0.5 - v0) / (v1 - v0);
    t = Math.max(0, Math.min(1, t));
  }

  // Position in original voxel-index coordinates (grid coords × scale)
  const px = ((gx0 + t * (gx1 - gx0))) * scale[0];
  const py = ((gy0 + t * (gy1 - gy0))) * scale[1];
  const pz = ((gz0 + t * (gz1 - gz0))) * scale[2];

  const idx = vertices.length / 3;
  vertices.push(px, py, pz);
  cache.set(key, idx);
  return idx;
}

// ─── Mesh simplification (vertex clustering) ────────────────────────────────

/**
 * Reduce a mesh to at most `maxTriangles` by vertex clustering
 * (Rossignac & Borrel): vertices are snapped to a uniform grid, each occupied
 * cell becomes one vertex at the mean of its members, and triangles whose
 * corners collapse into fewer than three cells are removed.
 *
 * Unlike dropping every Nth triangle, this never punches holes: coincident
 * triangles produced by the collapse are cancelled in pairs (mod 2), so the
 * boundary of the result equals the image of the input's boundary — a closed
 * surface stays closed. The cell size grows from the mean edge length until
 * the budget is met. If reaching the budget would collapse the geometry
 * entirely, the finest non-empty result is returned (over budget) rather than
 * discarding patient geometry for performance.
 */
export function simplifyMesh(
  vertices: ArrayLike<number>,
  indices: ArrayLike<number>,
  maxTriangles: number,
): { vertices: number[]; indices: number[] } {
  const triangleCount = Math.floor(indices.length / 3);
  if (triangleCount <= maxTriangles) {
    return { vertices: Array.from(vertices), indices: Array.from(indices) };
  }

  let cell = meanEdgeLength(vertices, indices);
  let best: { vertices: number[]; indices: number[] } | null = null;
  for (let attempt = 0; attempt < 40 && cell > 0 && Number.isFinite(cell); attempt++) {
    const clustered = clusterVertices(vertices, indices, cell);
    const count = clustered.indices.length / 3;
    if (count === 0) break;
    best = clustered;
    if (count <= maxTriangles) return clustered;
    cell *= 1.2;
  }
  return best ?? { vertices: Array.from(vertices), indices: Array.from(indices) };
}

/** @deprecated Kept for API compatibility; delegates to {@link simplifyMesh}. */
export function decimateMesh(
  vertices: number[],
  indices: number[],
  maxTriangles: number,
): { vertices: number[]; indices: number[] } {
  return simplifyMesh(vertices, indices, maxTriangles);
}

function meanEdgeLength(vertices: ArrayLike<number>, indices: ArrayLike<number>): number {
  const triangles = Math.floor(indices.length / 3);
  const step = Math.max(1, Math.floor(triangles / 2000));
  let total = 0;
  let n = 0;
  for (let t = 0; t < triangles; t += step) {
    const a = indices[t * 3]!, b = indices[t * 3 + 1]!;
    const dx = vertices[a * 3]! - vertices[b * 3]!;
    const dy = vertices[a * 3 + 1]! - vertices[b * 3 + 1]!;
    const dz = vertices[a * 3 + 2]! - vertices[b * 3 + 2]!;
    total += Math.hypot(dx, dy, dz);
    n++;
  }
  return n > 0 ? total / n : 0;
}

function clusterVertices(
  vertices: ArrayLike<number>,
  indices: ArrayLike<number>,
  cell: number,
): { vertices: number[]; indices: number[] } {
  const vertexCount = Math.floor(vertices.length / 3);
  const clusterOf = new Int32Array(vertexCount);
  const cellIds = new Map<string, number>();
  const sums: number[] = [];
  const counts: number[] = [];

  for (let v = 0; v < vertexCount; v++) {
    const x = vertices[v * 3]!, y = vertices[v * 3 + 1]!, z = vertices[v * 3 + 2]!;
    const key = `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
    let id = cellIds.get(key);
    if (id === undefined) {
      id = counts.length;
      cellIds.set(key, id);
      sums.push(0, 0, 0);
      counts.push(0);
    }
    clusterOf[v] = id;
    sums[id * 3] = (sums[id * 3] ?? 0) + x;
    sums[id * 3 + 1] = (sums[id * 3 + 1] ?? 0) + y;
    sums[id * 3 + 2] = (sums[id * 3 + 2] ?? 0) + z;
    counts[id] = (counts[id] ?? 0) + 1;
  }

  // Keep each distinct (unordered) triangle iff it occurs an odd number of
  // times: coincident pairs cancel, which keeps closed surfaces closed.
  const occurrences = new Map<string, { tri: [number, number, number]; n: number }>();
  const triangles = Math.floor(indices.length / 3);
  for (let t = 0; t < triangles; t++) {
    const a = clusterOf[indices[t * 3]!]!;
    const b = clusterOf[indices[t * 3 + 1]!]!;
    const c = clusterOf[indices[t * 3 + 2]!]!;
    if (a === b || b === c || a === c) continue;
    const key = [a, b, c].sort((p, q) => p - q).join(",");
    const entry = occurrences.get(key);
    if (entry) entry.n += 1;
    else occurrences.set(key, { tri: [a, b, c], n: 1 });
  }

  const remap = new Map<number, number>();
  const outVertices: number[] = [];
  const outIndices: number[] = [];
  const vertexFor = (cluster: number) => {
    let index = remap.get(cluster);
    if (index === undefined) {
      index = outVertices.length / 3;
      remap.set(cluster, index);
      const n = counts[cluster]!;
      outVertices.push(sums[cluster * 3]! / n, sums[cluster * 3 + 1]! / n, sums[cluster * 3 + 2]! / n);
    }
    return index;
  };
  for (const { tri, n } of occurrences.values()) {
    if (n % 2 === 0) continue;
    outIndices.push(vertexFor(tri[0]), vertexFor(tri[1]), vertexFor(tri[2]));
  }
  return { vertices: outVertices, indices: outIndices };
}

// ─── Surface smoothing (Taubin λ|μ) ─────────────────────────────────────────

/**
 * Remove the voxel "staircase" from a marching-cubes surface with Taubin's
 * λ|μ smoothing (Taubin 1995): alternating shrink (λ > 0) and inflate
 * (μ < -λ) Laplacian steps act as a low-pass filter on the surface without
 * the volume loss of plain Laplacian smoothing. Connectivity is untouched —
 * only vertex positions move, each by a fraction of a voxel toward the local
 * average of its own neighbours — so the result is still this patient's
 * segmentation, just without aliasing. Returns a new mesh; the input is kept.
 */
export function smoothMesh(
  mesh: MeshData,
  { iterations = 12, lambda = 0.5, mu = -0.53 } = {},
): MeshData {
  const vertexCount = mesh.vertices.length / 3;
  if (vertexCount === 0 || iterations <= 0) return mesh;

  // Unique-neighbour adjacency in CSR form.
  const neighbours: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const a = mesh.indices[t]!, b = mesh.indices[t + 1]!, c = mesh.indices[t + 2]!;
    neighbours[a]!.add(b).add(c);
    neighbours[b]!.add(a).add(c);
    neighbours[c]!.add(a).add(b);
  }
  const offsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) offsets[v + 1] = offsets[v]! + neighbours[v]!.size;
  const adjacency = new Uint32Array(offsets[vertexCount]!);
  for (let v = 0; v < vertexCount; v++) {
    let k = offsets[v]!;
    for (const n of neighbours[v]!) adjacency[k++] = n;
  }

  let current = Float32Array.from(mesh.vertices);
  let next = new Float32Array(current.length);
  for (let pass = 0; pass < iterations * 2; pass++) {
    const factor = pass % 2 === 0 ? lambda : mu;
    for (let v = 0; v < vertexCount; v++) {
      const start = offsets[v]!, end = offsets[v + 1]!;
      const i = v * 3;
      if (end === start) {
        next[i] = current[i]!; next[i + 1] = current[i + 1]!; next[i + 2] = current[i + 2]!;
        continue;
      }
      let sx = 0, sy = 0, sz = 0;
      for (let k = start; k < end; k++) {
        const j = adjacency[k]! * 3;
        sx += current[j]!; sy += current[j + 1]!; sz += current[j + 2]!;
      }
      const inv = 1 / (end - start);
      next[i] = current[i]! + factor * (sx * inv - current[i]!);
      next[i + 1] = current[i + 1]! + factor * (sy * inv - current[i + 1]!);
      next[i + 2] = current[i + 2]! + factor * (sz * inv - current[i + 2]!);
    }
    [current, next] = [next, current];
  }

  return { ...mesh, vertices: current };
}
