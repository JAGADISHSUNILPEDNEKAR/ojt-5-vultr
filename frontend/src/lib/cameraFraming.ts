/**
 * Camera framing from measured geometry (no per-patient constants).
 *
 * Given the corners of the region to show (e.g. the non-background MRI voxel
 * box, already expressed relative to the orbit target), a viewing direction
 * and the camera's field of view, find the smallest distance at which every
 * corner projects inside the viewport — an exact fit of the box, rather than
 * of its (much looser) bounding sphere.
 */

export type Vec3 = [number, number, number];

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const normalize = (a: Vec3): Vec3 => {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
};

/**
 * @param points  - Points relative to the orbit target.
 * @param toCamera - Direction from target to camera.
 * @param up      - Camera up vector (not parallel to toCamera).
 * @param fovY    - Vertical field of view, degrees.
 * @param aspect  - Viewport width / height.
 * @param margin  - Fraction of the viewport kept free on each side (0.05 = 5 %).
 * @returns Distance from the target along `toCamera`.
 */
export function fitDistance(
  points: readonly Vec3[],
  toCamera: Vec3,
  up: Vec3,
  fovY: number,
  aspect: number,
  margin = 0.05,
): number {
  const back = normalize(toCamera);
  const right = normalize(cross(up, back));
  const trueUp = cross(back, right);
  const tanY = Math.tan(((fovY * Math.PI) / 180) / 2) * (1 - 2 * margin);
  const tanX = tanY * aspect;

  let distance = 0;
  for (const p of points) {
    const depth = dot(p, back); // toward the camera
    distance = Math.max(
      distance,
      depth + Math.abs(dot(p, right)) / tanX,
      depth + Math.abs(dot(p, trueUp)) / tanY,
    );
  }
  return distance;
}
