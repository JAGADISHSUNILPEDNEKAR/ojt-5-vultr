/**
 * Architectural guard: nothing reachable from the medical workbench (/app
 * routes) may import the landing-page demo or its static assets, or generate
 * random geometry. The walk follows the real relative-import graph.
 */
import { readFileSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ENTRY_POINTS = [
  "pages/ViewerPage.tsx",
  "pages/ResultsPage.tsx",
  "pages/ReportPage.tsx",
  "pages/UploadPage.tsx",
  "pages/HomePage.tsx",
  "components/Layout.tsx",
];

const FORBIDDEN: [RegExp, string][] = [
  [/landing\//, "landing-page module"],
  [/BrainScene/, "landing BrainScene"],
  [/\.glb\b|\.gltf\b|useGLTF|GLTFLoader/, "static glTF/GLB model"],
  [/["'`]\/models\//, "public/models asset"],
  [/case\.json|sections\.json/, "landing demo data"],
  [/Math\.random\(/, "random geometry/data"],
];

function resolveImport(fromFile: string, spec: string): string | null {
  const base = resolve(dirname(fromFile), spec);
  for (const candidate of [base, `${base}.ts`, `${base}.tsx`, `${base}/index.ts`, `${base}/index.tsx`]) {
    if (existsSync(candidate) && !candidate.endsWith("/")) {
      try {
        readFileSync(candidate);
        return candidate;
      } catch {
        // directory
      }
    }
  }
  return null;
}

function reachableModules(): { modules: Map<string, string>; packages: Set<string> } {
  const seen = new Map<string, string>();
  const packages = new Set<string>();
  const queue = ENTRY_POINTS.map((entry) => resolve(SRC, entry));
  while (queue.length > 0) {
    const file = queue.pop()!;
    if (seen.has(file)) continue;
    const source = readFileSync(file, "utf8");
    seen.set(file, source);
    for (const match of source.matchAll(/(?:from|import)\s*\(?\s*["']([^"']+)["']/g)) {
      const spec = match[1]!;
      if (!spec.startsWith(".")) {
        packages.add(spec);
        continue;
      }
      const target = resolveImport(file, spec);
      if (target && /\.(ts|tsx)$/.test(target)) queue.push(target);
    }
  }
  return { modules: seen, packages };
}

describe("medical viewer isolation from demo content", () => {
  const { modules, packages } = reachableModules();

  it("imports no landing or glTF packages", () => {
    expect([...packages].filter((spec) => /landing|gltf/i.test(spec))).toEqual([]);
  });

  it("walks the viewer, 2D, 3D and mesh modules", () => {
    const names = [...modules.keys()].map((file) => file.slice(SRC.length + 1));
    for (const expected of [
      "pages/ViewerPage.tsx",
      "components/viewer/PlaneView.tsx",
      "components/viewer/Tumor3DViewer.tsx",
      "lib/meshGeneration.ts",
      "lib/sliceExtraction.ts",
      "lib/nifti.ts",
    ]) {
      expect(names).toContain(expected);
    }
    expect(names.some((name) => name.startsWith("landing/"))).toBe(false);
  });

  it.each(FORBIDDEN)("no reachable module references %s", (pattern, description) => {
    const offenders = [...modules.entries()]
      .filter(([, source]) => pattern.test(source))
      .map(([file]) => file.slice(SRC.length + 1));
    expect(offenders, `${description} referenced by: ${offenders.join(", ")}`).toEqual([]);
  });
});
