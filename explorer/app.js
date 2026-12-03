// Tonnetz explorer: the pitch-class Tonnetz flat, folding, on a torus and as
// its dual, with a piece's chords, the models' predictions and explanations,
// and a chord-transition model trained in the browser.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import {
  PLR,
  TRIAD_OF,
  lattice,
  plrNeighbours,
  train,
  triadCentroid,
  triadKey,
  triadPitches,
} from "./music.js";

const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const TYPE_NAMES = {
  M: "major",
  m: "minor",
  Mm7: "7",
  MM7: "maj7",
  mm7: "m7",
  mM7: "m(maj7)",
  o: "dim",
  o7: "dim7",
  "%7": "ø7",
  "+": "aug",
  "+7": "aug7",
  Ger: "German 6th",
  It: "Italian 6th",
  Fr: "French 6th",
};
const MOVE_NAMES = { P: "parallel", R: "relative", L: "leading-tone exchange" };
// Each dual move keeps two notes, so it crosses the edge they share: P the fifth, R the major third, L the minor third.
const EDGE_TYPES = {
  fifth: { color: 0xe0611f, step: 7, move: "P" },
  "major-third": { color: 0x009b7d, step: 4, move: "R" },
  "minor-third": { color: 0x7c6ae6, step: 3, move: "L" },
};
const SUPPORT = new THREE.Color(0x2f7fe0);
const AGAINST = new THREE.Color(0xe0484a);
const NEUTRAL = new THREE.Color(0xc9c9cf);
const SURFACE = 0xfafafa;
const INK = 0x18181b;
const CURRENT = 0xf2b84b;
const TILES = {
  flat: { M: new THREE.Color(0xf3f0ea), m: new THREE.Color(0xe8ecf2) },
  torus: { M: new THREE.Color(0xeee8dc), m: new THREE.Color(0xd2d9e4) },
};
const RING = 3;
const TUBE = 1.25;
const GRID = { columns: 9, rows: 5, spacing: 1.15 };
const PLAY_INTERVAL_MS = 700;
const PATH_LENGTH = 8;
const FOLD_MS = 2400;
// Heights above the surface, clear of the flat pieces a curved surface is drawn with.
const LIFT = { fill: 0.03, edge: 0.04, highlight: 0.05, note: 0.06, triad: 0.07, path: 0.09 };

const element = (id) => document.getElementById(id);
const container = element("scene");
const scene = new THREE.Scene();
const renderer = new THREE.WebGLRenderer({ antialias: true });
// Above 2x the extra pixels cost GPU time on phones without looking sharper.
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(SURFACE);
const labelLayer = new CSS2DRenderer();
labelLayer.domElement.style.position = "absolute";
labelLayer.domElement.style.inset = "0";
labelLayer.domElement.style.pointerEvents = "none";
container.append(renderer.domElement, labelLayer.domElement);
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(-3, -6, 10);
scene.add(new THREE.AmbientLight(0xffffff, 1.3), sun);

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
function makeControls(camera, flat) {
  const controls = new OrbitControls(camera, renderer.domElement);
  // Momentum is movement, so it goes when the system asks for reduced motion.
  controls.enableDamping = !reducedMotion.matches;
  // High enough that the view stays close to the finger while dragging, low enough to glide after.
  controls.dampingFactor = 0.22;
  if (flat) {
    // Left drag and one finger pan the flat grid; the default would rotate, which is off here.
    controls.enableRotate = false;
    controls.screenSpacePanning = true;
    controls.mouseButtons.LEFT = THREE.MOUSE.PAN;
    controls.touches.ONE = THREE.TOUCH.PAN;
    controls.minZoom = 0.6;
    controls.maxZoom = 4;
  } else {
    controls.minDistance = 4;
    controls.maxDistance = 40;
  }
  return controls;
}
const orthographic = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
orthographic.position.set(0, 0, 20);
const perspective = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
perspective.position.set(0, -8.5, 6.5);
const foldCamera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
foldCamera.position.set(0, -4, 25);
const flatControls = makeControls(orthographic, true);
const torusControls = makeControls(perspective, false);
const foldControls = makeControls(foldCamera, false);
for (const each of [torusControls, foldControls]) each.saveState();
let camera = orthographic;
let controls = flatControls;

const lineMaterials = [];
function lineMaterial(color, width, opacity) {
  const material = new LineMaterial({
    color,
    linewidth: width,
    transparent: opacity < 1,
    opacity,
    depthWrite: opacity === 1,
  });
  lineMaterials.push(material);
  return material;
}

function segments(points, material) {
  const geometry = new LineSegmentsGeometry().setPositions(
    points.flatMap((point) => [point.x, point.y, point.z]),
  );
  return new LineSegments2(geometry, material);
}

function setSegments(line, points) {
  line.geometry.dispose();
  line.geometry = new LineSegmentsGeometry().setPositions(
    points.flatMap((point) => [point.x, point.y, point.z]),
  );
}

function clearGroup(group) {
  for (const child of group.children) child.geometry.dispose();
  group.clear();
}

function label(text, className) {
  const node = document.createElement("div");
  node.className = className;
  node.textContent = text;
  return new CSS2DObject(node);
}

function chordName(root, type) {
  return `${NAMES[root]} ${TYPE_NAMES[type] ?? type}`;
}

const splitKey = (key) => key.split(":").map((part, index) => (index ? part : Number(part)));

// Shared materials, so stepping through a piece does not pile up new ones.
const intervalMaterials = Object.fromEntries(
  Object.values(EDGE_TYPES).map(({ color }) => [color, lineMaterial(color, 3.5, 1)]),
);
const pathMaterials = Array.from({ length: PATH_LENGTH }, (_, age) =>
  lineMaterial(INK, 3, 0.25 + (0.65 * (age + 1)) / PATH_LENGTH),
);
const fillMaterials = {
  flat: new THREE.MeshBasicMaterial({
    color: CURRENT,
    transparent: true,
    opacity: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  }),
  curved: new THREE.MeshBasicMaterial({
    color: CURRENT,
    transparent: true,
    opacity: 0.9,
    side: THREE.DoubleSide,
    depthWrite: false,
  }),
};

// Every view maps lattice coordinates to space with place(); everything else is built from that.
function normalAt(view, [a, b]) {
  const e = 1e-3;
  const along = view.place([a + e, b]).sub(view.place([a - e, b]));
  const across = view.place([a, b + e]).sub(view.place([a, b - e]));
  return along.cross(across).normalize();
}

function at(view, coords, lift = 0) {
  const point = view.place(coords);
  return lift ? point.add(normalAt(view, coords).multiplyScalar(lift)) : point;
}

function curve(view, start, delta, lift) {
  const samples = view.smooth ? 16 : 1;
  const points = [];
  for (let index = 0; index < samples; index += 1) {
    for (const t of [index / samples, (index + 1) / samples]) {
      points.push(at(view, [start[0] + t * delta[0], start[1] + t * delta[1]], lift));
    }
  }
  return points;
}

// A triangle cut into small ones, so it can follow a curved surface; returns lattice coordinates.
function triangleCoords(view, given) {
  // Same winding for every triangle, so all of them face outwards and catch the light.
  const [first, second, third] = given;
  const turn =
    (second[0] - first[0]) * (third[1] - first[1]) -
    (second[1] - first[1]) * (third[0] - first[0]);
  const corners = turn < 0 ? [first, third, second] : given;
  const steps = view.smooth ? 12 : 1;
  const point = (row, column) => {
    const weights = [1 - (row + column) / steps, row / steps, column / steps];
    return [0, 1].map((axis) =>
      weights.reduce((sum, weight, index) => sum + weight * corners[index][axis], 0),
    );
  };
  const coords = [];
  for (let row = 0; row < steps; row += 1) {
    for (let column = 0; column < steps - row; column += 1) {
      coords.push(point(row, column), point(row + 1, column), point(row, column + 1));
      if (column < steps - row - 1)
        coords.push(point(row + 1, column), point(row + 1, column + 1), point(row, column + 1));
    }
  }
  return coords;
}

const triangleVertices = (view, corners, lift) =>
  triangleCoords(view, corners).map((coords) => at(view, coords, lift));

// Shortest way round the torus between two lattice points (3 places one way, 4 the other).
function wrappedDelta(from, to) {
  return [3, 4].map((period, axis) => {
    const delta = (((to[axis] - from[axis]) % period) + period) % period;
    return delta > period / 2 ? delta - period : delta;
  });
}

function makeView(spec) {
  const view = {
    ...spec,
    group: new THREE.Group(),
    notes: [],
    triads: [],
    hits: [],
    edges: {},
    fill: new THREE.Group(),
    highlight: new THREE.Group(),
    path: new THREE.Group(),
    triadGroup: new THREE.Group(),
  };
  view.tiles = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 1,
      metalness: 0,
      side: THREE.DoubleSide,
    }),
  );
  view.group.add(view.tiles);
  for (const [name, edge] of Object.entries(EDGE_TYPES)) {
    view.edges[name] = segments([], lineMaterial(edge.color, spec.edgeWidth, spec.edgeOpacity));
    view.group.add(view.edges[name]);
  }
  for (const { pitch, coords } of spec.notePlaces) {
    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.13, 24, 16),
      new THREE.MeshStandardMaterial({ color: NEUTRAL.clone(), roughness: 0.6 }),
    );
    const tag = label(NAMES[pitch], "label");
    marker.add(tag);
    const hit = new THREE.Mesh(
      new THREE.SphereGeometry(0.3, 8, 6),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.userData = { kind: "note", pitch };
    view.notes.push({ pitch, coords, marker, hit, tag });
    view.hits.push(hit);
    view.group.add(marker, hit);
  }
  for (const { key, coords } of spec.triadPlaces) {
    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(spec.triadSize, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xb5b5bc }),
    );
    const [root, kind] = splitKey(key);
    // With every triad named, names sit above small dots; otherwise the few shown sit inside them.
    const tag = label(
      kind === "M" ? NAMES[root] : NAMES[root].toLowerCase(),
      spec.allLabels ? "label triad-name" : "label triad-label",
    );
    tag.visible = Boolean(spec.allLabels);
    marker.add(tag);
    const hit = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(0.22, spec.triadSize * 1.6), 8, 6),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.userData = { kind: "triad", key };
    view.triads.push({ key, coords, marker, hit, tag });
    view.hits.push(hit);
    view.triadGroup.add(marker, hit);
  }
  view.group.add(view.triadGroup, view.fill, view.highlight, view.path);
  scene.add(view.group);
  layout(view);
  return view;
}

// Place everything that depends on the shape: called once, or every frame while folding.
function layout(view) {
  for (const item of [...view.notes, ...view.triads]) {
    const point = at(view, item.coords, item.pitch === undefined ? LIFT.triad : LIFT.note);
    item.marker.position.copy(point);
    item.hit.position.copy(point);
  }
  for (const [name, edge] of Object.entries(EDGE_TYPES)) {
    setSegments(
      view.edges[name],
      view
        .edgeLines(edge.step)
        .flatMap(([start, delta]) => curve(view, start, delta, LIFT.edge)),
    );
  }
  const positions = [];
  const normals = [];
  const colors = [];
  for (const { corners, kind } of view.triangles) {
    for (const coords of triangleCoords(view, corners)) {
      positions.push(...view.place(coords).toArray());
      // Normals from the surface itself, so the small pieces shade as one smooth shape.
      normals.push(...normalAt(view, coords).toArray());
      colors.push(...view.palette[kind].toArray());
    }
  }
  view.tiles.geometry.dispose();
  view.tiles.geometry = new THREE.BufferGeometry();
  view.tiles.geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  view.tiles.geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  view.tiles.geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  view.afterLayout?.(view);
}

// Flat view: the classic Tonnetz grid; fifths run horizontally, major thirds up-right.
const flatPoint = (i, j) =>
  new THREE.Vector3(
    GRID.spacing * (i + j / 2 - (GRID.columns - 1) / 2 - (GRID.rows - 1) / 4),
    (GRID.spacing * (j - (GRID.rows - 1) / 2) * Math.sqrt(3)) / 2,
    0,
  );
const flatPitch = (i, j) => (((7 * i + 4 * j) % 12) + 12) % 12;
const FLAT_STEPS = { 7: [1, 0], 4: [0, 1], 3: [1, -1] };
const flatCells = [];
for (let column = 0; column < GRID.columns; column += 1) {
  for (let row = 0; row < GRID.rows; row += 1) flatCells.push([column, row]);
}

const inGrid = (column, row) =>
  column >= 0 && column < GRID.columns && row >= 0 && row < GRID.rows;
const centroidOf = (corners) =>
  [0, 1].map((axis) => corners.reduce((sum, corner) => sum + corner[axis], 0) / 3);

const flatTriangles = [];
for (const [i, j] of flatCells) {
  if (!inGrid(i + 1, j) || !inGrid(i, j + 1)) continue;
  flatTriangles.push({
    key: triadKey(flatPitch(i, j), "M"),
    kind: "M",
    corners: [
      [i, j],
      [i + 1, j],
      [i, j + 1],
    ],
  });
  if (inGrid(i + 1, j + 1)) {
    flatTriangles.push({
      key: triadKey((flatPitch(i, j) + 4) % 12, "m"),
      kind: "m",
      corners: [
        [i + 1, j],
        [i, j + 1],
        [i + 1, j + 1],
      ],
    });
  }
}
for (const triangle of flatTriangles)
  triangle.pitches = triangle.corners.map(([i, j]) => flatPitch(i, j));

const flatView = makeView({
  name: "flat",
  place: ([i, j]) => flatPoint(i, j),
  smooth: false,
  palette: TILES.flat,
  edgeWidth: 1.5,
  edgeOpacity: 0.5,
  triadSize: 0.05,
  notePlaces: flatCells.map(([i, j]) => ({ pitch: flatPitch(i, j), coords: [i, j] })),
  triadPlaces: flatTriangles.map(({ key, corners }) => ({ key, coords: centroidOf(corners) })),
  edgeLines: (step) =>
    flatCells
      .filter(([i, j]) => inGrid(i + FLAT_STEPS[step][0], j + FLAT_STEPS[step][1]))
      .map((cell) => [cell, FLAT_STEPS[step]]),
  triangles: flatTriangles,
  // A triad appears several times on the flat grid; the path takes the copy nearest the previous chord.
  pathCoords: (key, near) =>
    flatTriangles
      .filter((triangle) => triangle.key === key)
      .map(({ corners }) => centroidOf(corners))
      .reduce(
        (best, coords) =>
          !best ||
          Math.hypot(coords[0] - near[0], coords[1] - near[1]) <
            Math.hypot(best[0] - near[0], best[1] - near[1])
            ? coords
            : best,
        null,
      ),
  pathStart: [(GRID.columns - 1) / 2, (GRID.rows - 1) / 2],
});

// Torus coordinates: +4 semitones goes round one way (3 places), +3 the other way (4 places).
function torusPoint([a, b]) {
  const u = (2 * Math.PI * a) / 3;
  const v = (2 * Math.PI * b) / 4;
  const radius = RING + TUBE * Math.cos(v);
  return new THREE.Vector3(radius * Math.cos(u), radius * Math.sin(u), TUBE * Math.sin(v));
}
const TORUS_STEPS = { 7: [1, -1], 4: [1, 0], 3: [0, -1] };
const allTriads = [];
for (let root = 0; root < 12; root += 1)
  for (const kind of ["M", "m"]) allTriads.push(triadKey(root, kind));

// Corner order: root, then the third or fifth reached by one step.
function torusTriangle(key) {
  const [root, kind] = splitKey(key);
  const [a, b] = lattice(root);
  return {
    key,
    kind,
    corners:
      kind === "M"
        ? [
            [a, b],
            [a + 1, b],
            [a + 1, b - 1],
          ]
        : [
            [a, b],
            [a, b - 1],
            [a + 1, b - 1],
          ],
    pitches: triadPitches(root, kind),
  };
}
const torusTriangles = allTriads.map(torusTriangle);
const torusLike = {
  place: torusPoint,
  smooth: true,
  palette: TILES.torus,
  triangles: torusTriangles,
  triadPlaces: allTriads.map((key) => ({ key, coords: triadCentroid(...splitKey(key)) })),
  pathCoords: (key) => triadCentroid(...splitKey(key)),
  wrap: true,
};

const torusView = makeView({
  ...torusLike,
  name: "torus",
  edgeWidth: 1.5,
  edgeOpacity: 0.6,
  triadSize: 0.05,
  allLabels: true,
  notePlaces: Array.from({ length: 12 }, (_, pitch) => ({ pitch, coords: lattice(pitch) })),
  edgeLines: (step) =>
    Array.from({ length: 12 }, (_, pitch) => [lattice(pitch), TORUS_STEPS[step]]),
});

// Dual: the 24 triads are the points and the P, R, L moves between them are the edges.
const MOVE_OF_STEP = Object.fromEntries(
  Object.values(EDGE_TYPES).map(({ step, move }) => [step, move]),
);
const dualView = makeView({
  ...torusLike,
  name: "dual",
  edgeWidth: 3,
  edgeOpacity: 0.9,
  triadSize: 0.08,
  allLabels: true,
  notePlaces: [],
  edgeLines: (step) =>
    Array.from({ length: 12 }, (_, root) => {
      const from = triadCentroid(root, "M");
      const to = triadCentroid((root + PLR[MOVE_OF_STEP[step]]) % 12, "m");
      return [from, wrappedDelta(from, to)];
    }),
});

// Folding: one patch holding each note once, rolled into a tube and then bent into the torus.
const PATCH = { columns: 3, rows: 4 };
// Columns step by major thirds, rows by minor thirds.
const patchPitch = (column, row) => (((4 * column + 9 * row) % 12) + 12) % 12;
const patchPoints = [];
for (let column = 0; column <= PATCH.columns; column += 1) {
  for (let row = 0; row <= PATCH.rows; row += 1) patchPoints.push([column, row]);
}

const inPatch = (column, row) =>
  column >= 0 && column <= PATCH.columns && row >= 0 && row <= PATCH.rows;
const patchTriangles = [];
for (let column = 0; column < PATCH.columns; column += 1) {
  for (let row = 1; row <= PATCH.rows; row += 1) {
    const root = patchPitch(column, row);
    const [rootColumn, rootRow] = lattice(root);
    const offset = [column - rootColumn, row - rootRow];
    for (const kind of ["M", "m"]) {
      const triangle = torusTriangle(triadKey(root, kind));
      patchTriangles.push({
        ...triangle,
        corners: triangle.corners.map(([x, y]) => [x + offset[0], y + offset[1]]),
      });
    }
  }
}
const ALONG = (2 * Math.PI * RING) / PATCH.columns;
const AROUND = (2 * Math.PI * TUBE) / PATCH.rows;
// Flat cells as big as the torus cells, so the patch keeps its size while it folds.
const FOLD_SPACING = Math.sqrt((ALONG * AROUND) / (Math.sqrt(3) / 2));
const ramp = (from, to, t) => Math.min(1, Math.max(0, (t - from) / (to - from)));

function foldPoint([a, b], t) {
  const [x0, y0] = [a - PATCH.columns / 2, b - PATCH.rows / 2];
  // 1. The patch as it sits on the flat grid (fifths across, major thirds up-right) straightens into a rectangle.
  const straight = ramp(0, 0.3, t);
  const x = ((1 - straight) * FOLD_SPACING * (x0 - y0)) / 2 + straight * ALONG * x0;
  const y =
    ((1 - straight) * FOLD_SPACING * (x0 + y0) * Math.sqrt(3)) / 2 + straight * AROUND * y0;
  // 2. It rolls into a tube, gluing the top edge to the bottom one.
  const roll = ramp(0.3, 0.65, t) / TUBE;
  const [across, depth] =
    roll < 1e-6 ? [y, 0] : [Math.sin(roll * y) / roll, -(1 - Math.cos(roll * y)) / roll];
  // 3. The tube bends into a ring, gluing its two ends.
  const bend = ramp(0.65, 1, t) / RING;
  if (bend < 1e-6) return new THREE.Vector3(x, across, depth);
  const distance = depth + TUBE + 1 / bend;
  return new THREE.Vector3(
    distance * Math.sin(bend * x),
    across,
    distance * Math.cos(bend * x) - TUBE - 1 / bend,
  );
}

const foldView = makeView({
  name: "fold",
  t: 0,
  place(coords) {
    return foldPoint(coords, this.t);
  },
  smooth: true,
  palette: TILES.torus,
  edgeWidth: 1.5,
  edgeOpacity: 0.6,
  triadSize: 0.05,
  notePlaces: patchPoints.map(([a, b]) => ({ pitch: patchPitch(a, b), coords: [a, b] })),
  triadPlaces: patchTriangles.map(({ key, corners }) => ({ key, coords: centroidOf(corners) })),
  edgeLines: (step) =>
    patchPoints
      .filter(([a, b]) => inPatch(a + TORUS_STEPS[step][0], b + TORUS_STEPS[step][1]))
      .map((point) => [point, TORUS_STEPS[step]]),
  triangles: patchTriangles,
  // Keep the shape centred and the same size, and tip the finished ring towards the viewer.
  afterLayout: (view) => {
    const points = view.notes.map(({ marker }) => marker.position);
    const centre = points
      .reduce((sum, point) => sum.add(point), new THREE.Vector3())
      .divideScalar(points.length || 1);
    const radius = Math.max(...points.map((point) => point.distanceTo(centre)), 1);
    view.group.scale.setScalar(7 / radius);
    view.group.rotation.x = -ramp(0.65, 1, view.t) * (Math.PI / 2 - 0.55);
    view.group.position
      .copy(centre)
      .multiplyScalar(-7 / radius)
      .applyEuler(view.group.rotation);
  },
});

const VIEWS = [flatView, foldView, torusView, dualView];
let activeView = flatView;
const VIEW_SETUP = new Map([
  [
    flatView,
    {
      camera: orthographic,
      controls: flatControls,
      hint: "Drag to move · scroll to zoom · double-click to reset · click a note or triad to hear it",
    },
  ],
  [
    foldView,
    {
      camera: foldCamera,
      controls: foldControls,
      hint: "The flat grid repeats every 12 notes. Glue opposite edges of one repeat and you get the torus.",
    },
  ],
  [
    torusView,
    {
      camera: perspective,
      controls: torusControls,
      hint:
        "Each tile is a triad: warm for major, blue-grey for minor. " +
        "The orange fifths wind round as one circle of fifths. Drag to turn it.",
    },
  ],
  [
    dualView,
    {
      camera: perspective,
      controls: torusControls,
      hint:
        "Each point is a triad. Lines are P (orange), R (green) and L (purple) moves, " +
        "each crossing the edge both chords share.",
    },
  ],
]);

const FLAT_BOUNDS = new THREE.Box3().setFromObject(flatView.group);
const flatCentre = FLAT_BOUNDS.getCenter(new THREE.Vector3());
orthographic.position.set(flatCentre.x, flatCentre.y, 20);
flatControls.target.copy(flatCentre).setZ(0);
flatControls.update();
flatControls.saveState();

// The view centre may roam over the middle half of the grid, so most of it stays on screen.
const PAN_LIMIT = FLAT_BOUNDS.clone().expandByVector(
  FLAT_BOUNDS.getSize(new THREE.Vector3()).multiplyScalar(-0.25),
);
// Past that the view springs back once released, instead of losing the lattice.
const pressed = new Set();
function settleFlat() {
  if (pressed.size || controls !== flatControls) return false;
  const inside = flatControls.target.clone().clamp(PAN_LIMIT.min, PAN_LIMIT.max);
  const gap = inside.sub(flatControls.target);
  if (gap.lengthSq() < 1e-6) return false;
  gap.multiplyScalar(reducedMotion.matches ? 1 : 0.2);
  flatControls.target.add(gap);
  orthographic.position.add(gap);
  return true;
}

// A triad's sides are a major third, a minor third and a fifth: colour each by its interval.
function intervalColor(first, second) {
  const step = (second - first + 12) % 12;
  const name = [3, 9].includes(step)
    ? "minor-third"
    : [4, 8].includes(step)
      ? "major-third"
      : "fifth";
  return EDGE_TYPES[name].color;
}

function highlightTriad(view, key) {
  clearGroup(view.fill);
  clearGroup(view.highlight);
  if (!key) return;
  for (const { corners, pitches } of view.triangles.filter(
    (triangle) => triangle.key === key,
  )) {
    const vertices = triangleVertices(view, corners, LIFT.fill);
    view.fill.add(
      new THREE.Mesh(
        new THREE.BufferGeometry().setFromPoints(vertices),
        view.smooth ? fillMaterials.curved : fillMaterials.flat,
      ),
    );
    for (const [from, to] of [
      [0, 1],
      [1, 2],
      [2, 0],
    ]) {
      const delta = [corners[to][0] - corners[from][0], corners[to][1] - corners[from][1]];
      view.highlight.add(
        segments(
          curve(view, corners[from], delta, LIFT.highlight),
          intervalMaterials[intervalColor(pitches[from], pitches[to])],
        ),
      );
    }
  }
}

// The last few chords as a trail, fading with age, ending on the current one.
function drawPath(view, keys) {
  clearGroup(view.path);
  if (!view.pathCoords || !element("show-path").checked) return;
  let previous = view.pathStart ?? [0, 0];
  const stops = [...keys]
    .reverse()
    .map((key) => (previous = view.pathCoords(key, previous)))
    .reverse();
  stops.slice(1).forEach((stop, index) => {
    const from = stops[index];
    const delta = view.wrap ? wrappedDelta(from, stop) : [stop[0] - from[0], stop[1] - from[1]];
    const age = PATH_LENGTH - stops.length + index + 1;
    view.path.add(
      segments(curve(view, from, delta, LIFT.path), pathMaterials[Math.max(0, age)]),
    );
  });
}

let data;
let piece;
let trained;
let current = 0;
let timer;

const EASE_OUT = "cubic-bezier(0.23, 1, 0.32, 1)";

function setView(view) {
  // Swapping views is a jump cut; a short fade-in says "same notes, new shape". Opacity only, so reduced motion keeps it.
  if (view !== activeView)
    container.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200, easing: EASE_OUT });
  activeView = view;
  ({ camera, controls } = VIEW_SETUP.get(view));
  for (const each of VIEWS) {
    each.group.visible = each === view;
    element(`view-${each.name}`).setAttribute("aria-pressed", String(each === view));
  }
  for (const each of [flatControls, torusControls, foldControls])
    each.enabled = each === controls;
  element("hint").textContent = VIEW_SETUP.get(view).hint;
  element("fold-bar").hidden = view !== foldView;
  resize();
  render();
}

function resize() {
  const { clientWidth: width, clientHeight: height } = container;
  renderer.setSize(width, height);
  labelLayer.setSize(width, height);
  for (const each of [perspective, foldCamera]) {
    each.aspect = width / height;
    each.updateProjectionMatrix();
  }
  // Fit the whole flat grid, with a margin, whatever the window's shape.
  const size = FLAT_BOUNDS.getSize(new THREE.Vector3());
  const aspect = width / height;
  const halfHeight = Math.max(size.y * 0.62, (size.x * 0.56) / aspect);
  Object.assign(orthographic, {
    left: -halfHeight * aspect,
    right: halfHeight * aspect,
    top: halfHeight,
    bottom: -halfHeight,
  });
  orthographic.updateProjectionMatrix();
  for (const material of lineMaterials) material.resolution.set(width, height);
}

let audio;
function play(pitches, root) {
  audio ??= new AudioContext();
  const now = audio.currentTime;
  for (const note of [48 + root, ...pitches.map((pitch) => 60 + pitch)]) {
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.type = "triangle";
    oscillator.frequency.value = 440 * 2 ** ((note - 69) / 12);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.1, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.7);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.75);
  }
}

function example() {
  return piece.predictions[current];
}

function totals() {
  const steps = example().models[element("model").value].attributions;
  return Array.from({ length: 12 }, (_, pitch) =>
    steps.reduce((sum, step) => sum + step[pitch], 0),
  );
}

function triadOf({ root, chord_type: type }) {
  const kind = TRIAD_OF[type];
  return kind ? triadKey(root, kind) : undefined;
}

function targetTriad() {
  return triadOf(example().target);
}

function relationTo(key) {
  const target = targetTriad();
  if (!target) return "";
  if (key === target) return "the target chord's triad";
  const moves = Object.keys(PLR);
  const index = plrNeighbours(...splitKey(target)).indexOf(key);
  return index >= 0 ? `${MOVE_NAMES[moves[index]]} (${moves[index]}) of the target` : "";
}

// The triads of the chords leading up to the current one, repeats merged.
function recentTriads() {
  const keys = piece.predictions
    .slice(0, current + 1)
    .map((entry) => triadOf(entry.target))
    .filter(Boolean)
    .filter((key, index, all) => key !== all[index - 1]);
  return keys.slice(-PATH_LENGTH);
}

const TRIAD_ROLES = {
  target: { size: 2.2, color: INK },
  neighbour: { size: 1.5, color: 0x71717a },
  other: { size: 1, color: 0xb5b5bc },
};

function paintView(view) {
  const values = totals();
  const scale = Math.max(...values.map(Math.abs)) || 1;
  for (const { pitch, marker } of view.notes) {
    const share = values[pitch] / scale;
    marker.material.color.copy(NEUTRAL).lerp(share >= 0 ? SUPPORT : AGAINST, Math.abs(share));
    marker.scale.setScalar(0.8 + 1.4 * Math.abs(share));
  }
  const target = targetTriad();
  const neighbours = new Set(target ? plrNeighbours(...splitKey(target)) : []);
  const roleOf = (key) => {
    if (key === target) return TRIAD_ROLES.target;
    return neighbours.has(key) ? TRIAD_ROLES.neighbour : TRIAD_ROLES.other;
  };
  for (const { key, marker, tag } of view.triads) {
    const role = roleOf(key);
    marker.scale.setScalar(view.allLabels ? Math.min(role.size, 1.4) : role.size);
    marker.material.color.set(role.color);
    tag.visible = Boolean(view.allLabels) || role !== TRIAD_ROLES.other;
    tag.element.classList.toggle("current", role === TRIAD_ROLES.target);
  }
  highlightTriad(view, target);
  drawPath(view, recentTriads());
}

function paintScene() {
  for (const view of VIEWS) paintView(view);
}

// Labels on the far side of a curved surface would show through it; fade them.
const toCamera = new THREE.Vector3();
function fadeHiddenLabels() {
  if (!activeView.smooth) return;
  activeView.group.updateMatrixWorld();
  for (const { coords, marker, tag } of [...activeView.notes, ...activeView.triads]) {
    if (!tag.visible) continue;
    const normal = normalAt(activeView, coords).applyQuaternion(activeView.group.quaternion);
    toCamera.copy(camera.position).sub(marker.getWorldPosition(new THREE.Vector3()));
    tag.element.style.opacity = normal.dot(toCamera) > 0 ? "" : "0.12";
  }
}

function chordPitches() {
  const chord = piece.chords.find((candidate) => candidate.onset === example().time);
  return chord ? chord.pitches : [];
}

function renderPredictions() {
  const { target } = example();
  const box = element("predictions");
  box.replaceChildren();
  for (const [name, result] of Object.entries(example().models)) {
    const block = document.createElement("div");
    block.className = "model";
    const head = document.createElement("div");
    head.className = "model-head";
    const right = sameChord(result.top[0], target);
    head.append(text(name), text(right ? "✓ correct" : "✗ wrong"));
    block.append(head);

    for (const guess of result.top) {
      const row = document.createElement("div");
      const hit = sameChord(guess, target);
      row.className = `guess${hit ? " correct" : ""}`;
      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("div");
      fill.style.width = `${Math.max(2, 100 * guess.probability)}%`;
      bar.append(fill);
      const label = text(chordName(guess.root, guess.chord_type));
      label.title = label.textContent;
      row.append(
        label,
        bar,
        text(`${Math.round(100 * guess.probability)}%`),
        text(hit ? "✓" : "", "mark"),
      );
      block.append(row);
    }
    box.append(block);
  }
  if (trained) {
    const guess = trained.predict(previousChord(example().time));
    const [root, type] = CLASSES[guess].split(":");
    const block = document.createElement("div");
    block.className = "model-head";
    const right = sameChord({ root: Number(root), chord_type: type }, target);
    block.append(
      text(`trained here: ${chordName(Number(root), type)}`),
      text(right ? "✓ correct" : "✗ wrong"),
    );
    box.append(block);
  }
}

function renderAttributions() {
  const values = totals();
  const table = element("attributions");
  table.replaceChildren();
  values
    .map((value, pitch) => ({ value, pitch }))
    .sort((a, b) => b.value - a.value)
    .forEach(({ value, pitch }) => {
      const row = table.insertRow();
      const name = row.insertCell();
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = value >= 0 ? "var(--support)" : "var(--against)";
      name.append(dot, text(NAMES[pitch]));
      const cell = row.insertCell();
      cell.className = "value";
      cell.textContent = value.toFixed(3);
    });
}

function renderTimeline() {
  const model = element("model").value;
  [...element("timeline").children].forEach((cell, index) => {
    const entry = piece.predictions[index];
    cell.classList.toggle("current", index === current);
    cell.classList.toggle("hit", sameChord(entry.models[model].top[0], entry.target));
  });
}

function show() {
  const { target } = example();
  element("position").textContent = `${current + 1} / ${piece.predictions.length}`;
  element("chord").textContent = chordName(target.root, target.chord_type);
  const chord = piece.chords.find((candidate) => candidate.onset === example().time);
  element("chord-label").textContent = chord ? `Roman numeral ${chord.label}` : "";
  paintScene();
  renderPredictions();
  renderAttributions();
  renderTimeline();
  render();
}

function text(content, className) {
  const span = document.createElement("span");
  span.textContent = content;
  if (className) span.className = className;
  return span;
}

function sameChord(first, second) {
  return first.root === second.root && first.chord_type === second.chord_type;
}

function step(offset) {
  current = Math.min(piece.predictions.length - 1, Math.max(0, current + offset));
  show();
  const pitches = chordPitches();
  if (pitches.length) play(pitches, example().target.root);
}

function choosePiece(name) {
  piece = { ...data.pieces[name], name };
  current = 0;
  // The trained model left out the previous sonata only, so it may have seen this one.
  trained = undefined;
  element("training").replaceChildren();
  const timeline = element("timeline");
  timeline.replaceChildren(
    ...piece.predictions.map((entry, index) => {
      const cell = document.createElement("button");
      cell.className = "cell";
      cell.title = chordName(entry.target.root, entry.target.chord_type);
      cell.setAttribute("aria-label", `Chord ${index + 1}: ${cell.title}`);

      cell.addEventListener("click", () => {
        current = index;
        step(0);
      });
      return cell;
    }),
  );
  updateTraining();
  show();
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const tooltip = element("tooltip");

function pick(event) {
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set(
    ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
    -((event.clientY - bounds.top) / bounds.height) * 2 + 1,
  );
  raycaster.setFromCamera(pointer, camera);
  const targets = activeView.hits.filter(
    (hit) => hit.userData.kind === "note" || activeView.triadGroup.visible,
  );
  return raycaster.intersectObjects(targets)[0]?.object.userData;
}

function describe(found) {
  if (found.kind === "note") {
    const value = totals()[found.pitch];
    return [
      `${value >= 0 ? "+" : ""}${value.toFixed(3)}`,
      `${NAMES[found.pitch]}: ${value >= 0 ? "favours" : "counts against"} the prediction`,
    ];
  }
  const [root, kind] = splitKey(found.key);
  return [chordName(root, kind), relationTo(found.key) || "triad"];
}

renderer.domElement.addEventListener("pointermove", (event) => {
  const found = pick(event);
  if (!event.buttons) renderer.domElement.style.cursor = found ? "pointer" : "grab";
  if (!found || !piece) {
    tooltip.classList.remove("visible");
    return;
  }
  const [value, detail] = describe(found);
  const strong = document.createElement("strong");
  strong.textContent = value;
  tooltip.replaceChildren(strong, text(detail));
  const bounds = container.getBoundingClientRect();
  tooltip.style.left = `${event.clientX - bounds.left + 14}px`;
  tooltip.style.top = `${event.clientY - bounds.top + 14}px`;
  tooltip.classList.add("visible");
});
renderer.domElement.addEventListener("pointerleave", () => {
  tooltip.classList.remove("visible");
});
// A drag ends with a click event too; only a press that stays put plays a sound.
let pressedAt = { x: 0, y: 0 };
renderer.domElement.addEventListener("pointerdown", (event) => {
  pressedAt = { x: event.clientX, y: event.clientY };
  pressed.add(event.pointerId);
  renderer.domElement.style.cursor = "grabbing";
});
for (const type of ["pointerup", "pointercancel"]) {
  renderer.domElement.addEventListener(type, (event) => {
    pressed.delete(event.pointerId);
    renderer.domElement.style.cursor = "";
  });
}
renderer.domElement.addEventListener("click", (event) => {
  if (Math.hypot(event.clientX - pressedAt.x, event.clientY - pressedAt.y) > 8) return;
  const found = pick(event);
  if (!found) return;
  if (found.kind === "note") return play([found.pitch], found.pitch);
  const [root, kind] = splitKey(found.key);
  play(triadPitches(root, kind), root);
});

function render() {
  fadeHiddenLabels();
  renderer.render(scene, camera);
  labelLayer.render(scene, camera);
}
flatControls.addEventListener("change", render);
torusControls.addEventListener("change", render);
foldControls.addEventListener("change", render);
// Damping keeps the view gliding after release; update() renders only while it moves.
renderer.setAnimationLoop(() => {
  if (!controls.update() && settleFlat()) render();
});
// Double-click on empty space brings the view back to where it started.
renderer.domElement.addEventListener("dblclick", (event) => {
  if (!pick(event)) controls.reset();
});
// Follow the container itself: its size settles after the side panel lays out.
new ResizeObserver(() => {
  resize();
  render();
}).observe(container);

for (const name of Object.keys(EDGE_TYPES)) {
  element(`edge-${name}`).addEventListener("change", (event) => {
    for (const view of VIEWS) view.edges[name].visible = event.target.checked;
    render();
  });
}
element("show-triads").addEventListener("change", (event) => {
  for (const view of VIEWS) view.triadGroup.visible = event.target.checked;
  render();
});
element("show-path").addEventListener("change", () => {
  if (piece) paintScene();
  render();
});
for (const view of VIEWS)
  element(`view-${view.name}`).addEventListener("click", () => setView(view));

// Folding: the slider sets how far; the button plays it through, and grabbing the slider takes over.
let folding;
let foldTarget = 1;
function setFold(t) {
  foldView.t = t;
  element("fold").value = String(Math.round(t * 1000));
  layout(foldView);
  if (piece) paintView(foldView);
  render();
}

const easeInOut = (progress) =>
  progress < 0.5 ? 4 * progress ** 3 : 1 - (-2 * progress + 2) ** 3 / 2;

const foldLabel = (towardsTorus) => {
  element("fold-play").textContent = towardsTorus ? "Fold" : "Unfold";
};

element("fold").addEventListener("input", (event) => {
  cancelAnimationFrame(folding);
  folding = undefined;
  setFold(Number(event.target.value) / 1000);
  foldLabel(foldView.t < 1);
});

element("fold-play").addEventListener("click", () => {
  // Mid-fold, a click turns it round; otherwise it goes to whichever end it is not at.
  const idleTarget = foldView.t >= 1 ? 0 : 1;
  const to = folding ? 1 - foldTarget : idleTarget;
  cancelAnimationFrame(folding);
  folding = undefined;
  foldTarget = to;
  foldLabel(to === 0);
  const from = foldView.t;
  if (reducedMotion.matches) return setFold(to);

  const started = performance.now();
  const duration = FOLD_MS * Math.abs(to - from);
  const frame = (now) => {
    const progress = Math.min(1, (now - started) / duration);
    setFold(from + (to - from) * easeInOut(progress));
    folding = progress < 1 ? requestAnimationFrame(frame) : undefined;
    if (!folding) foldLabel(to === 0);
  };
  folding = requestAnimationFrame(frame);
});
for (const name of ["predict", "train"]) {
  element(`tab-${name}`).addEventListener("click", () => {
    for (const other of ["predict", "train"]) {
      element(`tab-${other}`).setAttribute("aria-selected", String(other === name));
      element(`panel-${other}`).hidden = other !== name;
    }
  });
}
element("previous").addEventListener("click", () => step(-1));
element("next").addEventListener("click", () => step(1));
element("play").addEventListener("click", () => {
  if (timer) {
    clearInterval(timer);
    timer = undefined;
    element("play").textContent = "Play";
    return;
  }
  element("play").textContent = "Pause";
  timer = setInterval(() => {
    if (current < piece.predictions.length - 1) return step(1);

    clearInterval(timer);
    timer = undefined;
    element("play").textContent = "Play";
  }, PLAY_INTERVAL_MS);
});
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.metaKey || event.ctrlKey || !piece) return;
  if (event.target.matches("input, select, [role=tab]")) return;
  if (event.key === "ArrowRight") step(1);
  if (event.key === "ArrowLeft") step(-1);
});

let CLASSES = [];
function previousChord(time) {
  const last = piece.chords.filter((chord) => chord.onset < time).at(-1);
  return last && triadKey(last.root, last.type);
}

const sonata = (name) => name.split("-").slice(0, -1).join("-");
const availableMovements = () =>
  Object.entries(data.training).filter(([name]) => sonata(name) !== sonata(piece.name));

function accuracy(model) {
  const hits = piece.predictions.filter((entry) => {
    const [root, type] = CLASSES[model.predict(previousChord(entry.time))].split(":");
    return sameChord({ root: Number(root), chord_type: type }, entry.target);
  });
  return hits.length / piece.predictions.length;
}

function updateTraining() {
  element("movements").max = String(availableMovements().length);
  element("movements-value").textContent = element("movements").value;
  element("prior-value").textContent = `${element("prior").value}%`;
}
element("movements").addEventListener("input", updateTraining);
element("prior").addEventListener("input", updateTraining);
element("train").addEventListener("click", () => {
  const movements = availableMovements()
    .slice(0, Number(element("movements").value))
    .map(([, chords]) => chords);
  const prior = Number(element("prior").value) / 100;
  trained = train(movements, prior, CLASSES);
  const table = element("training");
  table.replaceChildren();
  const head = table.insertRow();
  head.insertCell().textContent = "Tonnetz prior";
  Object.assign(head.insertCell(), {
    className: "value",
    textContent: `Accuracy on ${piece.name}`,
  });
  const addRow = (name, model) => {
    const row = table.insertRow();
    row.insertCell().textContent = name;
    const cell = row.insertCell();
    cell.className = "value";
    cell.textContent = `${(100 * accuracy(model)).toFixed(1)}%`;
  };
  addRow(`Yours: ${Math.round(100 * prior)}%, ${movements.length} movements`, trained);
  for (const value of [0, 0.25, 0.5, 0.75, 1]) {
    addRow(`${Math.round(100 * value)}%`, train(movements, value, CLASSES));
  }
  // Retraining with the same numbers would otherwise look like nothing happened.
  table.animate([{ opacity: 0.35 }, { opacity: 1 }], { duration: 180, easing: EASE_OUT });
  show();
});
element("model").addEventListener("change", show);
element("piece").addEventListener("change", (event) => choosePiece(event.target.value));

setView(flatView);
const response = await fetch("data/explorer.json");
if (!response.ok) {
  element("chord-label").textContent =
    "No data yet: run scripts/export_explorer.py first (see the README).";
  throw new Error(`data/explorer.json: ${response.status}`);
}
data = await response.json();
for (let root = 0; root < 12; root += 1)
  for (const kind of data.chord_types) CLASSES.push(triadKey(root, kind));
for (const name of Object.keys(data.pieces)) element("piece").add(new Option(name, name));
for (const name of Object.keys(Object.values(data.pieces)[0].predictions[0].models))
  element("model").add(new Option(name, name));
choosePiece(Object.keys(data.pieces)[0]);
