// Tonnetz explorer: the pitch-class Tonnetz and its dual on a torus, a piece's
// chords with the models' predictions and explanations, and a small
// chord-transition model trained in the browser.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import {
  TRIAD_OF, lattice, plrNeighbours, train, triadCentroid, triadKey, triadPitches,
} from "./music.js";

const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
// Lattice steps: +4 semitones moves one way round the torus (3 positions),
// +3 the other way (4 positions), and a fifth (+7) moves diagonally.
const EDGES = [
  { name: "fifth", color: 0xe76624, step: 7, delta: [1, -1] },
  { name: "major third", color: 0x00a888, step: 4, delta: [1, 0] },
  { name: "minor third", color: 0x9887ef, step: 3, delta: [0, -1] },
];
const SUPPORT = new THREE.Color(0x338ced);
const AGAINST = new THREE.Color(0xeb6263);
const NEUTRAL = new THREE.Color(0x383838);
const RING = 3;
const TUBE = 1.25;
const PLAY_INTERVAL_MS = 700;

const scene = new THREE.Scene();
const container = document.getElementById("scene");
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
camera.position.set(0, -9, 6);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setClearColor(0x191919);
const labels = new CSS2DRenderer();
labels.domElement.style.position = "absolute";
labels.domElement.style.top = "0";
labels.domElement.style.pointerEvents = "none";
container.append(renderer.domElement, labels.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.AmbientLight(0xffffff, 1.2), new THREE.DirectionalLight(0xffffff, 1.5));

function torusPoint([a, b], lift = 0) {
  const u = (2 * Math.PI * a) / 3;
  const v = (2 * Math.PI * b) / 4;
  const radius = RING + (TUBE + lift) * Math.cos(v);
  return new THREE.Vector3(radius * Math.cos(u), radius * Math.sin(u), (TUBE + lift) * Math.sin(v));
}

// The torus wraps every 3 steps one way and 4 the other: pick the nearest copy.
function nearest(start, end) {
  let best = end;
  for (const da of [-3, 0, 3]) {
    for (const db of [-4, 0, 4]) {
      const candidate = [end[0] + da, end[1] + db];
      const distance = Math.hypot(candidate[0] - start[0], candidate[1] - start[1]);
      if (distance < Math.hypot(best[0] - start[0], best[1] - start[1])) best = candidate;
    }
  }
  return best;
}

function surfaceCurve(start, end, lift, color, opacity) {
  const points = [];
  for (let index = 0; index <= 24; index += 1) {
    const t = index / 24;
    points.push(torusPoint([start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])], lift));
  }
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), material);
}

function label(text, className) {
  const element = document.createElement("div");
  element.className = className;
  element.textContent = text;
  return new CSS2DObject(element);
}

scene.add(new THREE.Mesh(
  new THREE.TorusGeometry(RING, TUBE, 32, 96),
  new THREE.MeshStandardMaterial({ color: 0x2a2a2a, transparent: true, opacity: 0.35, depthWrite: false }),
));

const noteGroup = new THREE.Group();
const notes = [];
for (let pitch = 0; pitch < 12; pitch += 1) {
  const start = lattice(pitch);
  for (const edge of EDGES) {
    noteGroup.add(surfaceCurve(start, [start[0] + edge.delta[0], start[1] + edge.delta[1]], 0.02, edge.color, 0.9));
  }
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.14, 24, 16), new THREE.MeshStandardMaterial({ color: NEUTRAL }));
  sphere.position.copy(torusPoint(start, 0.05));
  sphere.userData = { pitches: [pitch], root: pitch };
  sphere.add(label(NAMES[pitch], "label"));
  noteGroup.add(sphere);
  notes.push(sphere);
}
scene.add(noteGroup);

const triadGroup = new THREE.Group();
const triads = new Map();
for (let root = 0; root < 12; root += 1) {
  for (const kind of ["M", "m"]) {
    const centroid = triadCentroid(root, kind);
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 12), new THREE.MeshStandardMaterial({ color: 0x777777 }));
    sphere.position.copy(torusPoint(centroid, 0.12));
    sphere.userData = { pitches: triadPitches(root, kind), root };
    sphere.add(label(kind === "M" ? NAMES[root] : NAMES[root].toLowerCase(), "label triad-label"));
    triadGroup.add(sphere);
    triads.set(triadKey(root, kind), sphere);
    if (kind === "M") {
      for (const neighbour of plrNeighbours(root, kind)) {
        const [otherRoot, otherKind] = neighbour.split(":");
        const end = nearest(centroid, triadCentroid(Number(otherRoot), otherKind));
        triadGroup.add(surfaceCurve(centroid, end, 0.12, 0x9a9a9a, 0.5));
      }
    }
  }
}
scene.add(triadGroup);

let audio;
function play(pitches, root) {
  audio ??= new AudioContext();
  const now = audio.currentTime;
  const midi = [48 + root, ...pitches.map((pitch) => 60 + pitch)];
  for (const note of midi) {
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.type = "triangle";
    oscillator.frequency.value = 440 * 2 ** ((note - 69) / 12);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.12, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.6);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.65);
  }
}

const raycaster = new THREE.Raycaster();
renderer.domElement.addEventListener("click", (event) => {
  const bounds = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2(
    ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
    -((event.clientY - bounds.top) / bounds.height) * 2 + 1,
  );
  raycaster.setFromCamera(pointer, camera);
  const targets = [...(noteGroup.visible ? notes : []), ...(triadGroup.visible ? triads.values() : [])];
  const [hit] = raycaster.intersectObjects(targets);
  if (hit) play(hit.object.userData.pitches, hit.object.userData.root);
});

function resize() {
  const { clientWidth, clientHeight } = container;
  renderer.setSize(clientWidth, clientHeight);
  labels.setSize(clientWidth, clientHeight);
  camera.aspect = clientWidth / clientHeight;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  labels.render(scene, camera);
});

const element = (id) => document.getElementById(id);
element("show-notes").addEventListener("change", (event) => { noteGroup.visible = event.target.checked; });
element("show-triads").addEventListener("change", (event) => { triadGroup.visible = event.target.checked; });

const data = await (await fetch("data/explorer.json")).json();
const CLASSES = [];
for (let root = 0; root < 12; root += 1) for (const kind of data.chord_types) CLASSES.push(triadKey(root, kind));

function chordName({ root, chord_type: type }) {
  return `${NAMES[root]} ${type}`;
}

function sameChord(first, second) {
  return first.root === second.root && first.chord_type === second.chord_type;
}

let piece;
let trained;

function previousChord(time) {
  const earlier = piece.chords.filter((chord) => chord.onset < time);
  const last = earlier.at(-1);
  return last && triadKey(last.root, last.type);
}

function showPrediction() {
  const index = Number(element("position").value);
  const example = piece.predictions[index];
  const target = example.target;
  const chord = piece.chords.find((candidate) => candidate.onset === example.time);
  element("chord").textContent = `Next chord ${index + 1} of ${piece.predictions.length}: ${chordName(target)}`
    + (chord ? ` (${chord.label})` : "");

  const rows = Object.entries(example.models).map(([name, result]) => {
    const guesses = result.top.map((guess) => {
      const css = sameChord(guess, target) ? "hit" : "miss";
      return `<span class="${css}">${chordName(guess)}</span> ${Math.round(100 * guess.probability)}%`;
    });
    return `<tr><td>${name}</td><td>${guesses.join(", ")}</td></tr>`;
  });
  if (trained) {
    const guess = trained.predict(previousChord(example.time));
    const [root, type] = CLASSES[guess].split(":");
    const css = sameChord({ root: Number(root), chord_type: type }, target) ? "hit" : "miss";
    rows.push(`<tr><td>trained here</td><td><span class="${css}">${NAMES[root]} ${type}</span></td></tr>`);
  }
  element("predictions").innerHTML = rows.join("");

  const attributions = example.models[element("model").value].attributions;
  const totals = Array.from({ length: 12 }, (_, pitch) => attributions.reduce((sum, step) => sum + step[pitch], 0));
  const scale = Math.max(...totals.map(Math.abs)) || 1;
  totals.forEach((value, pitch) => {
    const pole = value >= 0 ? SUPPORT : AGAINST;
    notes[pitch].material.color.copy(NEUTRAL).lerp(pole, Math.abs(value) / scale);
  });

  const kind = TRIAD_OF[target.chord_type];
  const current = kind && triadKey(target.root, kind);
  const neighbours = new Set(kind ? plrNeighbours(target.root, kind) : []);
  for (const [key, sphere] of triads) {
    const highlight = key === current ? 2.4 : neighbours.has(key) ? 1.6 : 1;
    sphere.scale.setScalar(highlight);
    sphere.material.color.set(key === current ? 0xffffff : neighbours.has(key) ? 0xbbbbbb : 0x777777);
  }
  return chord;
}

function step(offset) {
  const slider = element("position");
  slider.value = String(Math.min(Number(slider.max), Math.max(0, Number(slider.value) + offset)));
  const chord = showPrediction();
  if (chord) play(chord.pitches, chord.root);
}

function choosePiece(name) {
  piece = data.pieces[name];
  piece.name = name;
  element("position").max = String(piece.predictions.length - 1);
  element("position").value = "0";
  showPrediction();
}

for (const name of Object.keys(data.pieces)) element("piece").add(new Option(name, name));
for (const name of Object.keys(Object.values(data.pieces)[0].predictions[0].models)) element("model").add(new Option(name, name));
element("piece").addEventListener("change", (event) => choosePiece(event.target.value));
element("model").addEventListener("change", showPrediction);
element("position").addEventListener("input", showPrediction);
element("previous").addEventListener("click", () => step(-1));
element("next").addEventListener("click", () => step(1));
let timer;
element("play").addEventListener("click", () => {
  if (timer) {
    clearInterval(timer);
    timer = undefined;
    element("play").textContent = "Play";
    return;
  }
  element("play").textContent = "Pause";
  timer = setInterval(() => step(1), PLAY_INTERVAL_MS);
});

function accuracy(model) {
  const hits = piece.predictions.filter((example) => {
    const [root, type] = CLASSES[model.predict(previousChord(example.time))].split(":");
    return sameChord({ root: Number(root), chord_type: type }, example.target);
  });
  return hits.length / piece.predictions.length;
}

const sonata = (name) => name.split("-").slice(0, -1).join("-");
function availableMovements() {
  return Object.entries(data.training).filter(([name]) => sonata(name) !== sonata(piece.name));
}
function updateLabels() {
  element("movements").max = String(availableMovements().length);
  element("movements-value").textContent = element("movements").value;
  element("prior-value").textContent = `${element("prior").value}%`;
}
element("movements").addEventListener("input", updateLabels);
element("prior").addEventListener("input", updateLabels);
element("train").addEventListener("click", () => {
  const movements = availableMovements().slice(0, Number(element("movements").value)).map(([, chords]) => chords);
  const prior = Number(element("prior").value) / 100;
  trained = train(movements, prior, CLASSES);
  const sweep = [0, 0.25, 0.5, 0.75, 1].map((value) => `${Math.round(100 * value)}%: ${(100 * accuracy(train(movements, value, CLASSES))).toFixed(1)}%`);
  element("training").textContent = `Trained on ${movements.length} movements. Accuracy on ${piece.name}: `
    + `${(100 * accuracy(trained)).toFixed(1)}%. By Tonnetz prior: ${sweep.join(", ")}.`;
  showPrediction();
});

choosePiece(Object.keys(data.pieces)[0]);
updateLabels();
