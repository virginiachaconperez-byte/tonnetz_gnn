// Run with: node --test explorer/music.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import { plrNeighbours, tonnetzSmoothed, train, triadKey } from "./music.js";

const CLASSES = [];
for (let root = 0; root < 12; root += 1)
  for (const kind of ["M", "m", "Mm7"]) CLASSES.push(triadKey(root, kind));

test("C major and A minor have the expected P, R and L neighbours", () => {
  assert.deepEqual(plrNeighbours(0, "M").sort(), ["0:m", "4:m", "9:m"]);
  assert.deepEqual(plrNeighbours(9, "m").sort(), ["0:M", "5:M", "9:M"]);
});

test("the Tonnetz prior keeps total probability and moves it to neighbours", () => {
  const onlyC = CLASSES.map((key) => (key === "0:M" ? 1 : 0));
  const smoothed = tonnetzSmoothed(onlyC, CLASSES);
  assert.ok(Math.abs(smoothed.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
  for (const key of ["0:M", "0:m", "4:m", "9:m"])
    assert.equal(smoothed[CLASSES.indexOf(key)], 0.25);
});

test("the transition model predicts the commonest next chord", () => {
  const movement = [
    [0, "M"],
    [7, "Mm7"],
    [0, "M"],
    [7, "Mm7"],
    [0, "M"],
    [5, "M"],
  ];
  const model = train([movement], 0, CLASSES);
  assert.equal(CLASSES[model.predict("0:M")], "7:Mm7");
  assert.equal(CLASSES[model.predict("7:Mm7")], "0:M");
});
