// Music logic shared by the explorer and its tests: triads on the dual
// Tonnetz and a chord-transition model with an optional Tonnetz prior.
export const PLR = { P: 0, R: 9, L: 4 }; // minor root minus major root
export const TRIAD_OF = { M: "M", Mm7: "M", MM7: "M", m: "m", mm7: "m", mM7: "m" };

export function lattice(pitch) {
  return [pitch % 3, pitch % 4];
}

export function triadKey(root, kind) {
  return `${root}:${kind}`;
}

export function triadCentroid(root, kind) {
  const [a, b] = lattice(root);
  return kind === "M" ? [a + 2 / 3, b - 1 / 3] : [a + 1 / 3, b - 2 / 3];
}

export function triadPitches(root, kind) {
  return [root, (root + (kind === "M" ? 4 : 3)) % 12, (root + 7) % 12];
}

export function plrNeighbours(root, kind) {
  return Object.values(PLR).map((offset) =>
    kind === "M"
      ? triadKey((root + offset) % 12, "m")
      : triadKey((root - offset + 12) % 12, "M"),
  );
}

// Spread each chord's probability over itself and its three PLR neighbours.
export function tonnetzSmoothed(probabilities, classes) {
  const smoothed = new Array(classes.length).fill(0);
  classes.forEach((key, index) => {
    const [root, type] = key.split(":");
    const kind = TRIAD_OF[type];
    if (!kind) {
      smoothed[index] += probabilities[index];
      return;
    }
    const targets = [
      index,
      ...plrNeighbours(Number(root), kind).map((neighbour) => classes.indexOf(neighbour)),
    ];
    for (const target of targets) smoothed[target] += probabilities[index] / targets.length;
  });
  return smoothed;
}

export function train(movements, prior, classes) {
  const counts = new Map();
  const overall = new Array(classes.length).fill(0);
  for (const chords of movements) {
    const sequence = chords
      .map(([root, type]) => classes.indexOf(triadKey(root, type)))
      .filter((value, index, all) => value >= 0 && value !== all[index - 1]);
    sequence.forEach((value, index) => {
      overall[value] += 1;
      if (index === 0) return;

      const row = counts.get(sequence[index - 1]) ?? new Array(classes.length).fill(0);
      row[value] += 1;
      counts.set(sequence[index - 1], row);
    });
  }
  return {
    predict(previous) {
      const row = counts.get(classes.indexOf(previous)) ?? overall;
      const total = row.reduce((sum, value) => sum + value, 0) || 1;
      const plain = row.map((value) => value / total);
      const smooth = tonnetzSmoothed(plain, classes);
      const blended = plain.map((value, index) => (1 - prior) * value + prior * smooth[index]);
      return blended.indexOf(Math.max(...blended));
    },
  };
}
