// The three drawings of the origam documentation, as Excalidraw elements.
//
// Two rules keep them readable on a phone, where a page is half as wide:
// a drawing is 700 px wide at most, and no text is smaller than 20 px.

const INK = "#1e1e1e";
const GREY = { line: "#868e96", text: "#495057", dot: "#9aa4b2", soft: "#ced4da", fill: "#e9ecef" };
const GREEN = { line: "#2a9d8f", text: "#0f766e", fill: "#c3efe6", band: "#96ddd0" };
const RED = { line: "#d1495b", text: "#b3364a" };
const HAND = 5; // Excalifont
const CODE = 8; // Comic Shanns

// ---- elements ------------------------------------------------------------

// a fixed seed per element: the hand-drawn strokes are the same at every run
let seed = 7;
const nextSeed = () => (seed = (seed * 48271) % 2147483647);

const element = (type, x, y, options) => ({
  type, x, y,
  strokeColor: INK, backgroundColor: "transparent", fillStyle: "solid",
  strokeWidth: 2, strokeStyle: "solid", roughness: 1, opacity: 100,
  seed: nextSeed(),
  ...options,
});

const text = (x, y, content, options = {}) =>
  element("text", x, y, { text: content, fontSize: 22, fontFamily: HAND, textAlign: "center", verticalAlign: "top", ...options });

const code = (x, y, content, options = {}) =>
  text(x, y, content, { fontFamily: CODE, fontSize: 20, strokeColor: GREEN.text, ...options });

const box = (x, y, width, height, options = {}) =>
  element("rectangle", x, y, { width, height, roundness: { type: 3 }, ...options });

const label = (content, options = {}) => ({ text: content, fontSize: 24, fontFamily: HAND, ...options });

// Excalidraw stores the points of a line relative to its first one
const path = (type, points, options) => {
  const [x, y] = points[0];
  return element(type, x, y, { width: 1, height: 1, points: points.map(([a, b]) => [a - x, b - y]), roundness: { type: 2 }, ...options });
};

const arrow = (points, options = {}) => path("arrow", points, { endArrowhead: "arrow", ...options });

const curve = (points, options = {}) => path("line", points, { strokeWidth: 4, roughness: 0.6, ...options });

const dot = ([x, y], options = {}) =>
  element("ellipse", x - 4.5, y - 4.5, { width: 9, height: 9, strokeColor: "transparent", backgroundColor: GREY.dot, strokeWidth: 1, roughness: 0, ...options });

// ---- from data to pixels -------------------------------------------------

// an axis system: data ranges on the left, pixel ranges on the right
const scale = ([x0, x1], [y0, y1], [left, right], [top, bottom]) => (points) =>
  points.map(([x, y]) => [
    left + ((x - x0) / (x1 - x0)) * (right - left),
    bottom - ((y - y0) / (y1 - y0)) * (bottom - top),
  ]);

// few points per curve: it stays easy to edit by hand in Excalidraw
const thin = (points, count) =>
  Array.from({ length: count }, (_, i) => points[Math.round((i * (points.length - 1)) / (count - 1))]);

// ---- 1. a GAM adds up one curve per feature --------------------------------

export function additive(data) {
  const drawing = [];
  const width = 145, gap = 40, top = 92, height = 118;
  const center = (i) => i * (width + gap) + width / 2;
  const cards = [
    ["base level", "intercept"],
    ["year", "s(0)"],
    ["age", "s(1)"],
    ["education", "f(2)"],
  ];

  cards.forEach(([name, term], i) => {
    const left = center(i) - width / 2;
    const groupIds = ["card" + i]; // a card and its curve move together
    const axes = [[left + 18, left + width - 18], [top + 20, top + height - 20]];
    drawing.push(box(left, top, width, height, { strokeColor: GREY.line, groupIds }));
    if (name === "base level") {
      drawing.push(curve([[axes[0][0], top + height / 2], [axes[0][1], top + height / 2]], { strokeColor: GREY.line, groupIds }));
    } else if (name === "year") {
      drawing.push(curve(thin(scale([2003, 2009], [-16, 16], ...axes)(data.year), 4), { strokeColor: GREEN.line, groupIds }));
    } else if (name === "age") {
      drawing.push(curve(thin(scale([18, 80], [-36, 9], ...axes)(data.age), 9), { strokeColor: GREEN.line, groupIds }));
    } else {
      for (const [x, y] of scale([-0.5, 4.5], [-26, 38], ...axes)(data.education)) {
        drawing.push(curve([[x - 9, y], [x + 8, y]], { strokeColor: GREEN.line, groupIds }));
      }
    }
    drawing.push(text(center(i), top + height + 10, name));
    drawing.push(code(center(i), top + height + 40, term, i ? {} : { strokeColor: GREY.text }));
    if (i) drawing.push(text(left - gap / 2, top + height / 2 - 20, "+", { fontSize: 32 }));
  });

  const middle = (center(0) + center(3)) / 2, sum = top + height + 138;
  cards.forEach((_, i) =>
    drawing.push(arrow([[center(i), top + height + 74], [middle + (i - 1.5) * 44, sum - 6]], { strokeColor: GREY.line })),
  );
  drawing.push(box(middle - 105, sum, 210, 54, { backgroundColor: GREY.fill, label: label("add them up") }));
  drawing.push(arrow([[middle, sum + 58], [middle, sum + 112]]));
  drawing.push(text(middle + 18, sum + 70, "inverse link", { textAlign: "left", fontSize: 20, strokeColor: GREY.text }));
  drawing.push(box(middle - 105, sum + 118, 210, 54, { backgroundColor: GREEN.fill, strokeColor: GREEN.line, label: label("prediction", { strokeColor: INK }) }));

  const age = center(2);
  drawing.push(text(age - 8, 0, "every piece reads on its own:\nwage peaks around 45", { fontSize: 20, strokeColor: RED.text }));
  drawing.push(arrow([[age + 34, 56], [age + 26, 82], [age + 4, top + 12]], { strokeColor: RED.line }));
  return drawing;
}

// ---- 2. what lam does ------------------------------------------------------

export function lam(data) {
  const drawing = [];
  const width = 212, gap = 32, top = 44, height = 168;
  const panels = [
    ["lam too small", "follows the noise", RED, data.lam_small, 30],
    ["lam just right", "follows the signal", GREEN, data.lam_right, 11],
    ["lam too large", "a straight line", RED, data.lam_large, 2],
  ];

  panels.forEach(([title, effect, color, fit, count], i) => {
    const left = i * (width + gap), middle = left + width / 2;
    const groupIds = ["panel" + i];
    const place = scale([0, 10], [-1.75, 1.85], [left + 14, left + width - 14], [top + 12, top + height - 12]);
    drawing.push(box(left, top, width, height, { strokeColor: GREY.soft, groupIds }));
    drawing.push(...place(data.lam_points).map((point) => dot(point, { groupIds })));
    drawing.push(curve(thin(place(fit), count), { strokeColor: color.line, roughness: 0.4, groupIds }));
    drawing.push(text(middle, 4, title, { fontSize: 24 }));
    drawing.push(text(middle, top + height + 10, effect, { strokeColor: color.text }));
  });

  const axis = top + height + 66;
  drawing.push(arrow([[10, axis], [690, axis]], { strokeColor: GREY.line }));
  drawing.push(code(0, axis + 12, "lam = 1e-4", { textAlign: "left", strokeColor: GREY.text }));
  drawing.push(code(350, axis + 12, "gridsearch() finds it"));
  drawing.push(code(700, axis + 12, "lam = 1e6", { textAlign: "right", strokeColor: GREY.text }));
  return drawing;
}

// ---- 3. confidence interval or prediction interval -------------------------

export function intervals(data) {
  const drawing = [];
  const heights = [...data.prediction_low, ...data.prediction_high].map(([, y]) => y);
  const place = scale([0, 10], [Math.min(...heights), Math.max(...heights)], [6, 694], [44, 330]);
  const band = (name, options) => {
    const low = thin(place(data[name + "_low"]), 40), high = thin(place(data[name + "_high"]), 40);
    return curve([...low, ...high.reverse(), low[0]], { strokeWidth: 1, roughness: 0, roundness: null, ...options });
  };
  drawing.push(band("prediction", { strokeColor: "#adb5bd", backgroundColor: GREY.fill }));
  drawing.push(band("confidence", { strokeColor: GREEN.line, backgroundColor: GREEN.band }));
  drawing.push(...place(data.band_points).map((point) => dot(point, { backgroundColor: GREY.line, groupIds: ["points"] })));
  drawing.push(curve(thin(place(data.band_mean), 12), { strokeColor: GREEN.text }));

  drawing.push(code(700, 0, "prediction_intervals()", { textAlign: "right", fontSize: 22, strokeColor: GREY.text }));
  drawing.push(text(700, 30, "where will the next point fall?", { textAlign: "right" }));
  const [px, py] = thin(place(data.prediction_high), 101)[72];
  drawing.push(arrow([[px + 46, 64], [px + 34, (64 + py) / 2 + 6], [px + 4, py + 14]], { strokeColor: GREY.text }));

  drawing.push(code(0, 326, "confidence_intervals()", { textAlign: "left", fontSize: 22 }));
  drawing.push(text(0, 356, "where is the curve?", { textAlign: "left" }));
  const [cx, cy] = thin(place(data.confidence_low), 101)[24];
  drawing.push(arrow([[cx - 36, 318], [cx - 24, (318 + cy) / 2], [cx, cy - 4]], { strokeColor: GREEN.text }));
  return drawing;
}
