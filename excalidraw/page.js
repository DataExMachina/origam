// Runs in the browser: turns a scene into the SVG file that Excalidraw exports.
import { createElement } from "react";
import { createRoot } from "react-dom/client";
import * as Excalidraw from "@excalidraw/excalidraw";
import * as scenes from "./scenes.js";

let editor;
createRoot(document.getElementById("app")).render(
  createElement(Excalidraw.Excalidraw, { excalidrawAPI: (api) => { editor = api; } }),
);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Excalidraw loads a font when a text uses it, and measures the texts with it
async function loadFonts() {
  while (!editor) await sleep(50);
  const letters = "abcdefghijklmnopqrstuvwxyz 0123456789 ()=+-.,:?_";
  editor.updateScene({
    elements: Excalidraw.convertToExcalidrawElements(
      [5, 8].map((fontFamily, i) => ({ type: "text", x: 0, y: 40 * i, text: letters, fontFamily, fontSize: 20 })),
    ),
  });
  for (const font of ["Excalifont", "Comic Shanns"]) {
    while (!(await document.fonts.load(`20px "${font}"`, letters)).length) await sleep(50);
  }
}

// Excalidraw draws the ids, the versions and the dates of the elements at
// random: fix them, and two runs give the same file
function settle(name, elements) {
  const ids = new Map(elements.map((element, i) => [element.id, `${name}-${i}`]));
  const renamed = JSON.parse(JSON.stringify(elements), (_, value) => ids.get(value) ?? value);
  return renamed.map((element, i) => ({
    ...element,
    seed: element.type === "text" ? i + 1 : element.seed,
    versionNonce: i + 1,
    updated: 1,
  }));
}

window.draw = async (name, curves) => {
  await loadFonts();
  const elements = settle(name, Excalidraw.convertToExcalidrawElements(scenes[name](curves)));
  const svg = await Excalidraw.exportToSvg({
    elements,
    files: null,
    exportPadding: 8,
    // exportEmbedScene is what makes the file editable again
    appState: { viewBackgroundColor: "#ffffff", exportBackground: true, exportEmbedScene: true },
  });
  const file = svg.outerHTML + "\n";
  const reopened = await Excalidraw.loadFromBlob(new Blob([file], { type: "image/svg+xml" }), null, null);
  return { file, elements: elements.length, reopened: reopened.elements.length };
};
