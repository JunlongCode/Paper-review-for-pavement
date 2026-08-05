import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import test from "node:test";

const projectRoot = new URL("../", import.meta.url);

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the interactive pavement review", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>Pavement \/ AI/i);
  assert.match(html, /Reading the road/i);
  assert.match(html, /Search 691 resources/i);
  assert.match(html, /id="map"/i);
  assert.match(html, /id="evidence"/i);
  assert.match(html, /id="library"/i);
  assert.match(html, /id="about"/i);
  assert.match(html, /\/figures\/distress-types\.png/i);
  assert.doesNotMatch(html, /Building your site|Your site is taking shape/i);
});

test("keeps the research data and figure assets wired to the app", async () => {
  const [page, layout, resourcesJson, figureFiles] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/resources.json", import.meta.url), "utf8"),
    readdir(new URL("../public/figures/", import.meta.url)),
  ]);

  const resources = JSON.parse(resourcesJson);
  assert.equal(resources.length, 691);
  assert.equal(new Set(resources.map((resource) => resource.id)).size, 691);
  assert.ok(
    resources.every(
      (resource) =>
        typeof resource.title === "string" &&
        typeof resource.section === "string" &&
        typeof resource.category === "string" &&
        Array.isArray(resource.links),
    ),
  );

  const requiredFigures = [
    "architecture-heatmap.png",
    "distress-types.png",
    "learning-paradigms.png",
    "publication-trend.png",
    "review-workflow.png",
    "sensing-modalities.png",
  ];
  for (const figure of requiredFigures) {
    assert.ok(figureFiles.includes(figure), `Missing figure: ${figure}`);
  }

  assert.match(page, /import resourceData from "\.\/resources\.json"/);
  assert.match(page, /const \[language, setLanguage\]/);
  assert.match(page, /const filteredResources = useMemo/);
  assert.match(layout, /title:\s*"Pavement \/ AI/);

  await access(
    new URL(
      "../public/deep-learning-pavement-distress-survey.pdf",
      import.meta.url,
    ),
  );
  await access(new URL("package.json", projectRoot));
});
