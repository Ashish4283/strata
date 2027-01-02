// Runs LawSap's own library search for each question: once alone ("old") and once with Strata's
// meaning ranking ("new"), exactly as /api/library/search does. Usage:
//   node lawsap_search.mjs <path to lawsap server/library.js> <in.json> <out.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [lib_path, inp, out] = process.argv.slice(2);
const lib = await import(pathToFileURL(lib_path).href);
const items = JSON.parse(readFileSync(inp, 'utf8'));
const ids = (r) => r.results.map((x) => x.id);
writeFileSync(out, JSON.stringify(items.map(({ q, meaning }) => {
  const n = lib.search(q, { limit: 25, meaning });
  return { old: ids(lib.search(q, { limit: 25 })), new: ids(n).slice(0, 10).concat((n.related || []).map((x) => x.id)) };
})));
