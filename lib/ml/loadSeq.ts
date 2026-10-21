// Browser loader for public/ml/seq-stories.txt: 48 KB of original mini-stories made by the TinyGPT
// corpus grammar (scripts/ml/make-corpus.mjs, seed 11):
//   node --input-type=module -e 'import {makeCorpus} from "./scripts/ml/make-corpus.mjs";
//     import fs from "node:fs"; fs.writeFileSync("public/ml/seq-stories.txt", makeCorpus({seed: 11, kb: 48}));'
// Used by the n-gram and seq2seq visuals. One cached promise per page.
import { ML_URL } from "./loadGpt";

let stories: Promise<string> | null = null;

export function loadStories(): Promise<string> {
  stories ??= fetch(`${ML_URL}/seq-stories.txt`).then((r) => {
    if (!r.ok) throw new Error(`seq-stories.txt: ${r.status}`);
    return r.text();
  });
  return stories;
}
