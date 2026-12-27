import {readFile, writeFile} from 'node:fs/promises';
import {BOS, EOS, createModel, createSession, dot, random, softmax, vocabulary} from '../src/model.mjs';

const corpus = JSON.parse(await readFile(new URL('../src/corpus.json', import.meta.url)));
const chars = vocabulary(corpus);
const model = createModel(chars);
const next = random(919);
const examples = corpus.flatMap((line) => {
  const session = createSession(model);
  const ids = [BOS, ...model.tokens.encode(line), EOS];
  return ids.slice(0, -1).map((id, i) => [session.append(id).features, ids[i + 1]]);
});
const loss = () => examples.reduce((sum, [features, target]) =>
  sum - Math.log(softmax(model.output.map((row) => dot(row, features)))[target]), 0) / examples.length;
const initialLoss = loss();
const epochs = 75;
for (let epoch = 0; epoch < epochs; epoch++) {
  for (let i = examples.length - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [examples[i], examples[j]] = [examples[j], examples[i]];
  }
  const rate = 0.045 / (1 + epoch * 0.035);
  for (const [features, target] of examples) {
    const probabilities = softmax(model.output.map((row) => dot(row, features)));
    for (const [id, row] of model.output.entries()) {
      const gradient = rate * (Number(id === target) - probabilities[id]);
      for (let j = 0; j < row.length; j++) row[j] += gradient * features[j];
    }
  }
}
const metadata = {sentences: corpus.length, examples: examples.length, epochs,
  initialLoss: Number(initialLoss.toFixed(6)), finalLoss: Number(loss().toFixed(6))};
const output = model.output.map((row) => row.map((value) => Number(value.toFixed(7))));
await writeFile(new URL('../src/readout.json', import.meta.url), JSON.stringify({chars, metadata, output}) + '\n');
console.log(metadata);
