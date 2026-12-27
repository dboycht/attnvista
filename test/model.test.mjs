import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {
  BOS, EOS, CONFIG, attentionRow, createModel, createSession, distribution, dot,
  forward, generate, positionalVector, rotate, sample, softmax
} from '../src/model.mjs';

const {chars, output, metadata} = JSON.parse(await readFile(new URL('../src/readout.json', import.meta.url)));
const model = createModel(chars, output);
const near = (actual, expected, epsilon = 1e-12) => assert.ok(Math.abs(actual - expected) <= epsilon, `${actual} != ${expected}`);
const ids = (input) => [BOS, ...model.tokens.encode(input)];

const language = 'The sky is';

test('character vocabulary and UTF-8 fallback round-trip arbitrary mixed input', () => {
  const text = 'Sky\u5929\u7a7a \ud83c\udf0c\n\u03c0';
  const encoded = model.tokens.encode(text);
  assert.equal(model.tokens.decode([BOS, ...encoded, EOS]), text);
  assert.equal(model.tokens.encode('\ud83c\udf0c').length, 4);
  assert.equal(model.tokens.label(model.tokens.encode(' ')[0]), '\u2423');
});

test('stable softmax normalizes large scores and honors negative infinity', () => {
  const weights = softmax([1000, 1001, -Infinity]);
  near(weights[0], 1 / (1 + Math.E));
  near(weights[1], Math.E / (1 + Math.E));
  assert.equal(weights[2], 0);
  assert.deepEqual(softmax([-Infinity, -Infinity]), [0, 0]);
});

test('scaled dot product, causal mask and weighted V agree with a hand-computed example', () => {
  const result = attentionRow([Math.SQRT2, 0], [[0, 0], [1, 0], [50, 50]], [[0, 2], [4, 0], [100, 100]], 1);
  assert.deepEqual(result.scores, [0, 1, -Infinity]);
  near(result.weights.reduce((sum, value) => sum + value, 0), 1);
  assert.equal(result.weights[2], 0);
  near(result.output[0], 4 * Math.E / (1 + Math.E));
  near(result.output[1], 2 / (1 + Math.E));
});

test('future input cannot change earlier computations across layers and heads', () => {
  const prefix = ids('The');
  const longer = ids('The sky');
  const a = forward(model, prefix);
  const b = forward(model, longer);
  for (const [index, layer] of a.layers.entries()) {
    assert.deepEqual(layer.rows, b.layers[index].rows.slice(0, prefix.length));
    for (const [position, row] of layer.rows.entries()) {
      assert.equal(row.attention.length, CONFIG.heads);
      row.attention.forEach((head) => {
        assert.equal(head.weights.length, position + 1);
        near(head.weights.reduce((sum, value) => sum + value, 0), 1);
      });
    }
  }
});

test('RoPE preserves norms and relative dot products, and absolute mode adds sinusoidal input', () => {
  const a = [1, 2, 3, 4];
  const b = [4, 3, 2, 1];
  near(dot(rotate(a, 9), rotate(a, 9)), dot(a, a));
  near(dot(rotate(a, 9), rotate(b, 6)), dot(rotate(a, 3), b));
  const absolute = forward(model, ids('x'), {position: 'absolute'}).embeddings[1];
  assert.deepEqual(absolute.input, absolute.token.map((n, i) => n + positionalVector(1)[i]));
  const none = forward(model, ids('x'), {position: 'none'}).layers[0].rows[1];
  assert.deepEqual(none.q, none.queries);
  assert.deepEqual(none.k, none.keys);
});

test('trained readout projects final normalized state and supplies stable finite logits', () => {
  const result = forward(model, ids(language));
  assert.equal(result.logits.length, model.tokens.size);
  assert.ok(result.logits.every(Number.isFinite));
  assert.equal(result.features.at(-1), 1);
  near(result.features.slice(0,-1).reduce((sum, n) => sum + n, 0), 0);
  for (const id of [0,1,5,model.tokens.size-1]) near(result.logits[id], dot(model.output[id], result.features));
  assert.ok(metadata.finalLoss < metadata.initialLoss / 2);
});

test('sampling applies temperature, top-k, top-p, BOS exclusion and seeded intervals', () => {
  const logits = [100, 0, 3, 2, 1];
  const greedy = distribution(logits, {strategy:'greedy'});
  assert.equal(sample(greedy, 0.999).id, 2);
  const dist = distribution(logits, {temperature:1, topK:3, topP:0.75});
  assert.deepEqual(dist.filter((entry) => entry.probability > 0).map((entry) => entry.id), [2,3]);
  near(dist[0].probability, Math.E / (1 + Math.E));
  assert.equal(sample(dist, 0).id, 2);
  assert.equal(sample(dist, 0.99).id, 3);
  assert.ok(distribution(logits, {temperature:0.5})[0].probability > distribution(logits, {temperature:2})[0].probability);
  assert.ok(dist.every((entry) => entry.id !== BOS));
});

test('KV reuse equals full recomputation for all position encodings and both FFN modes', () => {
  for (const position of ['rope','absolute','none']) for (const mode of ['dense','moe']) {
    const options = {position, mode, maxNew:5, seed:123, topK:9};
    const cached = generate(model, language, {...options, cache:true});
    const full = generate(model, language, {...options, cache:false});
    assert.equal(cached.length, full.length);
    assert.ok(cached.length >= 2);
    for (const [index, step] of cached.entries()) {
      assert.deepEqual(step.trace, full[index].trace);
      assert.deepEqual(step.choice, full[index].choice);
      assert.equal(step.queries, index === 0 ? ids(language).length : 1);
      assert.ok(step.pairs <= full[index].pairs);
    }
  }
});

test('MoE selects the two highest router scores and combines actual expert outputs', () => {
  const {ffn} = forward(model, ids(language), {mode:'moe'}).layers[1].rows.at(-1);
  assert.equal(ffn.routerLogits.length, CONFIG.experts);
  assert.equal(ffn.runs.length, 2);
  assert.deepEqual(ffn.runs.map(({expert}) => expert), [0,1,2].sort((a,b) => ffn.routerLogits[b] - ffn.routerLogits[a]).slice(0,2));
  near(ffn.runs.reduce((sum, entry) => sum + entry.weight, 0), 1);
  for (const [i, value] of ffn.output.entries()) near(value, ffn.runs.reduce((sum, run) => sum + run.weight * run.output[i], 0));
});

test('generation is repeatable, consumes predictions, and stops at EOS or the configured limit', () => {
  const options = {seed:42, topK:12, cache:true, temperature:0.8, topP:0.92, maxNew:12};
  const steps = generate(model, language, options);
  assert.deepEqual(steps, generate(model, language, options));
  assert.ok(steps.length > 1 && steps.length <= options.maxNew);
  for (let i = 1; i < steps.length; i++) assert.equal(steps[i].trace.ids.at(-1), steps[i-1].choice.id);
  const eos = generate({...model, output:model.output.map((weights,id) => id === EOS ? weights.map((_,i) => i === CONFIG.width ? 100 : 0) : weights)}, '', {strategy:'greedy'});
  assert.equal(eos.length,1);
  assert.equal(eos[0].choice.id,EOS);
});

test('token and context boundaries admit an empty prompt and reject oversized input', () => {
  assert.deepEqual(generate(model, '', {maxNew:1})[0].trace.ids, [BOS]);
  const atLimit = generate(model, 'a'.repeat(CONFIG.context - 2), {maxNew:16});
  assert.ok(atLimit.length <= 2);
  assert.throws(() => generate(model, 'a'.repeat(CONFIG.context - 1)), RangeError);
  const session = createSession(model);
  assert.throws(() => session.append(-1), RangeError);
  assert.throws(() => forward(model, []), RangeError);
});

test('head ablation zeros an output contribution and changes downstream logits', () => {
  const prefix = ids(language);
  const active = forward(model, prefix);
  const options = {ablation:{layer:0,head:1}};
  const silenced = forward(model, prefix, options);
  const before = active.layers[0].rows.at(-1);
  const after = silenced.layers[0].rows.at(-1);
  assert.deepEqual(after.attention, before.attention);
  assert.notDeepEqual(after.attentionOutput, before.attentionOutput);
  const headSize = CONFIG.width / CONFIG.heads;
  const joined = before.attention.flatMap((head, i) => i === 1 ? Array(headSize).fill(0) : head.output);
  assert.deepEqual(after.attentionOutput, model.blocks[0].output.map((weights) => dot(weights, joined)));
  assert.notDeepEqual(silenced.logits, active.logits);
  assert.deepEqual(generate(model, language, {...options, cache:true}).map(({trace}) => trace.logits),
    generate(model, language, {...options, cache:false}).map(({trace}) => trace.logits));
});
