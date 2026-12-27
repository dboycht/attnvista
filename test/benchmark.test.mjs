import assert from 'node:assert/strict';
import test from 'node:test';
import {BOS, EOS, createModel, forward, vocabulary} from '../src/model.mjs';
import {BENCHMARK_LIMITS, benchmarkSteps, planBenchmark, quantile, restoreModel, snapshotModel, stepCost} from '../src/benchmark.mjs';

function fixedModel(token) {
  const model = createModel(vocabulary(['Campus lab.']));
  const chosen = token === 'eos' ? EOS : model.tokens.encode(token)[0];
  model.output.forEach((row,id) => { row.fill(0); row[row.length-1] = id === chosen ? 4 : 0; });
  return model;
}
const config = {text:'Campus lab.',prefix:4,generated:4,repeats:3,settings:{strategy:'greedy',seed:21}};

function measure(model, settings) {
  let ticks = 0;
  const stream = benchmarkSteps(model,settings,() => ++ticks/4);
  for (;;) {
    const event = stream.next();
    if (event.done) return event.value;
  }
}

test('benchmark planning produces a deterministic truncated prefix and causal replay sequence', () => {
  const model = fixedModel('a');
  const plan = planBenchmark(model,config);
  assert.deepEqual(plan,planBenchmark(model,config));
  assert.deepEqual(plan.prefixIds,[BOS,...model.tokens.encode('Camp')]);
  assert.equal(plan.prefixText,'Camp');
  assert.deepEqual(plan.points.map(({phase}) => phase),['prefill','decode','decode','decode']);
  const predicted = model.tokens.encode('a')[0];
  assert.deepEqual(plan.points.map(({input}) => input),[null,predicted,predicted,predicted]);
  assert.deepEqual(plan.points.map(({length}) => length),[5,6,7,8]);
  assert.equal(plan.generatedText,'aaaa');
});

test('counting uses triangular recomputation, one-token cache decode, and theoretical Float64 bytes', () => {
  assert.deepEqual(stepCost(4,false),{cachedPositions:4,fullPositions:4,cachedDots:60,fullDots:60,kvBytes:3072});
  assert.deepEqual(stepCost(4,true),{cachedPositions:1,fullPositions:4,cachedDots:24,fullDots:60,kvBytes:3072});
  assert.equal(quantile([9,2,6,1],.5),4);
  assert.equal(quantile([9,2,6,1],.25),1.75);
  assert.equal(quantile([],.5),null);
});

test('timing excludes warmups and compares exact logits for the same prefix on both paths', () => {
  const result = measure(fixedModel('a'),config);
  assert.equal(result.warmups,BENCHMARK_LIMITS.warmups);
  assert.equal(result.maxDelta,0);
  assert.deepEqual(result.cached.prefill.samples,[.25,.25,.25]);
  assert.deepEqual(result.full.decode.samples,[.75,.75,.75]);
  assert.equal(result.cached.tokensPerSecond,4000);
  assert.ok(result.points.every((point) => point.maxDelta === 0 && point.full.samples.length === config.repeats));
});

test('the benchmark preserves exact weights across a worker snapshot and accepts EOS and context boundaries', () => {
  const model = fixedModel('eos');
  const copy = restoreModel(structuredClone(snapshotModel(model)));
  const result = measure(copy,config);
  assert.deepEqual(forward(copy,[BOS]).logits,forward(model,[BOS]).logits);
  assert.equal(result.reason,'eos');
  assert.equal(result.points.length,1);
  assert.equal(result.cached.decode,null);
  const capped = planBenchmark(fixedModel('a'),{...config,text:'a'.repeat(100),prefix:46});
  assert.equal(capped.reason,'context');
  assert.equal(capped.points.at(-1).length,48);
  for (const update of [{repeats:13},{prefix:47},{generated:0},{text:'a'.repeat(2001)}]) {
    assert.throws(() => planBenchmark(model,{...config,...update}),RangeError);
  }
});
