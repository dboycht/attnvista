import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {BOS, compareConfigurations, createModel, forward, random, sample, serializeExperiment} from '../src/model.mjs';

const {chars,output} = JSON.parse(await readFile(new URL('../src/readout.json',import.meta.url)));
const model = createModel(chars,output);
const prefix = [BOS,...model.tokens.encode('The sky is')];
const dense = {position:'rope',mode:'dense',temperature:0.8,topK:8,topP:0.9};

const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-12, `${a} != ${b}`);

test('equal configurations yield equal traces, choices, and zero differences at a shared draw', () => {
  const pair = compareConfigurations(model,prefix,dense,dense,42);
  assert.deepEqual(pair.a,pair.b);
  assert.equal(pair.draw,random(42)());
  assert.equal(pair.maxLogitDelta,0);
  assert.equal(pair.totalVariation,0);
  assert.ok(pair.rows.every((row) => row.logitDelta === 0 && row.probabilityDelta === 0));
});

test('sampling-only comparison preserves attention and logits, and reports probability distance', () => {
  const pair = compareConfigurations(model,prefix,dense,{...dense,strategy:'greedy'},42);
  assert.deepEqual(pair.a.trace,pair.b.trace);
  assert.equal(pair.maxLogitDelta,0);
  assert.ok(pair.totalVariation > 0);
  near(pair.totalVariation,1 - pair.rows[pair.b.choice.id].probabilityA);
  assert.equal(pair.rows[BOS].probabilityA,0);
  assert.equal(pair.rows[BOS].probabilityB,0);
  for (const outcome of [pair.a,pair.b]) assert.deepEqual(outcome.choice,sample(outcome.ranked,pair.draw));
});

test('forward settings affect real logits and swapping sides reverses signed differences', () => {
  const alternative = {...dense,position:'absolute',mode:'moe',ablation:{layer:0,head:1},topK:3};
  const pair = compareConfigurations(model,prefix,dense,alternative,321);
  const swapped = compareConfigurations(model,prefix,alternative,dense,321);
  assert.deepEqual(pair.a.trace.ids,prefix);
  assert.deepEqual(pair.b.trace,forward(model,prefix,alternative));
  assert.ok(pair.maxLogitDelta > 0);
  near(pair.totalVariation,swapped.totalVariation);
  assert.equal(pair.maxLogitDelta,swapped.maxLogitDelta);
  for (const [i,row] of pair.rows.entries()) {
    near(row.logitDelta,-swapped.rows[i].logitDelta);
    near(row.probabilityDelta,-swapped.rows[i].probabilityDelta);
  }
});

test('experiment export round-trips finite numbers, token IDs and real comparison deltas', () => {
  const result = compareConfigurations(model,prefix,dense,{...dense,position:'none'},42);
  const record = {prompt:'The sky is', settings:dense, comparison:result, scores:[-Infinity,0.123456789012345,Infinity]};
  const parsed = JSON.parse(serializeExperiment(record));
  assert.equal(parsed.schemaVersion,1);
  assert.equal(parsed.prompt,record.prompt);
  assert.deepEqual(parsed.settings,dense);
  assert.deepEqual(parsed.comparison,result);
  assert.deepEqual(parsed.comparison.a.trace.ids,prefix);
  assert.deepEqual(parsed.scores,['-Infinity',0.123456789012345,'Infinity']);
});
