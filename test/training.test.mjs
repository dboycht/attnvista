import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {BOS, compareConfigurations, forward, generate, vocabulary} from '../src/model.mjs';
import {createTrainableModel, denseParameters, loadCheckpoint, parameterCount} from '../src/checkpoint.mjs';
import {forwardTraining, gradientsFor, trainDense, trainingExample} from '../tools/dense-training.mjs';

const checkpoint = JSON.parse(await readFile(new URL('../src/dense-checkpoint.json',import.meta.url),'utf8'));

function element(object,path) {
  return path.slice(0,-1).reduce((current,key) => current[key],object);
}

test('reverse-mode gradients agree with central differences across the entire Dense model', () => {
  const model = createTrainableModel(vocabulary(['a bee']));
  model.blocks[0].normAttention.gain[2] = 0.8;
  model.blocks[1].normFfn.bias[3] = 0.12;
  const example = trainingExample(model,'a bee');
  const {gradient} = gradientsFor(model,example);
  const paths = [
    ['embedding',BOS,2], ['output',model.tokens.encode('b')[0],24], ['normOutput','gain',2], ['normOutput','bias',4],
    ['blocks',0,'query',3,2], ['blocks',0,'key',4,1], ['blocks',1,'value',6,5], ['blocks',0,'output',6,5],
    ['blocks',1,'dense','up',4,7], ['blocks',0,'dense','down',2,4],
    ['blocks',0,'normAttention','gain',2], ['blocks',1,'normFfn','bias',3]
  ];
  for (const path of paths) {
    const weights = element(model,path);
    const key = path.at(-1);
    const weight = weights[key];
    const epsilon = 1e-5;
    weights[key] = weight+epsilon;
    const positive = forwardTraining(model,example).loss;
    weights[key] = weight-epsilon;
    const negative = forwardTraining(model,example).loss;
    weights[key] = weight;
    const actual = element(gradient,path)[key];
    const expected = (positive-negative)/(2*epsilon);
    assert.ok(Math.abs(actual-expected) < 2e-6, `${path.join('.')} ${actual} != ${expected}`);
  }
});

test('same seed and corpus produce identical small training runs and update backbone weights', () => {
  const trainText = ['blue sky','blue sea','green leaf'];
  const validationText = ['blue leaf'];
  const chars = vocabulary(trainText);
  const run = () => {
    const model = createTrainableModel(chars);
    const train = trainText.map((line) => trainingExample(model,line));
    const dev = validationText.map((line) => trainingExample(model,line));
    return trainDense(model,train,dev,{epochs:8,batchSize:2,learningRate:0.008,shuffleSeed:99});
  };
  const first = run();
  assert.deepEqual(first,run());
  assert.ok(first.history.at(-1).train < first.history[0].train);
  assert.ok(first.history[first.selectedEpoch].validation < first.history[0].validation);
  const initial = denseParameters(createTrainableModel(chars));
  assert.notDeepEqual(first.parameters.embedding,initial.embedding);
  assert.notDeepEqual(first.parameters.output,initial.output);
  assert.notDeepEqual(first.parameters.normOutput,initial.normOutput);
  for (const [i,block] of first.parameters.blocks.entries()) {
    for (const [key,value] of Object.entries(block)) assert.notDeepEqual(value,initial.blocks[i][key],`layer ${i} ${key}`);
  }
});

test('shipped checkpoint is the minimum validation-loss epoch and round-trips all trained parameters', () => {
  const {model,report} = loadCheckpoint(checkpoint);
  assert.deepEqual(denseParameters(model),checkpoint.parameters);
  assert.equal(report.history[report.selectedEpoch].validation,Math.min(...report.history.map((point) => point.validation)));
  assert.ok(report.history[report.selectedEpoch].validation < report.history[0].validation);
  assert.ok(parameterCount(denseParameters(model)) < model.size);
  assert.throws(() => loadCheckpoint({...checkpoint,schemaVersion:0}),/Unsupported/);
  assert.throws(() => loadCheckpoint({...checkpoint,parameters:{...checkpoint.parameters,output:[]}}),/shape/);
  const corrupt = structuredClone(checkpoint);
  corrupt.parameters.embedding[0][0] = NaN;
  assert.throws(() => loadCheckpoint(corrupt),/Invalid weight/);
});

test('trained forward passes, KV cache paths and comparison share the actual trained weights', () => {
  const {model} = loadCheckpoint(checkpoint);
  const example = trainingExample(model,'The sky is');
  const trained = forwardTraining(model,example);
  for (const [index,prediction] of trained.predictions.entries()) {
    assert.deepEqual(prediction.logits,forward(model,example.input.slice(0,index+1)).logits);
  }
  const options = {position:'rope',mode:'dense',maxNew:5,seed:42};
  const cached = generate(model,'The sky is',{...options,cache:true});
  const recomputed = generate(model,'The sky is',{...options,cache:false});
  assert.deepEqual(cached.map(({trace,choice}) => ({trace,choice})),recomputed.map(({trace,choice}) => ({trace,choice})));
  const pair = compareConfigurations(model,example.input,options,options,42);
  assert.deepEqual(pair.a.trace.logits,trained.predictions.at(-1).logits);
  assert.equal(pair.totalVariation,0);
});
