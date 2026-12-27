import assert from 'node:assert/strict';
import test from 'node:test';
import {ARCHITECTURE_ID, CHECKPOINT_VERSION, denseParameters, loadCheckpoint} from '../src/checkpoint.mjs';
import {forward} from '../src/model.mjs';
import {JOB_DEFAULTS, prepareJob} from '../src/training-job.mjs';
import {denseTrainingSteps, trainDense} from '../tools/dense-training.mjs';

const lines = ['Blue sky.','Blue sea.','Blue river.','Blue lake.','Green leaf.','Green grass.','Green hill.','Red rose.',
  'Red kite.','Yellow sun.','White cloud.','The sky is blue.'];
const sample = lines.join('\n');
const options = {...JOB_DEFAULTS,seed:98,epochs:4,batchSize:3};

function take(job, settings = options) {
  return denseTrainingSteps(job.model,job.train,job.validation,{...settings,shuffleSeed:settings.seed,keepEpochs:true});
}

test('training jobs deduplicate and split by sentence deterministically, and use the seed for initialization', () => {
  const a = prepareJob(`\n${sample}\n  Blue sky.\n`,options);
  const b = prepareJob(sample,options);
  const another = prepareJob(sample,{...options,seed:99});
  assert.deepEqual(a.trainSentences,b.trainSentences);
  assert.deepEqual(a.validationSentences,b.validationSentences);
  assert.equal(a.train.length+a.validation.length,lines.length);
  assert.ok(a.validationSentences.every((line) => !a.trainSentences.includes(line)));
  assert.notDeepEqual(denseParameters(a.model),denseParameters(another.model));
  assert.deepEqual(denseParameters(a.model),denseParameters(b.model));
});

test('training jobs reject short input and cap sentence, token and optimizer workloads', () => {
  assert.throws(() => prepareJob('A single short sentence.',options),/8/);
  assert.throws(() => prepareJob(`${sample}\n${'a'.repeat(49)}`,options),/47/);
  assert.throws(() => prepareJob(sample,{...options,epochs:31}),/参数|轮次/);
  assert.throws(() => prepareJob(sample,{...options,batchSize:13}),/批大小/);
  assert.throws(() => prepareJob(sample,{...options,learningRate:Infinity}),/学习率/);
  const tooMany = Array.from({length:66},(_,i) => `A short sentence for the token budget ${i}.`).join('\n');
  assert.throws(() => prepareJob(tooMany,options),/2,400/);
});

test('stepped training matches the synchronous trainer, and a completed epoch survives cancellation', () => {
  const job = prepareJob(sample,options);
  const initialQuery = structuredClone(job.model.blocks[0].query);
  const iterator = take(job);
  const history = [];
  let point;
  let snapshot;
  for (const event of iterator) {
    if (event.type !== 'epoch') continue;
    history.push(event.point);
    if (event.point.epoch === 1) {
      point = event.point;
      snapshot = event.parameters;
      iterator.return();
      break;
    }
  }
  assert.equal(iterator.next().done,true);
  const other = prepareJob(sample,options);
  const run = trainDense(other.model,other.train,other.validation,{...options,epochs:1,shuffleSeed:options.seed});
  assert.deepEqual(run.history,history);
  assert.ok(point.train < history[0].train);
  assert.notDeepEqual(snapshot.blocks[0].query,initialQuery);
  const checkpoint = {schemaVersion:CHECKPOINT_VERSION,architecture:ARCHITECTURE_ID,initializationSeed:options.seed,
    chars:job.chars,parameters:snapshot,report:{...job.report,history,selectedEpoch:1}};
  const {model} = loadCheckpoint(checkpoint);
  const prefix = job.train[0].input.slice(0,4);
  assert.deepEqual(forward(model,prefix).logits,forward(job.model,prefix).logits);
});
