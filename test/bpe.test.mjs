import assert from 'node:assert/strict';
import test from 'node:test';
import {BYTE_START, MERGE_START, applyPair, createBpeTokenizer, rankPairs, trainBpe} from '../src/bpe.mjs';
import {ARCHITECTURE_ID, BPE_CHECKPOINT_VERSION, loadCheckpoint} from '../src/checkpoint.mjs';
import {compareConfigurations, forward, generate} from '../src/model.mjs';
import {JOB_DEFAULTS, prepareJob} from '../src/training-job.mjs';
import {denseTrainingSteps} from '../tools/dense-training.mjs';

const id = (char) => char.charCodeAt(0)+BYTE_START;

test('BPE resolves equal frequencies by numeric IDs and counts overlapping pairs separately from replacements', () => {
  const result = trainBpe('abababa\nabababa',{merges:3,minFrequency:1});
  assert.deepEqual(result.rules[0],[id('a'),id('b')]);
  const repeated = trainBpe('aaa',{merges:1,minFrequency:2});
  assert.deepEqual(repeated.frames[1].applied,{left:id('a'),right:id('a'),id:MERGE_START,count:2,replacements:1});
  assert.deepEqual(repeated.frames[1].sequences,[[MERGE_START,id('a')]]);
  assert.deepEqual(rankPairs(repeated.frames[0].sequences,repeated.vocabulary),[{left:id('a'),right:id('a'),count:2,eligible:true}]);
  assert.deepEqual(applyPair([5,5,5,5],5,5,300),{ids:[300,300],replacements:2});
});

test('byte tokenizer round-trips English, Chinese, emoji, whitespace, BOM and unseen bytes', () => {
  const data = 'The sky 🌊\n\u5929\u7a7a 🌊\nThe sky 🌊\n\u5929\u7a7a 🌊';
  const {rules,frames} = trainBpe(data,{merges:20,minFrequency:2});
  const model = createBpeTokenizer(rules);
  const probe = '\ufeffZ\r\n\u5929\u7a7a 🌊\n unseen \t\ud83d\ude00';
  assert.equal(model.decode(model.encode(probe)),probe);
  assert.equal(model.decode([0,...model.encode(probe),1]),probe);
  assert.ok(model.encode('The sky 🌊').length < new TextEncoder().encode('The sky 🌊').length);
  assert.deepEqual(model.encode('The sky 🌊'),frames.at(-1).sequences[0]);
  const partial = createBpeTokenizer([]).describe(0xF0+BYTE_START);
  assert.deepEqual(partial,{id:242,bytes:[240],hex:'F0',text:null,label:'0xF0'});
  assert.ok(rules.some((_,i) => model.describe(MERGE_START+i).text === null));
});

test('BPE respects line boundaries, frequency and vocab limits and rejects malformed merge tables', () => {
  assert.deepEqual(trainBpe('a\nb').rules,[]);
  assert.equal(trainBpe('aaa',{minFrequency:3}).reason,'frequency');
  assert.equal(trainBpe('aaa',{budget:MERGE_START}).reason,'budget');
  assert.equal(trainBpe('aaa',{merges:0}).frames.length,1);
  assert.deepEqual(trainBpe('green green'),trainBpe('green green'));
  assert.throws(() => trainBpe('\n\r\n'),RangeError);
  assert.throws(() => trainBpe('🌊'.repeat(3001)),/12,000/);
  assert.throws(() => createBpeTokenizer([[2,MERGE_START]]),/ID/);
  assert.throws(() => createBpeTokenizer([[id('a'),id('a')],[id('a'),id('a')]]),/Duplicate/);
  assert.throws(() => createBpeTokenizer([[id('a'),12]]),/line break/);
});

test('self-trained BPE checkpoints restore exact vocabulary, prefix logits and cache semantics', () => {
  const corpus = ['blue sky','blue sea','blue river','blue lake','green leaf','green grass','green hill','red rose','red kite','the red kite','the blue sky','the green leaf'].join('\n');
  const config = {...JOB_DEFAULTS,tokenizerKind:'byte-bpe',bpeMerges:16,bpeBudget:274,bpeMinFrequency:2,seed:12,epochs:1};
  const job = prepareJob(corpus,config);
  assert.ok(job.tokenizer.merges.length > 0);
  assert.deepEqual(job.tokenizer.merges,trainBpe(job.trainSentences.join('\n'),{merges:16,budget:274,minFrequency:2}).rules);
  const history = [];
  let snapshot;
  for (const event of denseTrainingSteps(job.model,job.train,job.validation,{...config,shuffleSeed:config.seed,keepEpochs:true})) {
    if (event.type === 'epoch') {
      history.push(event.point);
      snapshot = event.parameters;
    }
  }
  const payload = {schemaVersion:BPE_CHECKPOINT_VERSION,architecture:ARCHITECTURE_ID,initializationSeed:config.seed,
    tokenizer:job.tokenizer,parameters:snapshot,report:{...job.report,history,selectedEpoch:1}};
  const {model} = loadCheckpoint(JSON.parse(JSON.stringify(payload)));
  const prefix = [0,...model.tokens.encode('blue sky 🌊')];
  assert.equal(model.tokens.kind,'byte-bpe');
  assert.deepEqual(model.tokens.merges,job.model.tokens.merges);
  assert.deepEqual(model.blocks[0].router,job.model.blocks[0].router);
  assert.deepEqual(forward(model,prefix),forward(job.model,prefix));
  const [cached,complete] = [true,false].map((cache) => generate(model,'blue sky 🌊',{maxNew:3,cache}));
  assert.deepEqual(cached.map(({trace}) => trace),complete.map(({trace}) => trace));
  assert.equal(compareConfigurations(model,prefix,{},{},42).totalVariation,0);
  assert.throws(() => loadCheckpoint({...payload,tokenizer:{kind:'byte-bpe',merges:[[2,400]]}}),/merge ID/);
});
