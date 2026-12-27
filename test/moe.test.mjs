import assert from 'node:assert/strict';
import test from 'node:test';
import {MOE_ARCHITECTURE_ID, MOE_CHECKPOINT_VERSION, createTrainableModel, loadCheckpoint, pathScale, trainableParameters} from '../src/checkpoint.mjs';
import {BOS, CONFIG, compareConfigurations, forward, generate, vocabulary} from '../src/model.mjs';
import {collectRouting, createRoutingStats, summarizeRouting} from '../src/moe.mjs';
import {JOB_DEFAULTS, prepareJob} from '../src/training-job.mjs';
import {denseTrainingSteps, forwardTraining, gradientsFor, trainingExample} from '../tools/dense-training.mjs';

const text = ['Light bends.','Light and color.','A seed needs water.','A seed needs light.','The class uses a prism.',
  'A prism bends light.','The club maps stars.','The lab records data.','The class measures heat.',
  'The class measures light.','The lamp gives light.','The class plants a seed.'].join('\n');
const options = {...JOB_DEFAULTS,seed:98,epochs:5,batchSize:3,mode:'moe',auxWeight:0.1,tokenizerKind:'byte-bpe'};
const near = (a,b,epsilon = 1e-12) => assert.ok(Math.abs(a-b) < epsilon,`${a} != ${b}`);
const routes = ({trace}) => trace.layers.map(({rows}) => rows.map(({ffn}) => ffn.runs.map(({expert}) => expert)));
const stats = ({trace}) => summarizeRouting(collectRouting(createRoutingStats(CONFIG.layers,CONFIG.experts),trace));

function centralDifference(model,example,path,lambda) {
  const node = path.slice(0,-1).reduce((value,key) => value[key],model);
  const key = path.at(-1);
  const start = node[key];
  const original = routes(forwardTraining(model,example));
  const scores = [-1,1].map((direction) => {
    node[key] = start+direction*1e-5;
    const pass = forwardTraining(model,example);
    assert.deepEqual(routes(pass),original,'finite difference must stay in a stable routing region');
    return pass.loss+lambda*example.input.length*stats(pass).aux;
  });
  node[key] = start;
  return (scores[1]-scores[0])/2e-5;
}

test('stable-route finite differences match selected expert, gate, and upstream gradients with and without auxiliary loss', () => {
  const model = createTrainableModel(vocabulary(['light bends']),options.seed,'moe');
  const example = trainingExample(model,'light bends');
  const selected = forwardTraining(model,example).trace.layers[1].rows[0].ffn.runs[0].expert;
  const paths = [
    ['blocks',1,'router',selected,7], ['blocks',1,'experts',selected,'up',4,7],
    ['blocks',1,'experts',selected,'down',2,4], ['blocks',0,'normFfn','gain',7], ['embedding',BOS,2]
  ];
  for (const auxWeight of [0,0.2]) {
    const {gradient} = gradientsFor(model,example,undefined,{auxWeight});
    for (const path of paths) {
      const actual = path.reduce((value,key) => value[key],gradient);
      near(actual,centralDifference(model,example,path,auxWeight),2e-6);
    }
  }
});

test('unselected experts receive no main-loss gradient and the auxiliary term reaches the full router', () => {
  const model = createTrainableModel(vocabulary(['a']),options.seed,'moe');
  const example = trainingExample(model,'');
  const forwardPass = forwardTraining(model,example);
  const ce = gradientsFor(model,example).gradient;
  const auxiliary = gradientsFor(model,example,undefined,{auxWeight:0.2}).gradient;
  for (const [layer,{rows}] of forwardPass.trace.layers.entries()) {
    const {ffn} = rows[0];
    near(ffn.runs.reduce((sum,{weight}) => sum+weight,0),1);
    const inactive = [0,1,2].find((expert) => ffn.runs.every((run) => run.expert !== expert));
    const flat = ({up,down}) => [...up.flat(),...down.flat()];
    assert.ok(flat(ce.blocks[layer].experts[inactive]).every((value) => value === 0));
    assert.ok(flat(ce.blocks[layer].experts[ffn.runs[0].expert]).some((value) => value !== 0));
    assert.ok(ce.blocks[layer].router[inactive].every((value) => value === 0));
    assert.ok(auxiliary.blocks[layer].router[inactive].some((value) => value !== 0));
  }
  const {layers,aux} = stats(forwardPass);
  assert.ok(aux > 0 && aux <= CONFIG.experts);
  for (const layer of layers) {
    assert.equal(layer.counts.reduce((sum,count) => sum+count,0),2*layer.tokens);
    near(layer.gateShare.reduce((sum,gate) => sum+gate,0),1);
  }
});

test('MoE training improves next-token CE, updates experts and router, and restores versioned BPE weights', () => {
  const job = prepareJob(text,options);
  const initial = structuredClone(trainableParameters(job.model));
  const denseSeeded = structuredClone(job.model.blocks[0].dense);
  const history = [];
  let parameters;
  for (const event of denseTrainingSteps(job.model,job.train,job.validation,{...options,shuffleSeed:options.seed,keepEpochs:true})) {
    if (event.type === 'epoch') {
      history.push(event.point);
      parameters = event.parameters;
    }
  }
  assert.ok(history.at(-1).train < history[0].train);
  assert.ok(history.at(-1).validation < history[0].validation);
  assert.notDeepEqual(parameters.embedding,initial.embedding);
  assert.notDeepEqual(parameters.blocks[0].router,initial.blocks[0].router);
  for (const [i,value] of parameters.blocks[0].experts.entries()) assert.notDeepEqual(value,initial.blocks[0].experts[i]);
  assert.deepEqual(job.model.blocks[0].dense,denseSeeded);
  const report = {...job.report,history,selectedEpoch:history.length-1};
  const payload = {schemaVersion:MOE_CHECKPOINT_VERSION,architecture:MOE_ARCHITECTURE_ID,initializationSeed:options.seed,
    tokenizer:job.tokenizer,parameters,report};
  const {model} = loadCheckpoint(JSON.parse(JSON.stringify(payload)));
  assert.equal(model.trainedMode,'moe');
  assert.equal(model.tokens.kind,'byte-bpe');
  assert.deepEqual(model.blocks[0].dense,denseSeeded);
  const prefix = [BOS,...model.tokens.encode('Light bends.')];
  assert.deepEqual(forward(model,prefix),forward(job.model,prefix));
  assert.deepEqual(forwardTraining(model,trainingExample(model,'Light bends.')).predictions.at(-1).logits,forward(model,prefix).logits);
  const [cached,regular] = [true,false].map((cache) => generate(model,'Light bends.',{maxNew:4,cache}));
  assert.deepEqual(cached.map(({trace,choice}) => ({trace,choice})),regular.map(({trace,choice}) => ({trace,choice})));
  assert.equal(compareConfigurations(model,prefix,{mode:'moe'},{mode:'moe'},42).totalVariation,0);
  assert.ok(pathScale(model,'moe').active < pathScale(model,'moe').parameters);
  assert.throws(() => loadCheckpoint({...payload,architecture:'unknown'}),/Unsupported/);
  const corrupt = structuredClone(payload);
  corrupt.report.history[0].trainRouting.layers[0].counts[0]++;
  assert.throws(() => loadCheckpoint(corrupt),/routing/);
  const badWeights = structuredClone(payload);
  badWeights.parameters.blocks[0].experts.pop();
  assert.throws(() => loadCheckpoint(badWeights),/shape/);
  assert.throws(() => prepareJob(text,{...options,auxWeight:0.6}),/负载均衡/);
});

test('character-tokenized MoE checkpoint restores the trained path with an optional zero auxiliary coefficient', () => {
  const settings = {...options,tokenizerKind:'characters',auxWeight:0,epochs:1};
  const job = prepareJob(text,settings);
  const history = [];
  let parameters;
  for (const event of denseTrainingSteps(job.model,job.train,job.validation,{...settings,shuffleSeed:settings.seed,keepEpochs:true})) {
    if (event.type === 'epoch') { history.push(event.point); parameters = event.parameters; }
  }
  const {model} = loadCheckpoint({schemaVersion:MOE_CHECKPOINT_VERSION,architecture:MOE_ARCHITECTURE_ID,
    initializationSeed:settings.seed,tokenizer:{kind:'characters',chars:job.chars},parameters,
    report:{...job.report,history,selectedEpoch:1}});
  assert.equal(model.tokens.kind,'characters');
  assert.equal(model.trainedMode,'moe');
  assert.deepEqual(forward(model,[BOS]),forward(job.model,[BOS]));
});
