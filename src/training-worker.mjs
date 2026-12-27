import {ARCHITECTURE_ID, CHECKPOINT_VERSION, BPE_CHECKPOINT_VERSION, MOE_ARCHITECTURE_ID, MOE_CHECKPOINT_VERSION} from './checkpoint.mjs';
import {prepareJob} from './training-job.mjs';
import {denseTrainingSteps} from '../tools/dense-training.mjs';

let state = 'idle';
let job;
let options;
let steps;
let scheduled;
let lastProgress = 0;
const history = [];
const checkpoints = new Map();

function changeState(next) {
  state = next;
  self.postMessage({type:'state',state});
}

function pump() {
  scheduled = undefined;
  if (state !== 'running') return;
  try {
    const due = performance.now()+15;
    do {
      const update = steps.next();
      if (update.done) {
        steps = undefined;
        changeState('completed');
        return;
      }
      const {type,point,parameters,...progress} = update.value;
      if (type === 'epoch') {
        history.push(point);
        if (parameters) checkpoints.set(point.epoch,parameters);
        self.postMessage({type,point});
      } else if (performance.now()-lastProgress >= 85) {
        lastProgress = performance.now();
        self.postMessage({type,...progress});
      }
    } while (performance.now() < due);
    scheduled = setTimeout(pump,0);
  } catch (error) {
    steps = undefined;
    changeState('failed');
    self.postMessage({type:'error',message:error.message});
  }
}

self.addEventListener('message',({data}) => {
  const {action} = data;
  try {
    if (action === 'start' && state === 'idle') {
      options = data.settings;
      job = prepareJob(data.text,options);
      steps = denseTrainingSteps(job.model,job.train,job.validation,{...options,auxWeight:job.report.auxWeight,shuffleSeed:options.seed,keepEpochs:true});
      self.postMessage({type:'ready',report:job.report,scale:job.scale,
        split:{train:job.trainSentences,validation:job.validationSentences}});
      changeState('running');
      scheduled = setTimeout(pump,0);
    } else if (action === 'pause' && state === 'running') {
      clearTimeout(scheduled);
      changeState('paused');
    } else if (action === 'resume' && state === 'paused') {
      changeState('running');
      scheduled = setTimeout(pump,0);
    } else if (action === 'stop' && (state === 'running' || state === 'paused')) {
      clearTimeout(scheduled);
      steps.return();
      steps = undefined;
      changeState('stopped');
    } else if (action === 'checkpoint') {
      const {epoch,purpose} = data;
      const parameters = checkpoints.get(epoch);
      if (!parameters) throw new Error('这一轮没有可用的已训练权重。');
      const moe = job.report.mode === 'moe';
      const vocabulary = job.tokenizer ? {tokenizer:job.tokenizer} : moe ? {tokenizer:{kind:'characters',chars:job.chars}} : {chars:job.chars};
      const schemaVersion = moe ? MOE_CHECKPOINT_VERSION : job.tokenizer ? BPE_CHECKPOINT_VERSION : CHECKPOINT_VERSION;
      self.postMessage({type:'checkpoint',purpose,payload:{schemaVersion,
        architecture:moe ? MOE_ARCHITECTURE_ID : ARCHITECTURE_ID,initializationSeed:options.seed,...vocabulary,parameters,report:{...job.report,history,selectedEpoch:epoch}}});
    }
  } catch (error) {
    if (action === 'start') changeState('failed');
    self.postMessage({type:'error',message:error.message});
  }
});
