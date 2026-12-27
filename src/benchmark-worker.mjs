import {benchmarkSteps,restoreModel} from './benchmark.mjs';

let run;
let nextTimer;
let paused = false;

function advance() {
  if (!run || paused) return;
  try {
    const update = run.next();
    if (update.done) {
      run = undefined;
      self.postMessage({type:'result',result:update.value});
      return;
    }
    self.postMessage(update.value);
    nextTimer = setTimeout(advance,0);
  } catch (error) {
    run = undefined;
    self.postMessage({type:'error',message:error.message});
  }
}

self.addEventListener('message',({data}) => {
  if (data.action === 'start' && !run) {
    try { run = benchmarkSteps(restoreModel(data.model),data.config); advance(); }
    catch (error) { self.postMessage({type:'error',message:error.message}); }
  } else if (data.action === 'pause' && run && !paused) {
    clearTimeout(nextTimer);
    paused = true;
    self.postMessage({type:'paused'});
  } else if (data.action === 'resume' && run && paused) {
    paused = false;
    self.postMessage({type:'resumed'});
    nextTimer = setTimeout(advance,0);
  }
});
