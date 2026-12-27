import {CONFIG} from './model.mjs';

export const MAX_RECORD_BYTES = 16*1024*1024;
const integer = (x,lo,hi) => Number.isInteger(x) && x>=lo && x<=hi;
const number = (x,lo,hi) => Number.isFinite(x) && x>=lo && x<=hi;
const list = (a,n) => Array.isArray(a) && a.length===n;
const string = (s,n) => typeof s==='string' && s.length<=n;
const near = (a,b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a-b)<1e-8;
function check(ok) {
  if (!ok) throw new TypeError('Invalid experiment record');
}
function settings(s) {
  check(['sample','greedy'].includes(s.strategy) && ['dense','moe'].includes(s.mode) &&
    ['rope','none','absolute'].includes(s.position) && number(s.temperature,0.1,2) &&
    integer(s.topK,0,40) && number(s.topP,0.1,1) && (s.ablation===null ||
      integer(s.ablation.layer,0,CONFIG.layers-1) && integer(s.ablation.head,0,CONFIG.heads-1)));
}

export async function readRecord(file) {
  if (file.size>MAX_RECORD_BYTES) throw new RangeError('Record too large');
  return validateRecord(JSON.parse(await file.text()));
}

// Validate the fields shown by the reader. No weights or application state are restored.
export function validateRecord(r) {
  const {model:m,prefixTokens:p,timeline:t,current:c} = r;
  const n = m.vocabularySize;
  check(r.schemaVersion===1 && m.name==='AttnVista Tiny' && ['readout','dense','custom'].includes(m.variant) &&
    integer(n,258,2306) && string(r.prompt,4096) && string(m.weights.backbone,100) &&
    integer(m.weights.initializationSeed ?? m.weights.backboneSeed,0,4294967295));
  check(integer(t.totalSteps,1,16) && integer(t.step,1,t.totalSteps) &&
    ['architecture','tokens','embedding','attention','ffn','logits','sampling','cache','moe','position',
      'compare','training','lab','bpe','bench','quant'].includes(t.stage) &&
    integer(r.settings.seed,0,4294967295) && typeof r.settings.cache==='boolean');
  settings(r.settings);
  check(Array.isArray(p) && integer(p.length,1,CONFIG.context) && list(r.inputTokens,p.length-t.step) &&
    list(r.previousGeneratedTokens,t.step-1));
  const ids = [0,...r.inputTokens,...r.previousGeneratedTokens];
  check(p.every(({id,label,position},i)=>id===ids[i] && position===i && integer(id,i?1:0,n-1) && string(label,256)));
  function trace(x) {
    check(list(x.ids,p.length) && ids.every((id,i)=>id===x.ids[i]) && list(x.logits,n) &&
      x.logits.every(Number.isFinite) && list(x.layers,CONFIG.layers));
    for (const layer of x.layers) {
      check(list(layer.rows,p.length));
      layer.rows.forEach(({attention},i)=>{
        check(list(attention,CONFIG.heads));
        for (const {weights:w} of attention) {
          check(list(w,i+1) && w.every(x=>number(x,0,1)) && near(w.reduce((a,b)=>a+b,0),1));
        }
      });
    }
  }
  trace(c.trace);
  check(list(c.ranked,n-1) && new Set(c.ranked.map(x=>x.id)).size===n-1 &&
    c.ranked.every(x=>integer(x.id,1,n-1) && x.logit===c.trace.logits[x.id] && number(x.probability,0,1)) &&
    near(c.ranked.reduce((s,x)=>s+x.probability,0),1) && c.ranked.some(x=>x.id===c.choice.id && x.probability>0));
  if (t.stage==='compare') {
    const {result,settings:s} = r.comparison;
    settings(s.a); settings(s.b);
    check(integer(s.seed,0,4294967295));
    trace(result.a.trace); trace(result.b.trace);
    check(list(result.rows,n) && result.rows.every((row,i)=>row.id===i &&
      row.logitA===result.a.trace.logits[i] && row.logitB===result.b.trace.logits[i] &&
      near(row.logitDelta,row.logitB-row.logitA) && number(row.probabilityA,0,1) && number(row.probabilityB,0,1) &&
      near(row.probabilityDelta,row.probabilityB-row.probabilityA)));
    check(near(result.rows.reduce((s,x)=>s+x.probabilityA,0),1) && near(result.rows.reduce((s,x)=>s+x.probabilityB,0),1) &&
      near(result.totalVariation,result.rows.reduce((s,x)=>s+Math.abs(x.probabilityDelta),0)/2) &&
      near(result.maxLogitDelta,Math.max(...result.rows.map(x=>Math.abs(x.logitDelta)))));
  }
  if (t.stage==='quant') {
    const q=r.quantization, d=q.prediction;
    check([4,8].includes(q.bits) && integer(q.packedBytes,1,1000000) && number(q.ratio,1,8) &&
      number(d.totalVariation,0,1+1e-8) && number(d.maxDelta,0,1e12) && list(d.rows,n-1) &&
      new Set(d.rows.map(x=>x.id)).size===n-1 && near(d.rows.reduce((s,x)=>s+x.probability,0),1) &&
      near(d.rows.reduce((s,x)=>s+x.restoredProbability,0),1) &&
      d.rows.every(x=>integer(x.id,1,n-1) && x.logit===c.trace.logits[x.id] && Number.isFinite(x.restoredLogit) &&
        near(x.delta,x.restoredLogit-x.logit) && number(x.probability,0,1) && number(x.restoredProbability,0,1) &&
        near(x.probabilityDelta,x.restoredProbability-x.probability)) &&
      near(d.totalVariation,d.rows.reduce((s,x)=>s+Math.abs(x.probabilityDelta),0)/2));
  }
  return r;
}
