import test from 'node:test';
import assert from 'node:assert/strict';
import {createModel,generate,compareConfigurations} from '../src/model.mjs';
import {validateRecord,readRecord,MAX_RECORD_BYTES} from '../src/record.mjs';
import {comparePrediction,quantizePath} from '../src/quantization.mjs';

const model = createModel(['a']);
const settings = {seed:42,cache:true,mode:'dense',position:'rope',strategy:'sample',temperature:1,topK:0,topP:1,ablation:null};
function example() {
  const current=generate(model,'a',{...settings,maxNew:1})[0];
  return {schemaVersion:1,prompt:'a',inputTokens:[...model.tokens.encode('a')],previousGeneratedTokens:[],
    model:{name:'AttnVista Tiny',variant:'readout',vocabularySize:model.tokens.size,weights:{backbone:'seeded initialization',backboneSeed:271828}},
    timeline:{stage:'attention',step:1,totalSteps:1},settings:{...settings},current,
    prefixTokens:current.trace.ids.map((id,position)=>({id,position,label:model.tokens.label(id)}))};
}

test('reads a real trace as data and rejects malformed and oversized files before using them', async ()=>{
  const r=example();
  r.prompt='<b>text</b>';
  const result=await readRecord(new Blob([JSON.stringify(r)]));
  assert.equal(result.prompt,r.prompt);
  assert.deepEqual(result.current.trace.logits,r.current.trace.logits);
  await assert.rejects(readRecord(new Blob(['{'])),SyntaxError);
  await assert.rejects(readRecord({size:MAX_RECORD_BYTES+1,text:()=>assert.fail()}),RangeError);
});

test('rejects unsupported versions, broken prefix, malformed scores and invalid settings', ()=>{
  for (const change of [
    r=>r.schemaVersion=2, r=>r.inputTokens[0]=1, r=>r.timeline.step=2, r=>r.settings.temperature=0,
    r=>r.current.trace.layers[0].rows[0].attention[1].weights[0]=0.1,
    r=>r.current.trace.logits[2]=Infinity, r=>r.current.ranked[0].logit++,
    r=>r.timeline.stage='compare',r=>r.timeline.stage='quant'
  ]) {
    const r=example();
    change(r);
    assert.throws(()=>validateRecord(r));
  }
});

test('A/B reader checks shared prefixes and distribution deltas', ()=>{
  const r=example();
  r.timeline.stage='compare';
  const b={...settings,position:'none'};
  r.comparison={settings:{a:settings,b,seed:42},result:compareConfigurations(model,r.current.trace.ids,settings,b,42)};
  validateRecord(r);
  r.comparison.result.totalVariation+=0.1;
  assert.throws(()=>validateRecord(r));
  r.comparison.result.totalVariation-=0.1;
  r.comparison.result.a.trace.ids[1]=2;
  assert.throws(()=>validateRecord(r));
});

test('quantization reader checks original logits and the restored probability deltas', ()=>{
  const r=example();
  r.timeline.stage='quant';
  const q=quantizePath(model,'dense',4);
  r.quantization={...q.stats,prediction:comparePrediction(model,q.model,r.current.trace.ids,settings)};
  validateRecord(r);
  r.quantization.prediction.rows[0].logit++;
  assert.throws(()=>validateRecord(r));
});
