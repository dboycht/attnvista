import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {packTensor,unpackTensor,quantizePath,comparePrediction} from '../src/quantization.mjs';
import {createTrainableModel,loadCheckpoint,pathScale} from '../src/checkpoint.mjs';
import {forward,softmax,BOS} from '../src/model.mjs';

test('INT4 packs low nibble first with sign extension, odd padding and little-endian scale', () => {
  const p = packTensor([-7,7,-1,0,2.5],4);
  assert.deepEqual([...p.bytes],[0,0,128,63,0x79,0x0f,0x03]);
  assert.deepEqual(unpackTensor(p).values,[-7,7,-1,0,3]);
  p.bytes[4] = 0x9f;
  assert.deepEqual(unpackTensor(p).codes.slice(0,2),[-1,-7]);
});

test('INT8 uses symmetric endpoints and handles zero tensors and malformed data', () => {
  const p = packTensor([-254,254,-1,1],8);
  assert.deepEqual([...p.bytes.slice(4)],[129,127,255,1]);
  assert.deepEqual(unpackTensor(p).values,[-254,254,-2,2]);
  assert.equal(unpackTensor(packTensor([0,0],4)).scale,1);
  assert.throws(()=>packTensor([],4));
  assert.throws(()=>packTensor([NaN],8));
  assert.throws(()=>packTensor([1],3));
  assert.throws(()=>unpackTensor({...p,count:3}));
});

test('both paths count only their own matrices and affine tensors without mutating the source', () => {
  const model = createTrainableModel(['a'],123);
  for (const mode of ['dense','moe']) {
    const ids = [BOS,...model.tokens.encode('a')];
    const before = forward(model,ids,{mode}).logits;
    for (const bits of [4,8]) {
      const q = quantizePath(model,mode,bits);
      assert.equal(q.stats.count,pathScale(model,mode).parameters);
      assert.equal(q.stats.packedBytes,q.tensors.reduce((s,t)=>s+4+Math.ceil(t.count*bits/8),0));
      assert.equal(q.stats.scaleBytes,4*q.tensors.length);
      assert.ok(q.tensors.some(t=>t.name==='normOutput.bias'));
      assert.equal(q.tensors.some(t=>t.name.includes('experts')),mode==='moe');
      for (const t of q.tensors) {
        assert.ok(t.source.every((v,i)=>Math.abs(v-t.values[i])<=t.scale*0.50001));
      }
      assert.ok(forward(q.model,ids,{mode}).logits.every(Number.isFinite));
    }
    assert.deepEqual(forward(model,ids,{mode}).logits,before);
  }
});

test('trained checkpoint produces measured prediction differences before sampling filters', async () => {
  const {model} = loadCheckpoint(JSON.parse(await readFile(new URL('../src/dense-checkpoint.json',import.meta.url))));
  const ids = [BOS,...model.tokens.encode('The sky is')];
  const options = {mode:'dense',strategy:'greedy',temperature:0.2,ablation:{layer:0,head:1}};
  assert.equal(comparePrediction(model,model,ids,options).totalVariation,0);
  const [a,b] = [4,8].map(bits=>quantizePath(model,'dense',bits));
  assert.equal(a.stats.count,35034);
  assert.ok(a.stats.packedBytes<b.stats.packedBytes && a.stats.weightRMSE>b.stats.weightRMSE);
  const result = comparePrediction(model,a.model,ids,options);
  const probs = m=>softmax(forward(m,ids,options).logits.slice(1));
  const p = probs(model), q = probs(a.model);
  const tv = p.reduce((s,x,i)=>s+Math.abs(x-q[i]),0)/2;
  assert.ok(tv>0 && tv<1 && Math.abs(tv-result.totalVariation)<1e-12);
  assert.ok(result.rows.every(r=>Math.abs(r.restoredProbability-q[r.id-1])<1e-12));
});
