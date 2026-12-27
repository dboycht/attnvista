import {trainableParameters} from './checkpoint.mjs';
import {distribution, forward} from './model.mjs';

// Little-endian FP32 scale followed by signed two's complement codes, low nibble first.
export function packTensor(values, bits) {
  if (![4,8].includes(bits) || !values.length) throw new RangeError('Invalid tensor or bit width');
  const limit = (1 << (bits-1)) - 1;
  let peak = 0;
  for (const x of values) peak = Math.max(peak, Math.abs(x));
  const bytes = new Uint8Array(4 + Math.ceil(values.length * bits / 8));
  const header = new DataView(bytes.buffer);
  header.setFloat32(0, peak === 0 ? 1 : Math.max(2 ** -149, peak / limit), true);
  const scale = header.getFloat32(0,true);
  if (!Number.isFinite(scale)) throw new RangeError('Invalid tensor scale');
  for (let i=0; i<values.length; i++) {
    const x = values[i];
    const code = Math.sign(x) * Math.min(limit, Math.round(Math.abs(x)/scale));
    bytes[4 + (i*bits >> 3)] |= (code & ((1 << bits)-1)) << (i*bits % 8);
  }
  return {bits, count:values.length, bytes};
}

export function unpackTensor({bits,count,bytes}) {
  if (![4,8].includes(bits) || !Number.isSafeInteger(count) || count < 1 ||
      bytes.byteLength !== 4 + Math.ceil(count*bits/8)) throw new RangeError('Invalid packed tensor');
  const scale = new DataView(bytes.buffer,bytes.byteOffset,4).getFloat32(0,true);
  if (!(scale > 0 && Number.isFinite(scale))) throw new RangeError('Invalid tensor scale');
  const codes = Array.from({length:count}, (_,i) => {
    const raw = bytes[4 + (i*bits >> 3)] >> (i*bits % 8);
    return (raw << (32-bits)) >> (32-bits);
  });
  return {scale,codes,values:codes.map(q => q*scale)};
}

export function quantizePath(model, mode, bits) {
  const tensors = [];
  let packedBytes = 0, count = 0, squared = 0;
  function visit(node,name) {
    if (node === undefined) return;
    if (Array.isArray(node)) {
      if (typeof node[0] !== 'number' && !Array.isArray(node[0])) {
        return node.map((item,i) => visit(item,name+'.'+i));
      }
      const columns = Array.isArray(node[0]) ? node[0].length : 0;
      const source = columns ? node.flat() : node;
      const packed = packTensor(source,bits);
      const decoded = unpackTensor(packed);
      tensors.push({name,source,columns,...packed,...decoded});
      packedBytes += packed.bytes.byteLength;
      count += source.length;
      source.forEach((v,i) => { squared += (v-decoded.values[i])**2; });
      return columns ? node.map((_,i) => decoded.values.slice(i*columns,(i+1)*columns)) : decoded.values;
    }
    return Object.fromEntries(Object.entries(node).map(([key,value]) =>
      [key,visit(value,name ? name+'.'+key : key)]));
  }
  const weights = visit(trainableParameters(model,mode),'');
  const stats = {bits,mode,count,packedBytes,scaleBytes:tensors.length*4,fp32Bytes:count*4,
    ratio:count*4/packedBytes,weightRMSE:Math.sqrt(squared/count)};
  return {model:{...weights,tokens:model.tokens,trainedMode:mode},tensors,stats};
}

export function comparePrediction(original, quantized, ids, settings) {
  const predict = model => forward(model,ids,settings).logits;
  const a = predict(original), b = predict(quantized);
  const rankedA = distribution(a), rankedB = distribution(b);
  const byId = new Map(rankedB.map(row => [row.id,row.probability]));
  const rows = rankedA.map(({id,logit,probability}) => ({
    id,logit,probability,restoredLogit:b[id],restoredProbability:byId.get(id),
    delta:b[id]-logit,probabilityDelta:byId.get(id)-probability
  }));
  return {top:[rankedA[0].id,rankedB[0].id],rows,
    maxDelta:Math.max(...a.map((x,i) => Math.abs(x-b[i]))),
    totalVariation:rows.reduce((s,row) => s+Math.abs(row.probabilityDelta),0)/2};
}
