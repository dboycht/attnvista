export const BYTE_START = 2;
export const MERGE_START = BYTE_START + 256;
export const BPE_LIMITS = Object.freeze({bytes:12000, lines:160, merges:96, tokenBytes:64, preview:1600,minFrequency:100});
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8',{ignoreBOM:true});
const strictDecoder = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
const hex = (value) => value.toString(16).toUpperCase().padStart(2,'0');
const bytesToIds = (text) => Array.from(encoder.encode(text),(byte) => byte + BYTE_START);
const isNewline = (text) => text === '\r' || text === '\n' || text === '\r\n';

export function applyPair(ids, left, right, id) {
  const output = [];
  let replacements = 0;
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === left && ids[i+1] === right) {
      output.push(id);
      replacements++;
      i++;
    } else output.push(ids[i]);
  }
  return {ids:output,replacements};
}

function baseVocabulary() {
  return [[],[],...Array.from({length:256},(_,byte) => [byte])];
}

function mergeBytes(vocabulary, pair) {
  if (!Array.isArray(pair) || pair.length !== 2 || pair.some((id) => !Number.isInteger(id) || id < BYTE_START || id >= vocabulary.length)) {
    throw new TypeError('Invalid BPE merge ID');
  }
  const bytes = [...vocabulary[pair[0]],...vocabulary[pair[1]]];
  if (bytes.length > BPE_LIMITS.tokenBytes || bytes.includes(10) || bytes.includes(13)) {
    throw new TypeError('Invalid BPE byte length or line break');
  }
  return bytes;
}

export function createBpeTokenizer(merges) {
  if (!Array.isArray(merges) || merges.length > BPE_LIMITS.merges) throw new TypeError('Invalid BPE merge table');
  const vocabulary = baseVocabulary();
  const seen = new Set();
  for (const pair of merges) {
    const bytes = mergeBytes(vocabulary,pair);
    const key = `${pair[0]}:${pair[1]}`;
    if (seen.has(key)) throw new TypeError('Duplicate BPE merge');
    seen.add(key);
    vocabulary.push(bytes);
  }
  const rules = merges.map((pair) => [...pair]);
  const encode = (text) => text.split(/(\r\n|\r|\n)/).flatMap((segment) => {
    let ids = bytesToIds(segment);
    if (!isNewline(segment)) {
      for (const [index,[left,right]] of rules.entries()) ids = applyPair(ids,left,right,MERGE_START+index).ids;
    }
    return ids;
  });
  const decode = (ids) => decoder.decode(Uint8Array.from(ids.flatMap((id) => {
    if (!vocabulary[id]) throw new RangeError('Invalid BPE token ID');
    return vocabulary[id];
  })));
  const describe = (id) => {
    const bytes = vocabulary[id];
    if (!bytes) throw new RangeError('Invalid BPE token ID');
    if (id < BYTE_START) return {id,bytes:[],hex:'',text:null,label:id === 0 ? 'BOS' : 'EOS'};
    let text = null;
    try { text = strictDecoder.decode(Uint8Array.from(bytes)); } catch { /* Partial UTF-8 sequences stay in hex. */ }
    const hexBytes = bytes.map(hex).join(' ');
    const display = text?.replaceAll(' ','␣').replaceAll('\r','␍').replaceAll('\n','↵').replaceAll('\t','⇥');
    const visible = display?.replaceAll('\u200D','');
    const label = visible && !/\p{C}/u.test(visible) ? display : `0x${bytes.map(hex).join('·')}`;
    return {id,bytes:[...bytes],hex:hexBytes,text,label};
  };
  const labels = new Map();
  const label = (id) => {
    if (!labels.has(id)) labels.set(id,describe(id).label);
    return labels.get(id);
  };
  return {kind:'byte-bpe', merges:rules, size:vocabulary.length, encode,decode,describe,label};
}

export function rankPairs(sequences, vocabulary) {
  const frequency = new Map();
  const size = vocabulary.length;
  for (const ids of sequences) {
    for (let i = 1; i < ids.length; i++) {
      const key = ids[i-1]*size+ids[i];
      frequency.set(key,(frequency.get(key) ?? 0)+1);
    }
  }
  return Array.from(frequency,([key,count]) => {
    const left = Math.floor(key/size);
    const right = key%size;
    return {left,right,count,eligible:vocabulary[left].length+vocabulary[right].length <= BPE_LIMITS.tokenBytes};
  }).sort((a,b) => b.count-a.count || a.left-b.left || a.right-b.right);
}

export function trainBpe(text, {merges = 40, budget = MERGE_START+40, minFrequency = 2} = {}) {
  if (!Number.isInteger(merges) || merges < 0 || merges > BPE_LIMITS.merges || !Number.isInteger(budget) ||
      budget < MERGE_START || budget > MERGE_START+BPE_LIMITS.merges || !Number.isInteger(minFrequency) ||
      minFrequency < 1 || minFrequency > BPE_LIMITS.minFrequency) throw new RangeError('合并次数、词表预算或最小频次超出范围。');
  if (typeof text !== 'string' || text.length > BPE_LIMITS.bytes) throw new RangeError('语料最多 12,000 个 UTF-8 字节。');
  const input = encoder.encode(text);
  if (input.length > BPE_LIMITS.bytes) throw new RangeError('语料最多 12,000 个 UTF-8 字节。');
  const lines = text.split(/\r\n|\r|\n/);
  if (lines.length > BPE_LIMITS.lines) throw new RangeError('语料最多 160 行。');
  let sequences = lines.map(bytesToIds);
  if (sequences.every((ids) => ids.length === 0)) throw new RangeError('请输入至少一个字节的非换行语料。');
  const vocab = baseVocabulary();
  const frames = [{sequences, applied:null}];
  const rules = [];
  const limit = Math.min(merges,budget-MERGE_START);
  let reason = limit === merges ? 'merges' : 'budget';
  for (let i = 0; i < limit; i++) {
    const candidate = rankPairs(sequences,vocab).find(({eligible}) => eligible);
    if (!candidate || candidate.count < minFrequency) {
      reason = candidate ? 'frequency' : 'pairs';
      break;
    }
    const {left,right,count} = candidate;
    const id = vocab.length;
    vocab.push(mergeBytes(vocab,[left,right]));
    rules.push([left,right]);
    let replacements = 0;
    sequences = sequences.map((ids) => {
      const merged = applyPair(ids,left,right,id);
      replacements += merged.replacements;
      return merged.ids;
    });
    frames.push({sequences,applied:{left,right,id,count,replacements}});
  }
  return {lines, inputBytes:input.length, frames, rules, reason, vocabulary:vocab};
}
