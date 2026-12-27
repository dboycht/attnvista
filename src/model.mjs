import {BYTE_START, MERGE_START, createBpeTokenizer} from './bpe.mjs';
import {ROUTED_EXPERTS} from './moe.mjs';

export const CONFIG = Object.freeze({width: 24, heads: 3, layers: 2, hidden: 48, experts: 3, context: 48});
export const BOS = 0;
export const EOS = 1;
export const BACKBONE_SEED = 271828;
const BYTE = BYTE_START;
const FIRST_CHAR = MERGE_START;
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8',{ignoreBOM:true});

export function vocabulary(corpus) {
  const printable = Array.from({length: 95}, (_, i) => String.fromCharCode(32 + i));
  return [...new Set([...printable, ...corpus.join('')])];
}

export function tokenizer(chars) {
  const ids = new Map(chars.map((char, index) => [char, index + FIRST_CHAR]));
  const encode = (input) => Array.from(input).flatMap((char) =>
    ids.has(char) ? [ids.get(char)] : Array.from(encoder.encode(char), (byte) => byte + BYTE));
  const label = (id) => {
    if (id === BOS) return 'BOS';
    if (id === EOS) return 'EOS';
    if (id < FIRST_CHAR) return `0x${(id - BYTE).toString(16).padStart(2, '0').toUpperCase()}`;
    return chars[id - FIRST_CHAR] === ' ' ? '\u2423' : chars[id - FIRST_CHAR];
  };
  const decode = (tokens) => {
    let result = '';
    let bytes = [];
    for (const id of [...tokens, EOS]) {
      if (id >= BYTE && id < FIRST_CHAR) {
        bytes.push(id - BYTE);
        continue;
      }
      result += decoder.decode(Uint8Array.from(bytes));
      bytes = [];
      if (id >= FIRST_CHAR) result += chars[id - FIRST_CHAR];
    }
    return result;
  };
  return {kind:'characters',chars:[...chars],encode,decode,label,size:FIRST_CHAR+chars.length};
}

export function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function dot(a, b) {
  return a.reduce((sum, value, i) => sum + value * b[i], 0);
}

export function softmax(values) {
  const max = Math.max(...values);
  if (max === -Infinity) return values.map(() => 0);
  const weights = values.map((value) => Math.exp(value - max));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((value) => value / sum);
}

const add = (a, b) => a.map((value, i) => value + b[i]);
const project = (matrix, input) => matrix.map((row) => dot(input, row));
export const GELU_SCALE = Math.sqrt(2 / Math.PI);
export const GELU_CUBIC = 0.044715;
const gelu = (x) => 0.5 * x * (1 + Math.tanh(GELU_SCALE * (x + GELU_CUBIC * x ** 3)));
function norm(input, affine) {
  const mean = input.reduce((sum, x) => sum + x, 0) / input.length;
  const centered = input.map((x) => x - mean);
  const scale = Math.sqrt(dot(centered, centered) / input.length + 1e-5);
  const standard = centered.map((x) => x / scale);
  const value = affine ? standard.map((x, i) => x * affine.gain[i] + affine.bias[i]) : standard;
  return {standard, scale, value};
}

export function rotate(input, position) {
  const result = [...input];
  for (let i = 0; i < input.length; i += 2) {
    const angle = position / 10000 ** (i / input.length);
    result[i] = input[i] * Math.cos(angle) - input[i + 1] * Math.sin(angle);
    result[i + 1] = input[i] * Math.sin(angle) + input[i + 1] * Math.cos(angle);
  }
  return result;
}

export function positionalVector(position) {
  return Array.from({length: CONFIG.width}, (_, i) => {
    const phase = position / 10000 ** (2 * Math.floor(i / 2) / CONFIG.width);
    return 0.35 * (i % 2 ? Math.cos(phase) : Math.sin(phase));
  });
}

export function createModel(vocabularySpec, readout, initializationSeed = BACKBONE_SEED) {
  const tokens = Array.isArray(vocabularySpec) ? tokenizer(vocabularySpec) : createBpeTokenizer(vocabularySpec.merges);
  const {width, hidden, layers, experts} = CONFIG;
  const next = random(initializationSeed);
  const matrix = (rows, cols, gain) => Array.from({length: rows}, () =>
    Array.from({length: cols}, () => (2 * next() - 1) * gain / Math.sqrt(cols)));
  const expert = () => ({up: matrix(hidden, width, 1.6), down: matrix(width, hidden, 1.1)});
  const embedding = matrix(tokens.size, width, 5);
  const blocks = Array.from({length: layers}, () => ({
    query: matrix(width, width, 2), key: matrix(width, width, 2), value: matrix(width, width, 1.6),
    output: matrix(width, width, 1.35), dense: expert(), router: matrix(experts, width, 2),
    experts: Array.from({length: experts}, expert)
  }));
  const output = readout ?? matrix(tokens.size, width + 1, 0.12);
  const perLayer = 4 * width ** 2 + experts * width + (1 + experts) * 2 * width * hidden;
  const size = tokens.size * (2 * width + 1) + layers * perLayer;
  return {tokens, embedding, blocks, output, size};
}

export function attentionRow(query, keys, values, position) {
  const scores = keys.map((key, i) => i <= position ? dot(query, key) / Math.sqrt(query.length) : -Infinity);
  const weights = softmax(scores);
  const output = query.map((_, i) => weights.reduce((sum, weight, j) => sum + weight * values[j][i], 0));
  return {scores, weights, output};
}

function feedForward(block, input, mode) {
  if (mode !== 'moe') {
    const pre = project(block.dense.up, input);
    const active = pre.map(gelu);
    return {pre, active, output: project(block.dense.down, active)};
  }
  const routerLogits = project(block.router, input);
  const ranks = routerLogits.map((_, i) => i).sort((a, b) => routerLogits[b] - routerLogits[a] || a-b);
  const selected = ranks.slice(0, ROUTED_EXPERTS);
  const mixture = softmax(selected.map((i) => routerLogits[i]));
  const runs = selected.map((expert, i) => {
    const pre = project(block.experts[expert].up, input);
    const active = pre.map(gelu);
    return {expert, weight: mixture[i], pre, active, output: project(block.experts[expert].down, active)};
  });
  const output = input.map((_, i) => runs.reduce((sum, run) => sum + run.weight * run.output[i], 0));
  return {routerLogits, routerProbabilities: softmax(routerLogits), runs, output};
}

export function createSession(model, options = {}) {
  const positionMode = options.position ?? 'rope';
  const mode = options.mode ?? model.trainedMode ?? 'dense';
  const {heads, width, context} = CONFIG;
  const headSize = width / heads;
  const embeddings = [];
  const layers = model.blocks.map(() => ({rows: [], keys: [], values: []}));
  const ids = [];

  function append(id) {
    const position = ids.length;
    if (position >= context) throw new RangeError(`Context limit: ${context}`);
    if (!Number.isInteger(id) || id < 0 || id >= model.tokens.size) throw new RangeError('Invalid token');
    ids.push(id);
    const token = model.embedding[id];
    const positional = positionalVector(position);
    let stream = positionMode === 'absolute' ? add(token, positional) : token;
    embeddings.push({token, positional, input: stream});
    for (const [index, block] of model.blocks.entries()) {
      const layer = layers[index];
      const input = stream;
      const attentionNorm = norm(input, block.normAttention);
      const normalized = attentionNorm.value;
      const query = project(block.query, normalized);
      const key = project(block.key, normalized);
      const value = project(block.value, normalized);
      const split = (vector) => Array.from({length: heads}, (_, h) =>
        vector.slice(h * headSize, (h + 1) * headSize));
      const q = split(query);
      const k = split(key);
      const v = split(value);
      const transform = (vector) => positionMode === 'rope' ? rotate(vector, position) : vector;
      const queries = q.map(transform);
      const keys = k.map(transform);
      layer.keys.push(keys);
      layer.values.push(v);
      const attention = queries.map((head, h) => attentionRow(head,
        layer.keys.map((row) => row[h]), layer.values.map((row) => row[h]), position));
      const ablated = options.ablation?.layer === index ? options.ablation.head : null;
      const attentionOutput = project(block.output, attention.flatMap(({output}, h) =>
        h === ablated ? output.map(() => 0) : output));
      const residual = add(input, attentionOutput);
      const ffnNorm = norm(residual, block.normFfn);
      const ffnInput = ffnNorm.value;
      const ffn = feedForward(block, ffnInput, mode);
      stream = add(residual, ffn.output);
      layer.rows.push({input, attentionNorm, q, k, v, queries, keys, attention, attentionOutput, residual, ffnNorm, ffnInput, ffn, output: stream});
    }
    const finalNorm = norm(stream, model.normOutput);
    const features = [...finalNorm.value, 1];
    return {features, finalNorm, logits: project(model.output, features)};
  }

  function trace(next) {
    return {
      ids: [...ids], embeddings: [...embeddings], features: next.features, logits: next.logits,
      layers: layers.map((layer) => ({rows: [...layer.rows], keys: [...layer.keys], values: [...layer.values]}))
    };
  }
  return {append, trace};
}

export function forward(model, ids, options) {
  if (!ids.length) throw new RangeError('At least one token is required');
  const session = createSession(model, options);
  let next;
  for (const id of ids) next = session.append(id);
  return session.trace(next);
}

export function distribution(logits, {strategy = 'sample', temperature = 1, topK = 0, topP = 1} = {}) {
  const ranked = logits.map((logit, id) => ({id, logit})).filter(({id}) => id !== BOS)
    .sort((a, b) => b.logit - a.logit || a.id - b.id);
  const candidates = ranked.slice(0, strategy === 'greedy' ? 1 : topK || ranked.length);
  const initial = softmax(candidates.map(({logit}) => logit / temperature));
  let cumulative = 0;
  const retained = candidates.filter((_, index) => {
    const include = index === 0 || cumulative < topP;
    cumulative += initial[index];
    return include;
  });
  const weights = softmax(retained.map(({logit}) => logit / temperature));
  const probabilities = new Map(retained.map(({id}, i) => [id, weights[i]]));
  return ranked.map((item) => ({...item, probability: probabilities.get(item.id) ?? 0}));
}

export function sample(ranked, draw) {
  const available = ranked.filter(({probability}) => probability > 0);
  let cumulative = 0;
  for (const item of available) {
    cumulative += item.probability;
    if (draw < cumulative) return item;
  }
  return available.at(-1);
}

export function compareConfigurations(model, ids, configA, configB, seed) {
  const draw = random(seed)();
  const evaluate = (options) => {
    const trace = forward(model, ids, options);
    const ranked = distribution(trace.logits, options);
    return {trace, ranked, choice:sample(ranked, draw)};
  };
  const a = evaluate(configA);
  const b = evaluate(configB);
  const index = (ranked) => new Map(ranked.map(({id, probability}) => [id, probability]));
  const probabilitiesA = index(a.ranked);
  const probabilitiesB = index(b.ranked);
  const rows = a.trace.logits.map((logitA, id) => {
    const logitB = b.trace.logits[id];
    const probabilityA = probabilitiesA.get(id) ?? 0;
    const probabilityB = probabilitiesB.get(id) ?? 0;
    return {id, logitA, logitB, probabilityA, probabilityB,
      logitDelta:logitB-logitA, probabilityDelta:probabilityB-probabilityA};
  });
  const maxLogitDelta = Math.max(...rows.map(({logitDelta}) => Math.abs(logitDelta)));
  const totalVariation = rows.reduce((sum, {probabilityDelta}) => sum + Math.abs(probabilityDelta), 0) / 2;
  return {a, b, draw, rows, maxLogitDelta, totalVariation};
}

export function generate(model, prompt, settings = {}) {
  const encoded = model.tokens.encode(prompt);
  const maxNew = settings.maxNew ?? 8;
  if (encoded.length > CONFIG.context - 2) throw new RangeError(`Prompt limit: ${CONFIG.context - 2} tokens`);
  const ids = [BOS, ...encoded];
  const nextRandom = random(settings.seed ?? 42);
  const frames = [];
  const cached = settings.cache ? createSession(model, settings) : null;
  let next;
  if (cached) for (const id of ids) next = cached.append(id);
  for (let i = 0; i < maxNew && ids.length <= CONFIG.context; i++) {
    const trace = cached ? cached.trace(next) : forward(model, ids, settings);
    const ranked = distribution(trace.logits, settings);
    const draw = nextRandom();
    const choice = sample(ranked, draw);
    const count = ids.length;
    frames.push({trace, ranked, choice, draw, queries: cached && i > 0 ? 1 : count,
      pairs: cached && i > 0 ? count : count * (count + 1) / 2});
    if (choice.id === EOS || count === CONFIG.context) break;
    ids.push(choice.id);
    if (cached && i + 1 < maxNew) next = cached.append(choice.id);
  }
  return frames;
}

export function serializeExperiment(record) {
  return JSON.stringify({schemaVersion:1, ...record}, (_, value) => {
    if (value === Infinity) return 'Infinity';
    if (value === -Infinity) return '-Infinity';
    if (Number.isNaN(value)) return 'NaN';
    return value;
  }, 2) + '\n';
}
