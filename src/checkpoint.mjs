import {BACKBONE_SEED, CONFIG, createModel} from './model.mjs';

export const CHECKPOINT_VERSION = 1;
export const BPE_CHECKPOINT_VERSION = 2;
export const ARCHITECTURE_ID = 'attnvista-dense-rope-24x2';

function affine() {
  return {gain:Array(CONFIG.width).fill(1), bias:Array(CONFIG.width).fill(0)};
}

export function createTrainableModel(vocabularySpec, initializationSeed = BACKBONE_SEED) {
  const model = createModel(vocabularySpec,undefined,initializationSeed);
  for (const block of model.blocks) {
    block.normAttention = affine();
    block.normFfn = affine();
  }
  model.normOutput = affine();
  model.size += (2 * CONFIG.layers + 1) * 2 * CONFIG.width;
  return model;
}

export function denseParameters(model) {
  return {
    embedding:model.embedding,
    output:model.output,
    normOutput:model.normOutput,
    blocks:model.blocks.map(({query,key,value,output,dense,normAttention,normFfn}) =>
      ({query,key,value,output,dense,normAttention,normFfn}))
  };
}

export function parameterCount(value) {
  return typeof value === 'number' ? 1 : Object.values(value).reduce((sum, child) => sum + parameterCount(child), 0);
}

function assignTensor(target, source, path) {
  if (!source || typeof source !== 'object' || Array.isArray(target) !== Array.isArray(source)) {
    throw new TypeError(`Invalid tensor: ${path}`);
  }
  const keys = Object.keys(target);
  if (Object.keys(source).length !== keys.length) throw new TypeError(`Invalid shape: ${path}`);
  for (const key of keys) {
    if (typeof target[key] === 'number') {
      if (!Number.isFinite(source[key]) || Math.abs(source[key]) > 64) throw new TypeError(`Invalid weight: ${path}.${key}`);
      target[key] = source[key];
    } else assignTensor(target[key],source[key],`${path}.${key}`);
  }
}

export function validateReport(report) {
  if (!report || !Array.isArray(report.history) || report.history.length < 2 || report.history.length > 128 || !Number.isInteger(report.selectedEpoch) ||
      !Number.isInteger(report.shuffleSeed) || report.shuffleSeed < 0 || report.shuffleSeed > 4294967295 ||
      !Number.isFinite(report.learningRate) || report.learningRate <= 0 ||
      !['trainSentences','validationSentences','trainTokens','validationTokens','batchSize'].every((key) => Number.isInteger(report[key]) && report[key] > 0)) {
    throw new TypeError('Invalid training report');
  }
  for (const [i, point] of report.history.entries()) {
    if (point?.epoch !== i || ![point.train,point.validation].every((value) => Number.isFinite(value) && value >= 0)) {
      throw new TypeError(`Invalid training history at epoch ${i}`);
    }
  }
  if (!report.history[report.selectedEpoch]) throw new TypeError('Invalid selected epoch');
}

export function loadCheckpoint(payload) {
  if (![CHECKPOINT_VERSION,BPE_CHECKPOINT_VERSION].includes(payload?.schemaVersion) || payload.architecture !== ARCHITECTURE_ID ||
      !Number.isInteger(payload.initializationSeed) || payload.initializationSeed < 0 || payload.initializationSeed > 4294967295) {
    throw new TypeError('Unsupported AttnVista checkpoint');
  }
  let spec;
  if (payload.schemaVersion === CHECKPOINT_VERSION) {
    const chars = payload.chars;
    if (!Array.isArray(chars) || !chars.length || chars.length > 2048 || new Set(chars).size !== chars.length ||
        !chars.every((char) => typeof char === 'string' && Array.from(char).length === 1)) {
      throw new TypeError('Invalid checkpoint vocabulary');
    }
    spec = chars;
  } else {
    if (payload.tokenizer?.kind !== 'byte-bpe') throw new TypeError('Invalid checkpoint tokenizer');
    spec = payload.tokenizer;
  }
  validateReport(payload.report);
  const model = createTrainableModel(spec,payload.initializationSeed);
  assignTensor(denseParameters(model),payload.parameters,'parameters');
  return {model,report:payload.report};
}
