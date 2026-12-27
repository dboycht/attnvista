import {CONFIG, random, vocabulary} from './model.mjs';
import {createTrainableModel, pathScale} from './checkpoint.mjs';
import {shuffled, trainingExample} from '../tools/dense-training.mjs';
import {MERGE_START, trainBpe} from './bpe.mjs';

export const JOB_LIMITS = Object.freeze({characters:5000, sentences:120, minimum:8, tokens:2400, vocabulary:768,
  epochs:30, batch:12, learningRate:0.03});
export const JOB_DEFAULTS = Object.freeze({seed:84527, learningRate:0.003, epochs:12, batchSize:4, validationPercent:20});
export const TOKENIZER_DEFAULTS = Object.freeze({tokenizerKind:'characters',bpeMerges:32,bpeBudget:290,bpeMinFrequency:2});
export const FFN_DEFAULTS = Object.freeze({mode:'dense',auxWeight:0.05});

export function prepareJob(text, settings) {
  const {seed,learningRate,epochs,batchSize,validationPercent} = settings;
  const mode = settings.mode ?? FFN_DEFAULTS.mode;
  const auxWeight = mode === 'moe' ? settings.auxWeight ?? FFN_DEFAULTS.auxWeight : 0;
  const validInteger = (value,min,max) => Number.isInteger(value) && value >= min && value <= max;
  if (!validInteger(seed,0,4294967295) || !validInteger(epochs,1,JOB_LIMITS.epochs) ||
      !validInteger(batchSize,1,JOB_LIMITS.batch) || !validInteger(validationPercent,10,40) ||
      !Number.isFinite(learningRate) || learningRate < 0.0001 || learningRate > JOB_LIMITS.learningRate) {
    throw new RangeError('请检查种子、学习率、轮次、批大小及验证比例的范围。');
  }
  if (!['dense','moe'].includes(mode) || !Number.isFinite(auxWeight) || auxWeight < 0 || auxWeight > 0.5) {
    throw new RangeError('请选择 Dense 或 Top-2 MoE，并把负载均衡系数设在 0 至 0.5 之间。');
  }
  if (typeof text !== 'string' || text.length > JOB_LIMITS.characters) throw new RangeError('语料最多 5,000 个输入字符。');
  const unique = new Map();
  text.split(/\r?\n/).forEach((line,index) => {
    const sentence = line.trim();
    if (sentence && !unique.has(sentence)) unique.set(sentence,index+1);
  });
  if (!validInteger(unique.size,JOB_LIMITS.minimum,JOB_LIMITS.sentences)) {
    throw new RangeError('每行一条独立句子。去重并跳过空行后，需要 8 至 120 条。');
  }
  const order = shuffled([...unique.keys()],random(seed));
  const validationCount = Math.max(2,Math.ceil(order.length*validationPercent/100));
  const trainSentences = order.slice(validationCount);
  const validationSentences = order.slice(0,validationCount);
  const tokenizerKind = settings.tokenizerKind ?? TOKENIZER_DEFAULTS.tokenizerKind;
  let spec;
  if (tokenizerKind === 'byte-bpe') {
    const {bpeMerges,bpeBudget,bpeMinFrequency} = {...TOKENIZER_DEFAULTS,...settings};
    const trained = trainBpe(trainSentences.join('\n'),{merges:bpeMerges,budget:bpeBudget,minFrequency:bpeMinFrequency});
    spec = {kind:'byte-bpe',merges:trained.rules};
  } else if (tokenizerKind === 'characters') {
    spec = vocabulary(trainSentences);
    if (spec.length+MERGE_START > JOB_LIMITS.vocabulary) throw new RangeError('训练词表超过 768 个词元，请减少不同字符。');
  } else throw new RangeError('请使用字符回退或 Byte-level BPE 分词。');
  const model = createTrainableModel(spec,seed,mode);
  const encode = (sentence) => {
    if (model.tokens.encode(sentence).length + 1 > CONFIG.context) {
      throw new RangeError(`第 ${unique.get(sentence)} 行超过 ${CONFIG.context-1} 个词元。请缩短该行。`);
    }
    return trainingExample(model,sentence);
  };
  const train = trainSentences.map(encode);
  const validation = validationSentences.map(encode);
  const count = (set) => set.reduce((total,{target}) => total+target.length,0);
  const trainTokens = count(train);
  const validationTokens = count(validation);
  if (trainTokens + validationTokens > JOB_LIMITS.tokens) throw new RangeError('训练与验证合计最多 2,400 个预测目标，请缩短语料。');
  const tokenizerCheckpoint = Array.isArray(spec) ? {chars:spec} : {tokenizer:spec};
  const {parameters,active} = pathScale(model,mode);
  return {model,...tokenizerCheckpoint,train,validation,trainSentences,validationSentences,
    report:{sources:['local-corpus'],shuffleSeed:seed,batchSize,learningRate,validationPercent,
      tokenizerKind,mode,auxWeight,
      trainSentences:train.length,validationSentences:validation.length,trainTokens,validationTokens},
    scale:{vocabulary:model.tokens.size,trainedParameters:parameters,activeParameters:active}};
}
