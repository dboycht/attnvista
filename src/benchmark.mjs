import {BOS, EOS, CONFIG, createSession, distribution, random, sample, tokenizer} from './model.mjs';
import {createBpeTokenizer} from './bpe.mjs';

export const BENCHMARK_LIMITS = Object.freeze({prefix:CONFIG.context-2, generated:10, repeats:12, text:2000, warmups:2});

export function snapshotModel(model) {
  const {tokens,...weights} = model;
  return {weights, tokenizer:tokens.kind === 'byte-bpe' ? {kind:tokens.kind,merges:tokens.merges} : {kind:tokens.kind,chars:tokens.chars}};
}

export function restoreModel({weights,tokenizer:spec}) {
  return {...weights,tokens:spec.kind === 'byte-bpe' ? createBpeTokenizer(spec.merges) : tokenizer(spec.chars)};
}

export function stepCost(length, decode) {
  const headLayers = CONFIG.layers*CONFIG.heads;
  const full = length*(length+1)/2;
  return {cachedPositions:decode ? 1 : length, fullPositions:length,
    cachedDots:(decode ? length : full)*headLayers, fullDots:full*headLayers,
    kvBytes:length*CONFIG.layers*CONFIG.width*2*Float64Array.BYTES_PER_ELEMENT};
}

function prefill(model,ids,settings) {
  const session = createSession(model,settings);
  let prediction;
  for (const id of ids) prediction = session.append(id);
  return {session,prediction};
}

export function planBenchmark(model, {text,prefix,generated,repeats,settings = {}}) {
  const inside = (n,max) => Number.isInteger(n) && n >= 1 && n <= max;
  if (typeof text !== 'string' || text.length > BENCHMARK_LIMITS.text || !inside(prefix,BENCHMARK_LIMITS.prefix) ||
      !inside(generated,BENCHMARK_LIMITS.generated) || !inside(repeats,BENCHMARK_LIMITS.repeats)) {
    throw new RangeError('请检查前缀、生成词元数、重复次数和输入长度。');
  }
  const encoded = model.tokens.encode(text);
  const ids = [BOS,...encoded.slice(0,prefix)];
  const prefixIds = [...ids];
  const {session,prediction} = prefill(model,ids,settings);
  const next = random(settings.seed ?? 42);
  const points = [];
  let current = prediction;
  let reason = 'limit';
  for (let i = 0; i < generated; i++) {
    const choice = sample(distribution(current.logits,settings),next());
    points.push({phase:i ? 'decode' : 'prefill',input:i ? ids.at(-1) : null,token:choice.id,label:model.tokens.label(choice.id),
      length:ids.length,cost:stepCost(ids.length,i > 0),reference:current.logits});
    if (choice.id === EOS) { reason = 'eos'; break; }
    if (ids.length === CONFIG.context) { reason = 'context'; break; }
    if (i+1 < generated) { ids.push(choice.id); current = session.append(choice.id); }
  }
  return {prefixIds,prefixText:model.tokens.decode(prefixIds),available:encoded.length,generatedText:model.tokens.decode(points.map(({token}) => token)),points,reason};
}

export function quantile(samples,fraction) {
  if (!samples.length) return null;
  const sorted = [...samples].sort((a,b) => a-b);
  const index = (sorted.length-1)*fraction;
  const low = Math.floor(index);
  return sorted[low] + (sorted[Math.ceil(index)]-sorted[low])*(index-low);
}

function distributionOf(samples) {
  return {samples,median:quantile(samples,.5),p25:quantile(samples,.25),p75:quantile(samples,.75)};
}

const maxDelta = (a,b) => a.reduce((max,value,i) => Math.max(max,Math.abs(value-b[i])),0);

export function* benchmarkSteps(model, config, now = () => performance.now()) {
  const {repeats,settings} = config;
  const workload = planBenchmark(model,config);
  const points = workload.points.map(({reference,...point}) => ({...point,maxDelta:0,cached:[],full:[]}));
  const plan = {...workload,points:points.map(({cached,full,maxDelta:delta,...point}) => point),warmups:BENCHMARK_LIMITS.warmups,repeats};
  yield {type:'plan',plan};
  for (let repeat = -BENCHMARK_LIMITS.warmups; repeat < repeats; repeat++) {
    const ids = [...plan.prefixIds];
    let cache;
    for (const [i,point] of points.entries()) {
      if (i) ids.push(point.input);
      const timed = (useCache) => {
        const before = now();
        let prediction;
        if (useCache && i) prediction = cache.append(point.input);
        else {
          const rebuilt = prefill(model,ids,settings);
          if (useCache) cache = rebuilt.session;
          prediction = rebuilt.prediction;
        }
        return {elapsed:now()-before,logits:prediction.logits};
      };
      const cachedFirst = (repeat+i)%2 === 0;
      const first = timed(cachedFirst);
      const second = timed(!cachedFirst);
      const [cached,full] = cachedFirst ? [first,second] : [second,first];
      point.maxDelta = Math.max(point.maxDelta,maxDelta(cached.logits,full.logits),maxDelta(cached.logits,workload.points[i].reference));
      if (!Number.isFinite(point.maxDelta)) throw new Error('Logit 出现非有限数值。');
      if (repeat >= 0) {
        point.cached.push(cached.elapsed);
        point.full.push(full.elapsed);
      }
      yield {type:'progress',complete:(repeat+BENCHMARK_LIMITS.warmups)*points.length+i+1,
        total:(repeats+BENCHMARK_LIMITS.warmups)*points.length,warming:repeat<0};
    }
  }
  const decode = points.slice(1);
  const summary = (path) => {
    const totals = Array.from({length:repeats},(_,i) => decode.reduce((sum,point) => sum+point[path][i],0));
    const median = decode.length ? quantile(totals,.5) : null;
    return {prefill:distributionOf(points[0][path]),decode:decode.length ? distributionOf(totals) : null,
      tokensPerSecond:median > 0 ? 1000*decode.length/median : null};
  };
  return {...plan,maxDelta:Math.max(...points.map((point) => point.maxDelta)),cached:summary('cached'),full:summary('full'),
    points:points.map((point) => ({...point,cached:distributionOf(point.cached),full:distributionOf(point.full)}))};
}
