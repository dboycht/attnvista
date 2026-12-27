export const ROUTED_EXPERTS = 2;

export function createRoutingStats(layers, experts) {
  return Array.from({length:layers},() => ({tokens:0,
    counts:Array(experts).fill(0), gates:Array(experts).fill(0), probabilities:Array(experts).fill(0)}));
}

export function collectRouting(stats, trace) {
  trace.layers.forEach(({rows},i) => {
    const layer = stats[i];
    for (const {ffn} of rows) {
      layer.tokens++;
      for (const {expert,weight} of ffn.runs) {
        layer.counts[expert]++;
        layer.gates[expert] += weight;
      }
      ffn.routerProbabilities.forEach((probability,expert) => { layer.probabilities[expert] += probability; });
    }
  });
  return stats;
}

export function summarizeRouting(stats) {
  const layers = stats.map(({tokens,counts,gates,probabilities}) => ({tokens,counts:[...counts],
    gateShare:gates.map((gate) => gate/tokens),
    meanProbability:probabilities.map((probability) => probability/tokens),
    assignmentShare:counts.map((count) => count/(tokens*ROUTED_EXPERTS))}));
  const aux = layers.reduce((sum,{meanProbability,assignmentShare}) => sum +
    assignmentShare.reduce((layer,share,i) => layer + share*meanProbability[i],0)*assignmentShare.length,0)/layers.length;
  return {layers,aux};
}

export function validRouting(value, layers, experts, tokens) {
  if (!value || !Array.isArray(value.layers) || value.layers.length !== layers || !Number.isFinite(value.aux) || value.aux < 0 || value.aux > experts + 1e-12) return false;
  const valid = value.layers.every((layer) => {
    if (!layer || layer.tokens !== tokens || !Array.isArray(layer.counts) || layer.counts.length !== experts ||
        !layer.counts.every((count) => Number.isInteger(count) && count >= 0 && count <= tokens) ||
        layer.counts.reduce((sum,count) => sum+count,0) !== tokens*ROUTED_EXPERTS) return false;
    const distributions = ['gateShare','meanProbability','assignmentShare'].every((key) => Array.isArray(layer[key]) &&
      layer[key].length === experts && layer[key].every((n) => Number.isFinite(n) && n >= 0 && n <= 1+1e-12) &&
      Math.abs(layer[key].reduce((sum,n) => sum+n,0)-1) <= 1e-10);
    return distributions && layer.counts.every((count,i) =>
      Math.abs(layer.assignmentShare[i]-count/(tokens*ROUTED_EXPERTS)) < 1e-10 && layer.gateShare[i] <= count/tokens+1e-10);
  });
  if (!valid) return false;
  const aux = value.layers.reduce((total,{assignmentShare,meanProbability}) =>
    total + experts*assignmentShare.reduce((sum,share,i) => sum+share*meanProbability[i],0),0)/layers;
  return Math.abs(value.aux-aux) < 1e-10;
}

export function validTrainingAssignments(value,layers,experts,tokens) {
  return Array.isArray(value) && value.length === layers && value.every((counts) =>
    Array.isArray(counts) && counts.length === experts && counts.every((count) => Number.isInteger(count) && count >= 0 && count <= tokens) &&
    counts.reduce((sum,count) => sum+count,0) === tokens*ROUTED_EXPERTS);
}
