// Evaluates retrieval quality (recall@k / precision@k / MRR) over a golden set.
// Run: npm run eval
import { Retriever, HashEmbedder, rerank, type Doc } from "../src/rag";

const docs: Doc[] = [
  { id: "d1", text: "RAGは検索拡張生成。外部知識を検索してLLMの回答に根拠を与える。" },
  { id: "d2", text: "chunkサイズとoverlapは検索の再現率に影響する重要なパラメータ。" },
  { id: "d3", text: "rerankはdense検索の結果をキーワード一致で並べ替え精度を上げる。" },
  { id: "d4", text: "MCPはAIからツールやデータソースへ安全にアクセスする標準。" },
  { id: "d5", text: "evalにはgolden datasetとrecall/precisionの継続計測が必要。" },
  // distractor: 語彙の繰り返しで dense(bag-of-words) を惑わすが、クエリの主要語を含まない。
  // → dense-only では上位に紛れ込むが、keyword rerank で正解が押し上げられることを示す。
  { id: "x6", text: "精度 精度 精度 精度 結果 結果 並べ替え 改善 効果 効果 効果" },
  { id: "x7", text: "再現率 再現率 再現率 再現率 検索 検索 影響 影響 重要 パラメータ" },
];

const golden: { q: string; relevant: string[] }[] = [
  { q: "rerank 並べ替え 精度", relevant: ["d3"] },
  { q: "chunk overlap 再現率", relevant: ["d2"] },
  { q: "RAG とは 根拠 検索拡張", relevant: ["d1"] },
  { q: "eval golden recall 計測", relevant: ["d5"] },
];

const recallAtK = (got: string[], rel: string[], k: number) => {
  const top = new Set(got.slice(0, k));
  return rel.filter((r) => top.has(r)).length / rel.length;
};
const precisionAtK = (got: string[], rel: string[], k: number) =>
  got.slice(0, k).filter((d) => rel.includes(d)).length / k;
const reciprocalRank = (got: string[], rel: string[]) => {
  const i = got.findIndex((d) => rel.includes(d));
  return i < 0 ? 0 : 1 / (i + 1);
};
const dedupe = (a: string[]) => [...new Set(a)];

async function run(useRerank: boolean) {
  const r = new Retriever(new HashEmbedder());
  await r.index(docs, { chunkSize: 120, overlap: 30 });
  let recall = 0, precision = 0, mrr = 0;
  for (const g of golden) {
    // baseline: dense で直接 top-3。
    // rerank: 実運用どおり "広く取得(top-8) → keyword rerank → 上位" で精度を上げる。
    const ids = useRerank
      ? dedupe(rerank(g.q, await r.search(g.q, 8)).map((h) => h.docId))
      : dedupe((await r.search(g.q, 3)).map((h) => h.docId));
    recall += recallAtK(ids, g.relevant, 3);
    precision += precisionAtK(ids, g.relevant, 3);
    mrr += reciprocalRank(ids, g.relevant);
  }
  const n = golden.length;
  return { "recall@3": recall / n, "precision@3": precision / n, mrr: mrr / n };
}

const fmt = (m: Record<string, number>) =>
  Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v.toFixed(3)]));

(async () => {
  const base = await run(false);
  const reranked = await run(true);
  console.table({ "dense only": fmt(base), "dense + rerank": fmt(reranked) });
})();
