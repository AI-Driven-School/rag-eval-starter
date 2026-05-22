# rag-eval-starter

> **RAGの「検索品質」を計測・改善するための最小スターター**。chunking / rerank（hybrid）と、
> **recall@k・precision@k・MRR** による評価（eval）を、**APIキー不要で動く**形で実装。

¥10k帯のRAG案件で問われる「検索品質をどう測り、どう上げたか」を、コードと数値で示すサンプル。

## なぜこの設計か（技術選定理由）
- **eval駆動**: 「動いた」ではなく recall/precision/MRR の数値で改善を語る
- **Embedder差し替え可**: `HashEmbedder`（鍵不要・デモ用）→ 本番は OpenAI/Cohere/ローカルに置換
- **hybrid**: dense検索 ＋ キーワード rerank で精度向上を before/after で比較できる

## 動かす
```bash
npm i
npm run eval        # dense only vs dense+rerank の指標を比較表示
npm test            # 取得品質のユニットテスト
npm run typecheck
```

## 評価（`npm run eval` の実出力例）
| | recall@3 | precision@3 | MRR |
|---|---|---|---|
| dense only | 0.500 | 0.167 | 0.333 |
| dense + rerank | 0.500 | 0.167 | **0.446** |
> 鍵不要の `HashEmbedder` でも、**「広く取得→rerank」で MRR（ランキング品質）が改善**することを確認できる。
> 実エンベッダ（OpenAI/Cohere等）＋実コーパスに差し替えれば、recall/precision の改善幅も同じ枠組みで計測できる。
> ＝「動いた」ではなく **指標で改善を語る** ためのスターター。

## アーキテクチャ
```mermaid
flowchart LR
  D[docs] --> C[chunk] --> E[embed] --> I[(vector index)]
  Q[query] --> E2[embed] --> S[cosine top-k]
  I --> S --> R[rerank hybrid] --> O[context -> LLM]
  G[golden set] --> V[eval: recall/precision/MRR]
  R --> V
```

## 構成
```
src/rag.ts        # chunk / embed / cosine / Retriever / rerank
eval/eval.ts      # golden set で recall@k・precision@k・MRR
test/rag.test.ts  # 取得品質のユニットテスト
```

## 実務での適用
合同会社Radineer の生成AI組み込みプロダクトで、社内データの検索品質を chunk/rerank と eval で継続改善。
本リポはそれを **機密ゼロで再現したリファレンス実装**。

---
📣 RAG精度改善・生成AI組み込みのご相談 **週3〜 / 平日日中 / フルリモート** → [GitHub](https://github.com/yu010101) / [AI-Driven-School](https://github.com/AI-Driven-School)
