// Minimal, dependency-free RAG retriever for demonstrating retrieval-quality work.
// The Embedder is pluggable so you can swap HashEmbedder for OpenAI/Cohere/local in prod.

export type Doc = { id: string; text: string };
export type Chunk = { id: string; docId: string; text: string; vector: number[] };
export type Hit = { docId: string; text: string; score: number };

export interface Embedder {
  embed(texts: string[]): Promise<number[][]>;
}

/** Deterministic hashing embedder — no API key needed. Replace with a real model in prod. */
export class HashEmbedder implements Embedder {
  constructor(private readonly dim = 256) {}
  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((t) => this.vec(t));
  }
  private vec(text: string): number[] {
    const v = new Array<number>(this.dim).fill(0);
    for (const tok of tokenize(text)) {
      let h = 2166136261;
      for (let i = 0; i < tok.length; i++) {
        h ^= tok.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      v[Math.abs(h) % this.dim] += 1;
    }
    return normalize(v);
  }
}

export function tokenize(s: string): string[] {
  return s.toLowerCase().split(/[^a-z0-9ぁ-んァ-ヶ一-龠]+/u).filter(Boolean);
}

function normalize(v: number[]): number[] {
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

export function cosine(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Sliding-window chunking with overlap (key knob for recall). */
export function chunk(doc: Doc, size = 200, overlap = 40): Doc[] {
  const out: Doc[] = [];
  const t = doc.text;
  if (t.length <= size) return [doc];
  for (let i = 0, n = 0; i < t.length; i += size - overlap, n++) {
    out.push({ id: `${doc.id}#${n}`, text: t.slice(i, i + size) });
    if (i + size >= t.length) break;
  }
  return out;
}

export class Retriever {
  private chunks: Chunk[] = [];
  constructor(private readonly embedder: Embedder) {}

  async index(docs: Doc[], opts: { chunkSize?: number; overlap?: number } = {}): Promise<void> {
    const pieces = docs.flatMap((d) =>
      chunk(d, opts.chunkSize, opts.overlap).map((c) => ({ id: c.id, docId: d.id, text: c.text })),
    );
    const vecs = await this.embedder.embed(pieces.map((p) => p.text));
    this.chunks = pieces.map((p, i) => ({ ...p, vector: vecs[i] }));
  }

  async search(query: string, k = 5): Promise<Hit[]> {
    const [q] = await this.embedder.embed([query]);
    return this.chunks
      .map((c) => ({ docId: c.docId, text: c.text, score: cosine(q, c.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }
}

/** Hybrid rerank: boost dense hits by keyword overlap (demonstrates precision gains). */
export function rerank(query: string, hits: Hit[]): Hit[] {
  const qt = new Set(tokenize(query));
  return hits
    .map((h) => {
      const overlap = tokenize(h.text).filter((t) => qt.has(t)).length;
      return { ...h, score: h.score + overlap * 0.05 };
    })
    .sort((a, b) => b.score - a.score);
}
