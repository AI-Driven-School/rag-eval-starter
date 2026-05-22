import { describe, it, expect } from "vitest";
import { Retriever, HashEmbedder, cosine, chunk, rerank } from "../src/rag";

describe("rag", () => {
  it("chunks long text with overlap", () => {
    const c = chunk({ id: "d", text: "あ".repeat(500) }, 200, 40);
    expect(c.length).toBeGreaterThan(1);
  });

  it("returns the document itself when shorter than chunk size", () => {
    const c = chunk({ id: "d", text: "短い" }, 200, 40);
    expect(c).toHaveLength(1);
  });

  it("retrieves the relevant doc as top-1 after rerank", async () => {
    const r = new Retriever(new HashEmbedder());
    await r.index([
      { id: "d1", text: "chunk overlap は再現率に影響する重要なパラメータ" },
      { id: "d2", text: "MCPはツールアクセスの標準規格" },
    ]);
    const hits = rerank("chunk overlap 再現率", await r.search("chunk overlap 再現率", 2));
    expect(hits[0].docId).toBe("d1");
  });

  it("cosine of identical normalized vector is ~1", async () => {
    const [v] = await new HashEmbedder().embed(["hello world テスト"]);
    expect(cosine(v, v)).toBeCloseTo(1, 5);
  });
});
