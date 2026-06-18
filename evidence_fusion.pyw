def fuse_retrieved_evidence(
    retrieved_chunks,
    max_chunks=15        # 6 → 15, more evidence for LLM
):
    fused_chunks = []
    seen = set()
    for chunk in retrieved_chunks:
        content = chunk.page_content.strip()
        key = content[:300]
        if key not in seen:
            fused_chunks.append(chunk)
            seen.add(key)
    return fused_chunks[:max_chunks]  # now keeps best 15 after rerank