# backend/services/deduplicator.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Tuple, Optional
import hashlib


class Deduplicator:
    def __init__(self, threshold: float = 0.85, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
        self._embedding_cache = {}

    def _get_embedding(self, text: str) -> np.ndarray:
        text_hash = hashlib.md5(text[:1000].encode()).hexdigest()
        if text_hash not in self._embedding_cache:
            self._embedding_cache[text_hash] = self.model.encode(text[:2000])
        return self._embedding_cache[text_hash]

    def find_duplicates(self, texts: List[str]) -> List[Tuple[int, int, float]]:
        if len(texts) < 2:
            return []
        embeddings = self.model.encode([t[:2000] for t in texts], show_progress_bar=False)
        similarities = cosine_similarity(embeddings)
        duplicates = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                sim = similarities[i][j]
                if sim > self.threshold:
                    duplicates.append((i, j, float(sim)))
        duplicates.sort(key=lambda x: x[2], reverse=True)
        return duplicates

    def find_exact_duplicates(self, texts: List[str]) -> List[Tuple[int, int]]:
        hashes = {}
        duplicates = []
        for i, text in enumerate(texts):
            text_hash = hashlib.md5(text.encode()).hexdigest()
            if text_hash in hashes:
                duplicates.append((hashes[text_hash], i))
            else:
                hashes[text_hash] = i
        return duplicates

    def deduplicate(self, texts: List[str], keep: str = "first") -> List[str]:
        if not texts:
            return []

        seen_hashes = set()
        unique_indices = []
        for i, text in enumerate(texts):
            text_hash = hashlib.md5(text.encode()).hexdigest()
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique_indices.append(i)

        if not unique_indices:
            return []

        unique_texts = [texts[i] for i in unique_indices]
        embeddings = self.model.encode([t[:2000] for t in unique_texts], show_progress_bar=False)
        similarities = cosine_similarity(embeddings)
        to_remove = set()

        for i in range(len(unique_texts)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(unique_texts)):
                if j in to_remove:
                    continue
                if similarities[i][j] > self.threshold:
                    if keep == "longest":
                        if len(unique_texts[j]) > len(unique_texts[i]):
                            to_remove.add(i)
                            break
                        else:
                            to_remove.add(j)
                    else:
                        to_remove.add(j)

        result = [t for i, t in enumerate(unique_texts) if i not in to_remove]
        self._embedding_cache.clear()
        return result

    def get_clusters(self, texts: List[str]) -> List[List[int]]:
        if len(texts) < 2:
            return [[i] for i in range(len(texts))]
        embeddings = self.model.encode([t[:2000] for t in texts], show_progress_bar=False)
        similarities = cosine_similarity(embeddings)
        visited = set()
        clusters = []
        for i in range(len(texts)):
            if i in visited:
                continue
            cluster = [i]
            visited.add(i)
            for j in range(i + 1, len(texts)):
                if j not in visited and similarities[i][j] > self.threshold:
                    cluster.append(j)
                    visited.add(j)
            clusters.append(cluster)
        return clusters

    def merge_similar(self, texts: List[str], llm_merger: 'LLMMerger') -> List[str]:
        """FIX: seen_indices was declared but never populated, causing all docs to pass through."""
        duplicates = self.find_duplicates(texts)
        if not duplicates:
            return texts

        # Build merge groups
        merge_groups = {}
        used = set()

        for i, j, score in duplicates:
            if i in used or j in used:
                continue
            if i not in merge_groups:
                merge_groups[i] = [i]
            merge_groups[i].append(j)
            used.add(j)  # FIX: mark j as used so it's not picked as a representative

        # Perform merges
        merged = texts.copy()
        removed = set()

        for rep_idx, group in merge_groups.items():
            if len(group) < 2:
                continue
            base_text = texts[rep_idx]
            for idx in group[1:]:
                if idx not in removed:
                    try:
                        base_text = llm_merger.merge(base_text, texts[idx])
                        removed.add(idx)
                    except Exception as e:
                        print(f"Merge failed for {rep_idx}, {idx}: {e}")
            merged[rep_idx] = base_text

        result = [t for i, t in enumerate(merged) if i not in removed]
        self._embedding_cache.clear()
        return result

    def get_similarity_matrix(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode([t[:2000] for t in texts], show_progress_bar=False)
        return cosine_similarity(embeddings)


class LLMMerger:
    def __init__(self, model: str = None):
        from backend.config import settings
        self.model = model or settings.DEFAULT_LLM_MODEL
        self._cache = {}

    def merge(self, text1: str, text2: str, context: str = "") -> str:
        import ollama
        cache_key = hashlib.md5(f"{text1[:500]}{text2[:500]}".encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        t1 = text1[:800]
        t2 = text2[:800]

        prompt = f"""Merge these two similar technical passages into one comprehensive, coherent text.

Instructions:
1. Remove redundant information
2. Preserve all unique facts from BOTH texts
3. Maintain technical accuracy
4. Organize logically
5. Keep writing style professional and concise

{f"Context: {context}" if context else ""}

TEXT 1 (Primary):
{t1}

TEXT 2 (Secondary):
{t2}

MERGED TEXT:"""

        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={'temperature': 0.2, 'num_predict': 1500}
            )
            merged = response['response'].strip()
            self._cache[cache_key] = merged
            if len(self._cache) > 100:
                self._cache.pop(next(iter(self._cache)))
            return merged
        except Exception as e:
            print(f"LLM merge failed: {e}")
            return f"{text1}\n\nAdditional context: {text2[:500]}..."

    def merge_multiple(self, texts: List[str], title: str = "") -> str:
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]
        result = texts[0]
        for i, text in enumerate(texts[1:], 1):
            result = self.merge(result, text, context=f"Section {i + 1} of {title}")
        return result


deduplicator = Deduplicator(threshold=0.85)
