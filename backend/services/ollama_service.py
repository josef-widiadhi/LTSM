# backend/services/ollama_service.py
import ollama
import asyncio
from typing import List, Dict, Optional, AsyncGenerator
from backend.config import settings


class OllamaService:
    def __init__(self):
        self.client = ollama.Client(host=settings.OLLAMA_HOST)
        self.base_url = settings.OLLAMA_HOST

    async def list_models(self) -> List[Dict]:
        try:
            models = self.client.list()
            return [{"name": m.model, "size": m.size, "installed": True}
                    for m in models.get('models', [])]
        except Exception:
            return []

    async def pull_model(self, model_name: str) -> AsyncGenerator[Dict, None]:
        try:
            for progress in self.client.pull(model_name, stream=True):
                yield {
                    "status": progress.get('status', 'downloading'),
                    "completed": progress.get('completed', 0),
                    "total": progress.get('total', 1),
                    "progress": (progress.get('completed', 0) / progress.get('total', 1)) * 100
                    if progress.get('total') else 0
                }
                await asyncio.sleep(0.1)
        except Exception as e:
            yield {"status": "error", "error": str(e)}

    async def suggest_sources(self, topic: str, model: str = None) -> List[Dict]:
        """Use LLM to suggest authoritative sources for ANY domain topic."""
        model = model or settings.DEFAULT_LLM_MODEL
        prompt = f"""Given the specialization topic: "{topic}"

Suggest 8-12 authoritative URLs (official documentation, research papers, wikis, 
security advisories, technical references) that would be the BEST sources of truth 
for training a specialized language model on this topic.

Return ONLY a JSON array with objects:
- url: full URL
- title: brief description  
- priority: 1-10 (10 = highest priority)

Return valid JSON array only, no markdown."""

        try:
            response = self.client.generate(
                model=model,
                prompt=prompt,
                format='json',
                options={'temperature': 0.3}
            )
            import json
            sources = json.loads(response['response'])
            if isinstance(sources, dict):
                # Handle various JSON shapes the LLM might return
                for key in ('sources', 'urls', 'results', 'data'):
                    if key in sources:
                        sources = sources[key]
                        break
            return sources if isinstance(sources, list) else []
        except Exception as e:
            print(f"suggest_sources error: {e}")
            return []

    async def validate_content(self, text: str, topic: str = "", model: str = None) -> Dict:
        """Validate content relevance for a given topic (fully dynamic)."""
        model = model or settings.DEFAULT_LLM_MODEL
        topic_context = f"The knowledge base topic is: {topic}\n" if topic else ""

        prompt = f"""{topic_context}Analyze this text for inclusion in a specialized training dataset.

Text:
{text[:1500]}

Return JSON:
- relevance_score (0-10): how relevant to the topic
- coherence_score (0-10): structure and clarity
- completeness_score (0-10): coverage depth
- keep: boolean, whether to include
- reason: brief explanation"""

        try:
            response = self.client.generate(
                model=model,
                prompt=prompt,
                format='json',
                options={'temperature': 0.1}
            )
            import json
            return json.loads(response['response'])
        except Exception:
            return {"keep": True, "relevance_score": 5, "coherence_score": 5,
                    "completeness_score": 5, "reason": "Fallback acceptance"}

    async def generate_dpo_negative(
        self,
        instruction: str,
        good_response: str,
        strategy: str = "adversarial",
        model: str = None
    ) -> str:
        """Generate a genuinely bad response for DPO training (fixes placeholder bug)."""
        model = model or settings.DEFAULT_LLM_MODEL

        if strategy == "adversarial":
            prompt = f"""Generate a BAD, unhelpful response to this instruction.
Make it: vague, inaccurate, missing key details, or misleading.
DO NOT give the correct answer.

Instruction: {instruction}
Good answer (for reference, do NOT reproduce): {good_response[:300]}

Bad response (be subtly wrong or unhelpful):"""
            try:
                response = self.client.generate(
                    model=model,
                    prompt=prompt,
                    options={'temperature': 0.9, 'num_predict': 300}
                )
                return response['response'].strip()
            except Exception:
                pass

        if strategy == "shuffled":
            # Shuffle sentences to create incoherent response
            import random
            sentences = good_response.split('. ')
            random.shuffle(sentences)
            return '. '.join(sentences)

        # Fallback: meaningful truncation (at least 50% cut, not just [:50])
        cutoff = max(50, len(good_response) // 3)
        return good_response[:cutoff] + "... [incomplete]"


ollama_service = OllamaService()
