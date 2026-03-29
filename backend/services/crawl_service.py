# backend/services/crawl_service.py
import asyncio
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, CacheMode
from bs4 import BeautifulSoup
from typing import List, Dict, AsyncGenerator
from urllib.parse import urljoin, urlparse
import hashlib

from backend.services.progress_manager import progress_manager
from backend.services.ollama_service import ollama_service
from backend.services.deduplicator import deduplicator, LLMMerger


class CrawlService:
    def __init__(self):
        self.config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            exclude_external_links=False,
            remove_overlay_elements=True,
            wait_for_images=False,
            page_timeout=30000
        )
        self.deduplicator = deduplicator
        self.llm_merger = LLMMerger()

    async def crawl_project(
            self,
            project_id: int,
            urls: List[str],
            max_pages: int = 50,
            topic: str = "",        # NEW: passed for contextual validation
            llm_model: str = None,  # NEW: project's configured model
            db_session=None,
            deduplicate: bool = True,
            use_llm_merge: bool = False
    ) -> AsyncGenerator[Dict, None]:

        await progress_manager.broadcast(project_id, {
            "stage": "crawling",
            "progress": 0,
            "message": f"Starting crawl of {len(urls)} seed URLs",
            "details": {"total_urls": len(urls), "max_pages": max_pages}
        })

        crawled = []
        discovered_urls = set(urls)
        processed = set()

        async with AsyncWebCrawler() as crawler:
            queue = list(urls)[:max_pages]

            while queue and len(crawled) < max_pages:
                url = queue.pop(0)
                if url in processed:
                    continue
                processed.add(url)

                try:
                    result = await crawler.arun(url=url, config=self.config)

                    if result.success:
                        soup = BeautifulSoup(result.html, 'html.parser')
                        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                            tag.decompose()
                        text = soup.get_text(separator='\n', strip=True)

                        if len(text) > 300:
                            doc = {
                                "url": url,
                                "title": result.metadata.get('title', ''),
                                "content": text,
                                "html_hash": hashlib.md5(result.html.encode()).hexdigest(),
                                "content_hash": hashlib.md5(text.encode()).hexdigest(),
                                "links": result.links.get('internal', [])[:10]
                            }
                            crawled.append(doc)

                            for link in result.links.get('internal', []):
                                if len(discovered_urls) < max_pages and link not in processed:
                                    discovered_urls.add(link)
                                    queue.append(link)

                        progress = (len(crawled) / max_pages) * 100
                        await progress_manager.broadcast(project_id, {
                            "stage": "crawling",
                            "progress": progress,
                            "message": f"Crawled {len(crawled)} pages",
                            "details": {"current_url": url, "discovered": len(discovered_urls)}
                        })

                except Exception as e:
                    await progress_manager.broadcast(project_id, {
                        "stage": "crawling",
                        "progress": (len(crawled) / max_pages) * 100,
                        "message": f"Error crawling {url}: {str(e)}",
                        "details": {"error": str(e)}
                    })

                await asyncio.sleep(0.5)

        original_count = len(crawled)

        # DEDUPLICATION PHASE
        if deduplicate and len(crawled) > 0:
            await progress_manager.broadcast(project_id, {
                "stage": "deduplicating",
                "progress": 0,
                "message": f"Deduplicating {len(crawled)} documents...",
                "details": {"total": len(crawled), "threshold": self.deduplicator.threshold}
            })

            texts = [doc['content'] for doc in crawled]
            duplicates = self.deduplicator.find_duplicates(texts)

            if duplicates:
                await progress_manager.broadcast(project_id, {
                    "stage": "deduplicating",
                    "progress": 30,
                    "message": f"Found {len(duplicates)} duplicate pairs",
                    "details": {"duplicates_found": len(duplicates)}
                })

                if use_llm_merge:
                    await progress_manager.broadcast(project_id, {
                        "stage": "deduplicating",
                        "progress": 50,
                        "message": "Merging similar documents with LLM...",
                    })
                    merged_texts = self.deduplicator.merge_similar(texts, self.llm_merger)
                    new_crawled = []
                    for i, text in enumerate(merged_texts):
                        original_doc = crawled[i].copy()
                        original_doc['content'] = text
                        original_doc['was_merged'] = True
                        new_crawled.append(original_doc)
                    crawled = new_crawled
                else:
                    unique_texts = self.deduplicator.deduplicate(texts)
                    unique_hashes = {hashlib.md5(t.encode()).hexdigest() for t in unique_texts}
                    crawled = [
                        doc for doc in crawled
                        if doc['content_hash'] in unique_hashes
                    ][:len(unique_texts)]

            await progress_manager.broadcast(project_id, {
                "stage": "deduplicating",
                "progress": 100,
                "message": f"Deduplication complete. {len(crawled)} unique documents.",
                "details": {"final_count": len(crawled), "removed": original_count - len(crawled)}
            })

        # VALIDATION PHASE — now passes topic for contextual scoring
        await progress_manager.broadcast(project_id, {
            "stage": "validating",
            "progress": 0,
            "message": f"Validating {len(crawled)} documents with LLM",
        })

        validated = []
        for i, doc in enumerate(crawled):
            validation = await ollama_service.validate_content(
                doc['content'],
                topic=topic,
                model=llm_model
            )
            doc['validation'] = validation
            doc['keep'] = validation.get('keep', True)
            doc['validation_score'] = (
                validation.get('relevance_score', 5) +
                validation.get('coherence_score', 5) +
                validation.get('completeness_score', 5)
            ) / 3

            if doc['keep']:
                validated.append(doc)

            progress = ((i + 1) / len(crawled)) * 100
            await progress_manager.broadcast(project_id, {
                "stage": "validating",
                "progress": progress,
                "message": f"Validated {i + 1}/{len(crawled)} documents",
                "details": {"kept": len(validated), "rejected": (i + 1) - len(validated)}
            })

        yield {
            "stage": "complete",
            "documents": validated,
            "stats": {
                "crawled": original_count,
                "after_dedup": len(crawled),
                "validated": len(validated),
                "rejected": len(crawled) - len(validated),
                "deduplicated": deduplicate
            }
        }


crawl_service = CrawlService()
