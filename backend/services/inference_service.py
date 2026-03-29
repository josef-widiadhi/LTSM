# backend/services/inference_service.py
from typing import List, Dict, Optional
import ollama
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from backend.models.database import Project
from backend.config import settings


class InferenceService:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.active_models = {}

    async def generate(
            self,
            project: Project,
            message: str,
            history: List[Dict],
            use_rag: bool = True,
            use_kg: bool = True
    ) -> Dict:
        model_name = project.custom_slm_path or project.slm_model

        if project.custom_slm_path:
            model_name = f"project-{project.id}-slm"
            try:
                ollama.show(model_name)
            except Exception:
                # Build dynamic modelfile from project config
                system_prompt = project.system_prompt or f"You are an expert assistant specialized in {project.topic}. Provide accurate, detailed technical answers."
                modelfile = f'''FROM {project.custom_slm_path}
PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM {system_prompt}
'''
                ollama.create(model=model_name, modelfile=modelfile)

        context_parts = []
        sources = []

        if use_rag:
            try:
                vectorstore = Chroma(
                    collection_name=f"project_{project.id}",
                    embedding_function=self.embeddings,
                    persist_directory="./chroma_db"
                )
                docs = vectorstore.similarity_search(message, k=3)
                for doc in docs:
                    context_parts.append(f"Document: {doc.page_content[:500]}")
                    sources.append({
                        "url": doc.metadata.get("source_url", "unknown"),
                        "title": doc.metadata.get("title", "Untitled")
                    })
            except Exception as e:
                print(f"RAG error: {e}")

        if use_kg:
            try:
                from neo4j import GraphDatabase
                driver = GraphDatabase.driver(
                    settings.NEO4J_URI,
                    auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
                )
                keywords = [w for w in message.split() if len(w) > 3]
                with driver.session() as session:
                    for keyword in keywords[:3]:
                        result = session.run("""
                            MATCH (e:Entity)-[r]-(connected)
                            WHERE e.name CONTAINS $keyword
                            RETURN e.name as entity, r.type as rel, connected.name as connected
                            LIMIT 5
                        """, keyword=keyword)
                        for record in result:
                            context_parts.append(
                                f"KG Fact: {record['entity']} {record['rel']} {record['connected']}"
                            )
                driver.close()
            except Exception as e:
                print(f"KG error: {e}")

        # Dynamic system prompt from project config
        base_system = project.system_prompt or f"You are an expert assistant specialized in {project.topic}. Provide accurate, technical answers."

        if context_parts:
            system_prompt = base_system + "\n\nContext from knowledge base:\n" + "\n\n".join(context_parts)
        else:
            system_prompt = base_system

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": message})

        response = ollama.chat(
            model=model_name,
            messages=messages,
            options={"temperature": 0.7, "top_p": 0.9, "num_predict": 500}
        )

        return {
            "response": response["message"]["content"],
            "sources": sources[:3]
        }


inference_service = InferenceService()
