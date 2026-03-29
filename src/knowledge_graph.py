# src/knowledge_graph.py
from neo4j import GraphDatabase
from typing import List, Dict, Tuple
import json
import ollama


class KnowledgeGraphBuilder:
    def __init__(self, uri: str = "bolt://neo4j:7687", user: str = "neo4j", password: str = "password"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.llm_model = "qwen2.5:7b"  # Better for extraction

    def close(self):
        self.driver.close()

    def extract_entities_relations(self, text: str) -> Dict:
        """Use LLM to extract entities and relationships"""
        prompt = f"""Extract entities and relationships from this text.
        Return JSON with:
        - entities: list of {{name, type, description}}
        - relationships: list of {{source, target, type, description}}

        Text: {text[:1500]}

        Return valid JSON only."""

        try:
            response = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                format='json',
                options={'temperature': 0.1}
            )
            return json.loads(response['response'])
        except:
            return {'entities': [], 'relationships': []}

    def add_to_graph(self, data: Dict, source_doc: str):
        """Add extracted knowledge to Neo4j"""
        with self.driver.session() as session:
            # Create entities
            for entity in data.get('entities', []):
                session.run("""
                    MERGE (e:Entity {name: $name})
                    SET e.type = $type, e.description = $description, e.source = $source
                """, name=entity['name'], type=entity['type'],
                            description=entity.get('description', ''), source=source_doc)

            # Create relationships
            for rel in data.get('relationships', []):
                session.run("""
                    MATCH (a:Entity {name: $source}), (b:Entity {name: $target})
                    MERGE (a)-[r:RELATES {type: $type}]->(b)
                    SET r.description = $description
                """, source=rel['source'], target=rel['target'],
                            type=rel['type'], description=rel.get('description', ''))

    def query_graph(self, entity_name: str) -> List[Dict]:
        """Query relationships around an entity"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity {name: $name})-[r]-(connected)
                RETURN e, r, connected
            """, name=entity_name)
            return [record.data() for record in result]