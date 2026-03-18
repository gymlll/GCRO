from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
import json

from models import BaseModel


@dataclass
class Entity:
    name: str
    entity_type: str
    description: str = ""

    def __hash__(self) -> int:
        return hash((self.name, self.entity_type))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Entity):
            return False
        return self.name == other.name and self.entity_type == other.entity_type

    def to_dict(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "type": self.entity_type,
            "description": self.description,
        }


@dataclass
class Relationship:
    source: str
    target: str
    keywords: List[str] = field(default_factory=list)
    description: str = ""

    def __hash__(self) -> int:
        return hash((self.source, self.target, tuple(self.keywords)))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Relationship):
            return False
        return (
            self.source == other.source
            and self.target == other.target
            and self.keywords == other.keywords
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "keywords": self.keywords,
            "description": self.description,
        }


class KnowledgeGraph:
    def __init__(self, model: BaseModel, entity_types: List[str]):
        self.model = model
        self.entity_types = entity_types
        self.entities: Dict[str, Entity] = {}
        self.relationships: Set[Relationship] = set()
        self.adjacency_list: Dict[str, Dict[str, List[str]]] = {}

    def extract_entities_and_relations(
        self,
        text: str,
        language: str = "English",
    ) -> Tuple[List[Entity], List[Relationship]]:
        from prompt import PROMPTS

        tuple_delimiter = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
        completion_delimiter = PROMPTS["DEFAULT_COMPLETION_DELIMITER"]

        system_prompt = PROMPTS["entity_extraction_system_prompt"].format(
            entity_types=json.dumps(self.entity_types),
            tuple_delimiter=tuple_delimiter,
            completion_delimiter=completion_delimiter,
            language=language,
            examples="",
        )

        user_prompt = PROMPTS["entity_extraction_user_prompt"].format(
            entity_types=json.dumps(self.entity_types),
            tuple_delimiter=tuple_delimiter,
            completion_delimiter=completion_delimiter,
            language=language,
            input_text=text,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self.model.generate_with_history(messages)

        return self._parse_extraction_response(
            response,
            tuple_delimiter,
            completion_delimiter,
        )

    def _parse_extraction_response(
        self,
        response: str,
        tuple_delimiter: str,
        completion_delimiter: str,
    ) -> Tuple[List[Entity], List[Relationship]]:
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        for line in response.strip().split("\n"):
            line = line.strip()
            if not line or line == completion_delimiter:
                continue

            parts = line.split(tuple_delimiter)

            if parts[0] == "entity" and len(parts) >= 4:
                entities.append(
                    Entity(
                        name=parts[1].strip(),
                        entity_type=parts[2].strip(),
                        description=parts[3].strip() if len(parts) > 3 else "",
                    )
                )
            elif parts[0] == "relation" and len(parts) >= 5:
                keywords = [k.strip() for k in parts[3].split(",") if k.strip()]
                relationships.append(
                    Relationship(
                        source=parts[1].strip(),
                        target=parts[2].strip(),
                        keywords=keywords,
                        description=parts[4].strip() if len(parts) > 4 else "",
                    )
                )

        return entities, relationships

    def add_entities(self, entities: List[Entity]) -> None:
        for entity in entities:
            if entity.name not in self.entities:
                self.entities[entity.name] = entity
            else:
                existing = self.entities[entity.name]
                if entity.description and not existing.description:
                    existing.description = entity.description

            if entity.name not in self.adjacency_list:
                self.adjacency_list[entity.name] = {}

    def add_relationships(self, relationships: List[Relationship]) -> None:
        for rel in relationships:
            self.relationships.add(rel)

            if rel.source not in self.adjacency_list:
                self.adjacency_list[rel.source] = {}

            if rel.target not in self.adjacency_list[rel.source]:
                self.adjacency_list[rel.source][rel.target] = []

            for keyword in rel.keywords:
                if keyword not in self.adjacency_list[rel.source][rel.target]:
                    self.adjacency_list[rel.source][rel.target].append(keyword)

            if rel.target not in self.adjacency_list:
                self.adjacency_list[rel.target] = {}

    def build_from_text(self, text: str, language: str = "English") -> None:
        entities, relationships = self.extract_entities_and_relations(text, language)
        self.add_entities(entities)
        self.add_relationships(relationships)

    def build_from_documents(
        self,
        documents: List[str],
        language: str = "English",
        show_progress: bool = False,
        max_workers: int = 1,
    ) -> None:
        total = len(documents)
        success_count = 0
        error_count = 0

        if max_workers <= 1:
            for i, doc in enumerate(documents):
                if show_progress:
                    print(f"Processing document {i + 1}/{total}...")
                try:
                    self.build_from_text(doc, language)
                    success_count += 1
                except Exception as e:
                    error_count += 1
                    if show_progress:
                        print(f"  Failed: {e}")
            if show_progress:
                print(f"Done: success={success_count}, error={error_count}")
            return

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.extract_entities_and_relations, doc, language): idx
                for idx, doc in enumerate(documents)
            }

            completed = 0
            for future in as_completed(futures):
                completed += 1
                idx = futures[future]
                try:
                    entities, relationships = future.result()
                    self.add_entities(entities)
                    self.add_relationships(relationships)
                    success_count += 1
                    if show_progress and completed % 20 == 0:
                        print(f"Processed {completed}/{total} documents")
                except Exception as e:
                    error_count += 1
                    if show_progress:
                        print(f"  Failed at doc#{idx}: {e}")

        if show_progress:
            print(f"Done: success={success_count}, error={error_count}")
            print(f"KG size: entities={len(self.entities)}, relations={len(self.relationships)}")

    def get_subgraph(
        self,
        entity_names: List[str],
        max_hops: int = 2,
        max_entities: int = 20,
    ) -> Tuple[List[Entity], List[Relationship]]:
        visited = set()
        queue: List[Tuple[str, int]] = []

        for name in entity_names:
            if name in self.entities:
                visited.add(name)
                queue.append((name, 0))

        while queue and len(visited) < max_entities:
            current, hop = queue.pop(0)
            if hop >= max_hops:
                continue
            if current in self.adjacency_list:
                for neighbor in self.adjacency_list[current]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, hop + 1))

        subgraph_entities = [self.entities[name] for name in visited if name in self.entities]
        subgraph_relationships = [
            rel for rel in self.relationships if rel.source in visited and rel.target in visited
        ]

        return subgraph_entities, subgraph_relationships

    def get_entity(self, name: str) -> Optional[Entity]:
        return self.entities.get(name)

    def get_neighbors(self, entity_name: str) -> Dict[str, List[str]]:
        return self.adjacency_list.get(entity_name, {})

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_entities": len(self.entities),
            "num_relationships": len(self.relationships),
            "entity_types": self._get_entity_type_distribution(),
        }

    def _get_entity_type_distribution(self) -> Dict[str, int]:
        distribution: Dict[str, int] = {}
        for entity in self.entities.values():
            distribution[entity.entity_type] = distribution.get(entity.entity_type, 0) + 1
        return distribution

    def save(self, output_path: str) -> None:
        data = {
            "entities": [e.to_dict() for e in self.entities.values()],
            "relationships": [r.to_dict() for r in self.relationships],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Graph saved to: {output_path}")

    @classmethod
    def load(cls, file_path: str, model: BaseModel) -> "KnowledgeGraph":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        kg = cls(model, entity_types=[])

        for entity_data in data.get("entities", []):
            entity = Entity(
                name=entity_data["name"],
                entity_type=entity_data["type"],
                description=entity_data.get("description", ""),
            )
            kg.add_entities([entity])

        for rel_data in data.get("relationships", []):
            relationship = Relationship(
                source=rel_data["source"],
                target=rel_data["target"],
                keywords=rel_data.get("keywords", []),
                description=rel_data.get("description", ""),
            )
            kg.add_relationships([relationship])

        return kg

    def visualize_text(self) -> str:
        lines = ["=" * 60, "Knowledge Graph", "=" * 60]
        lines.append(f"Entities: {len(self.entities)}")
        lines.append(f"Relationships: {len(self.relationships)}")
        lines.append("\nEntity List:")
        for entity in self.entities.values():
            lines.append(f"  - [{entity.entity_type}] {entity.name}: {entity.description[:50]}")

        lines.append("\nRelationship List:")
        for rel in self.relationships:
            lines.append(f"  - {rel.source} -> {rel.target} ({', '.join(rel.keywords)})")
        lines.append("=" * 60)
        return "\n".join(lines)
