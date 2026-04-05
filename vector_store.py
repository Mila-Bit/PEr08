"""
Векторное хранилище ChromaDB с поддержкой фильтрации по источнику (услуге).
"""

import chromadb
from typing import List, Dict, Any
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Маппинг файлов → метаданные источника
DOCUMENTS_CONFIG = {
    "FAQ.txt": {
        "source": "faq",
        "label": "FAQ",
        "encoding": "utf-8"
    },
    "Китай_Новый.txt": {
        "source": "china_new",
        "label": "Новый автомобиль из Китая",
        "encoding": "utf-8"
    },
    "Китай_БУ_Саратов.txt": {
        "source": "china_used",
        "label": "БУ автомобиль из Китая",
        "encoding": "utf-8"
    },
    "Корея_БУ.txt": {
        "source": "korea_used",
        "label": "БУ автомобиль из Кореи",
        "encoding": "utf-8"
    },
}

# Какие источники искать для каждой услуги (FAQ всегда включён)
SERVICE_SOURCES = {
    "china_new":  ["faq", "china_new"],
    "china_used": ["faq", "china_used"],
    "korea_used": ["faq", "korea_used"],
}


class VectorStore:
    def __init__(
        self,
        collection_name: str = "car_import_collection",
        persist_directory: str = "./chroma_db",
        data_dir: str = "data",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.data_dir = data_dir

        self.client = chromadb.PersistentClient(path=persist_directory)

        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Коллекция '{collection_name}' загружена. Документов: {self.collection.count()}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"Создана новая коллекция '{collection_name}'")

        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # ── Загрузка ──────────────────────────────────────────────

    def load_all_documents(self):
        """Загружает все файлы из data_dir с метками источника."""
        if self.collection.count() > 0:
            print("Документы уже загружены, пропускаем.")
            return

        for filename, cfg in DOCUMENTS_CONFIG.items():
            path = os.path.join(self.data_dir, filename)
            if not os.path.exists(path):
                print(f"  [!] Файл не найден: {path}")
                continue

            with open(path, "r", encoding=cfg["encoding"]) as f:
                text = f.read()

            chunks = self._chunk_text(text)
            print(f"  {filename}: {len(chunks)} чанков (источник: {cfg['source']})")

            documents, ids, embeddings, metadatas = [], [], [], []
            for i, chunk in enumerate(chunks):
                doc_id = f"{cfg['source']}_{i}"
                documents.append(chunk)
                ids.append(doc_id)
                embeddings.append(self._create_embedding(chunk))
                metadatas.append({"source": cfg["source"], "label": cfg["label"]})

            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                ids=ids,
                metadatas=metadatas,
            )

        print(f"Итого загружено: {self.collection.count()} чанков")

    # ── Поиск с фильтром ──────────────────────────────────────

    def search(
        self,
        query: str,
        service_key: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Ищет релевантные чанки для запроса.
        Всегда включает FAQ + документ выбранной услуги.
        """
        sources = SERVICE_SOURCES.get(service_key, ["faq"])

        query_embedding = self._create_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"source": {"$in": sources}},
        )

        documents = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                documents.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i].get("source", ""),
                    "label": results["metadatas"][0][i].get("label", ""),
                    "distance": results["distances"][0][i] if "distances" in results else None,
                })

        return documents

    # ── Утилиты ───────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks, current = [], ""

        for para in paragraphs:
            if len(current) + len(para) + 2 <= chunk_size:
                current = (current + "\n\n" + para).strip() if current else para
            else:
                if current:
                    chunks.append(current)
                    tail = current[-overlap:].strip()
                    current = (tail + "\n\n" + para).strip() if tail else para
                else:
                    chunks.append(para)
                    current = ""

        if current:
            chunks.append(current)

        return [c for c in chunks if len(c) >= 30]

    def _create_embedding(self, text: str) -> List[float]:
        response = self.openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-small",
        )
        return response.data[0].embedding

    def get_stats(self) -> Dict[str, Any]:
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "persist_directory": self.persist_directory,
        }
