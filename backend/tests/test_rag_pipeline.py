"""
Automated unit and integration tests for the RAG backend.

Run from backend/:
    .\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.research_agent import WorkflowType, decide
from app.main import app
from app.models.schemas import Paper, PaperStatus
from app.services import paper_registry, vector_store
from app.services.chunker import Chunk, chunk_document
from app.services.pdf_parser import PageText, ParsedDocument


class TestRAGPipeline(unittest.TestCase):
    def test_chunker_preserves_page_numbers(self):
        parsed = ParsedDocument(
            title="Test Paper",
            num_pages=2,
            pages=[
                PageText(page_number=1, text="First page content about neural retrieval. " * 40),
                PageText(page_number=2, text="Second page content about BM25 reranking. " * 40),
            ],
        )
        chunks = chunk_document("test1234", parsed)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(any(c.page_number == 1 for c in chunks))
        self.assertTrue(any(c.page_number == 2 for c in chunks))

    def test_sqlite_paper_registry_crud(self):
        p = Paper(
            paper_id="unit0001",
            filename="unit.pdf",
            title="Unit Test Paper",
            num_pages=3,
            num_chunks=9,
            status=PaperStatus.READY,
        )
        paper_registry.save(p)
        loaded = paper_registry.get("unit0001")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.title, "Unit Test Paper")
        paper_registry.delete("unit0001")
        self.assertIsNone(paper_registry.get("unit0001"))

    def test_hybrid_search_ranks_exact_match(self):
        pid = "hyb00001"
        chunks = [
            Chunk(chunk_id="c1", paper_id=pid, page_number=1, text="General overview of mobile payments.", metadata={"paper_id": pid, "page_number": 1}),
            Chunk(chunk_id="c2", paper_id=pid, page_number=2, text="Paizy combines UPI simplicity with flexible credit lines.", metadata={"paper_id": pid, "page_number": 2}),
        ]
        try:
            vector_store.build_index(pid, chunks)
            hits = vector_store.similarity_search([pid], "Paizy UPI credit", top_k=2, mode="hybrid")
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0][0].metadata["chunk_id"], "c2")
        finally:
            vector_store.delete_index(pid)

    def test_agent_routing(self):
        d1 = decide("Give me an executive summary", ["p1"])
        self.assertEqual(d1.workflow, WorkflowType.SUMMARY)
        self.assertEqual(d1.summary_type, "executive")

        d2 = decide("Compare Paizy and Traditional Credit Cards", ["p1", "p2"])
        self.assertEqual(d2.workflow, WorkflowType.COMPARE)

    def test_api_health_and_agent_chat_mocked_llm(self):
        client = TestClient(app)
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

        with patch("app.services.llm_service.generate", return_value="Mocked grounded answer."):
            chat_res = client.post("/api/chat/agent", json={"query": "What is Paizy?", "paper_ids": []})
        self.assertEqual(chat_res.status_code, 200)
        body = chat_res.json()
        self.assertEqual(body["answer"], "Mocked grounded answer.")
        self.assertIn("retrieval_ms", body)
        self.assertIn("workflow", body)


if __name__ == "__main__":
    unittest.main()
