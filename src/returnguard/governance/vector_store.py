import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from returnguard.entity.return_schema import PolicyCitation


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class PolicyRAGVectorStore:
    """Vector Store (Qdrant-compatible interface + Local Embedding Engine) for Policy RAG retrieval."""

    def __init__(self, policy_md_path: Path | str = "configs/policies/return_policy_manual.md") -> None:
        p = Path(policy_md_path)
        if not p.exists() and not p.is_absolute():
            p = PROJECT_ROOT / p
        self.policy_md_path = p
        self.clauses: List[Dict[str, str]] = self._parse_policy_document()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        corpus = [f"{c['clause_id']} {c['title']} {c['body']}" for c in self.clauses]
        self.embeddings = self.vectorizer.fit_transform(corpus) if corpus else None

    def _parse_policy_document(self) -> List[Dict[str, str]]:
        if not self.policy_md_path.exists():
            return []
        text = self.policy_md_path.read_text(encoding="utf-8")
        sections = re.split(r"^##\s+", text, flags=re.MULTILINE)
        parsed: List[Dict[str, str]] = []
        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("Clause "):
                continue
            lines = sec.splitlines()
            header = lines[0]
            body = " ".join(line.strip() for line in lines[1:] if line.strip())
            match = re.match(r"Clause\s+(POL-\d+):\s*(.+)", header)
            if match:
                parsed.append(
                    {
                        "clause_id": match.group(1),
                        "title": match.group(2).strip(),
                        "body": body,
                    }
                )
        return parsed

    def retrieve_relevant_clauses(
        self,
        query: str,
        product_category: str = "",
        days_since_delivery: int = 0,
        item_price: float = 0.0,
        top_k: int = 3,
    ) -> List[PolicyCitation]:
        """Retrieve top-k policy clauses with semantic similarity + deterministic rule boosting."""
        if not self.clauses or self.embeddings is None:
            return []

        enriched_query = f"{query} {product_category} days {days_since_delivery} amount {item_price} tags"
        q_vec = self.vectorizer.transform([enriched_query])
        sims = cosine_similarity(q_vec, self.embeddings).flatten()

        # Boost exact structural policy triggers so critical clauses are always retrieved
        boosts = np.zeros_like(sims)
        for idx, clause in enumerate(self.clauses):
            cid = clause["clause_id"]
            if cid == "POL-101" and days_since_delivery > 0:
                boosts[idx] += 0.25
            if cid == "POL-201" and product_category in clause["body"]:
                boosts[idx] += 0.45
            if cid == "POL-501":
                boosts[idx] += 0.30

        final_scores = np.clip(sims + boosts, 0.15, 0.99)
        top_indices = np.argsort(final_scores)[::-1][:top_k]

        citations: List[PolicyCitation] = []
        for idx in top_indices:
            c = self.clauses[idx]
            citations.append(
                PolicyCitation(
                    clause_id=c["clause_id"],
                    title=c["title"],
                    relevance_score=round(float(final_scores[idx]), 3),
                    excerpt=c["body"][:260] + ("..." if len(c["body"]) > 260 else ""),
                )
            )
        return citations
