from rag_engine.retrieval.retriever import Retriever, is_bibliography

REF = ("372. Amanullah MR, Pio SM, Ng ACT, et al. J Am Heart Assoc 2024; **13** :e033872. "
       "https://doi.org/10.1161/jaha.123.033872 373. Lancellotti P, Pibarot P. Eur Heart J 2023; 44:1-10. doi.org/10.1/x")
REC = ("Transthoracic echocardiography is recommended as the first-line imaging test to confirm the diagnosis "
       "of aortic stenosis and assess its severity (Class I, Level B).")


def test_detects_reference_list_but_keeps_recommendations():
    assert is_bibliography(REF)
    assert not is_bibliography(REC)


class _Store:
    def search(self, query_vector, top_k, score_threshold):
        return [{"text": REF, "score": 0.9, "source": "ESC.pdf"}] + [
            {"text": REC + f" {i}", "score": 0.8 - i / 100, "source": "ESC.pdf"} for i in range(top_k)
        ]


class _Emb:
    def embed_query(self, q):
        import numpy as np
        return np.zeros(3)


def test_retriever_drops_bibliography_and_keeps_top_k():
    r = Retriever(store=_Store(), embedder=_Emb(), top_k=3, score_threshold=0.0)
    hits = r.retrieve("aortic stenosis")
    assert len(hits) == 3
    assert all("doi.org" not in h.text for h in hits)
