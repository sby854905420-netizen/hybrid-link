"""Own one embedding engine per worker process."""
from config import EMBEDDING_MODEL_NAME


class Runtime:
    def embedder(self, name=EMBEDDING_MODEL_NAME):
        from tool.llm.embedding_model_loader import EmbeddingModelLoader
        if not hasattr(self, "encoder"):
            self.encoder = EmbeddingModelLoader(model_name=name)
            self.encoder_name = name
        if name != self.encoder_name:
            raise ValueError("Inconsistent retriever within one run")
        return self.encoder

    def close(self):
        encoder = getattr(self, "encoder", None)
        if hasattr(encoder, "engine"):
            encoder.engine.llm_engine.engine_core.shutdown()
