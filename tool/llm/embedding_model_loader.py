"""vLLM Qwen3 LAST and BGE CLS pooling, bounded input batches and FP32 normalization."""
import numpy as np
from threading import Lock
from config import BGE_MODEL_NAME, EMBEDDING_MODEL_NAME, MODEL_CACHE_ROOT
from tool.llm.llm_loader import require_bf16, verify_engine


class EmbeddingModelLoader:
    max_length = 32768

    def __init__(self, model_name=EMBEDDING_MODEL_NAME, cache_dir=MODEL_CACHE_ROOT, device=None):
        if model_name not in (BGE_MODEL_NAME, EMBEDDING_MODEL_NAME) or device not in (None, "cuda", "cuda:0"):
            raise ValueError("Expected configured retriever on a CUDA device")
        if model_name == BGE_MODEL_NAME:
            import os
            # Prevent implicit TF32 in both Triton attention and cuBLAS.
            os.environ["TRITON_F32_DEFAULT"] = "ieee"
            os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        require_bf16()
        import torch
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        from vllm import LLM
        from vllm.config import PoolerConfig
        self.bge = model_name == BGE_MODEL_NAME
        self.max_length = 512 if self.bge else 32768
        precision = "float32" if self.bge else "bfloat16"
        from tool.models import embedding
        self.engine = LLM(model=str(embedding(model_name)),
                          download_dir=str(cache_dir), runner="pooling", dtype=precision,
                          quantization=None, max_model_len=self.max_length,
                          pooler_config=PoolerConfig(seq_pooling_type="CLS" if self.bge else "LAST"),
                          max_num_seqs=32, max_num_batched_tokens=16384 if self.bge else self.max_length,
                          gpu_memory_utilization=max(0.10, 7.5 / memory), enforce_eager=True)
        verify_engine(self.engine, precision)
        self.tokenizer = self.engine.get_tokenizer()
        self.lock = Lock()

    def encode(self, texts, batch_size=32, convert_to_list=True):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        if not texts:
            return []
        rows, pending, tokens = [], [], 0

        def flush():
            with self.lock:
                outputs = self.engine.embed(pending, use_tqdm=False)
            for out in outputs:
                vector = np.asarray(out.outputs.embedding, dtype=np.float32)
                norm = np.linalg.norm(vector)
                if not np.isfinite(norm) or not norm:
                    raise ValueError("Invalid embedding")
                rows.append(vector / norm)
            pending.clear()

        for text in texts:
            with self.lock:
                if self.bge:
                    # Preserve both [CLS] and [SEP] at the original BERT length limit.
                    ids = self.tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=512)
                else:
                    # LAST pools the terminal token appended by the pinned Qwen3 tokenizer.
                    ids = self.tokenizer.encode(text, add_special_tokens=True)
            if not 0 < len(ids) <= self.max_length:
                raise ValueError(f"Invalid embedding input length {len(ids)}")
            if pending and (len(pending) >= batch_size or tokens + len(ids) > (16384 if self.bge else self.max_length)):
                flush()
                tokens = 0
            pending.append({"prompt_token_ids": ids})
            tokens += len(ids)
        flush()
        if len(rows) != len(texts):
            raise RuntimeError("Incomplete vLLM embedding response")
        result = np.stack(rows)
        if convert_to_list:
            result = result.tolist()
        return result[0] if single else result

    def batch_encode(self, texts, batch_size=32):
        return self.encode(texts, batch_size=batch_size)

    def get_embedding_dimension(self):
        return 1024
