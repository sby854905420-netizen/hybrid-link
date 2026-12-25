"""HybridLink uses the original full precision Qwen last-token embedding."""
import numpy as np
from config import EMBEDDING_MODEL_NAME, MODEL_REVISIONS

EMBEDDING = (EMBEDDING_MODEL_NAME, MODEL_REVISIONS[EMBEDDING_MODEL_NAME])


class Encoder:
    """Encode with the pooling rule registered for this snapshot."""
    def __init__(self, path, *, batch_size=48):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32).to("cuda").eval()
        self.max_length = 32768
        self.batch_size = batch_size
        self.tokenizer.padding_side = "left"

    def __call__(self, texts):
        import torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                items = [s.strip() for s in texts[start:start + self.batch_size]]
                tokens = self.tokenizer(items, padding=True, truncation=True,
                                        max_length=self.max_length, return_tensors="pt")
                tokens = tokens.to("cuda")
                output = self.model(**tokens).last_hidden_state
                pooled = output[:, -1]
                batches.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
        return np.concatenate(batches)
