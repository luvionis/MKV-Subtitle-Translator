import sys
import time
import requests
import json
import logging
from typing import List, Callable, Optional

# Try importing optional dependencies
try:
    import psutil
    HAVE_PSUTIL = True
except ImportError:
    HAVE_PSUTIL = False

log = logging.getLogger("MKV_Translator")

class BaseTranslator:
    def translate(self, lines: List[str], progress_cb: Optional[Callable[[str], None]] = None) -> List[str]:
        raise NotImplementedError

class LocalModelTranslator(BaseTranslator):
    def __init__(self, model_path: str, target_code: str = "tur_Latn"):
        self.model_path = model_path
        self.target_code = target_code
        log.info(f"Loading Local Model from: {model_path} (Target: {target_code})")
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True).to(self.device)
            self.model.eval()
            self.torch = torch
            
            # Detect if we need to force a language token (e.g. for NLLB / M2M100)
            self.forced_bos_token_id = None
            
            # Check if tokenizer has the target code
            if self.target_code in self.tokenizer.get_vocab():
                 # For NLLB/M2M, we usually set forced_bos_token_id to the target lang id
                 self.forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(self.target_code)
                 log.info(f"Set forced_bos_token_id to {self.forced_bos_token_id} ({self.target_code})")
            else:
                # Some models like MarianMT use specific codes or just default routing.
                pass
            
        except ImportError:
            log.error("Transformers/Torch not installed. Cannot use local models.")
            sys.exit(1)
        except Exception as e:
            log.error(f"Failed to load local model with AutoClasses: {e}")
            sys.exit(1)

    def translate(self, lines_with_ids: List[str], progress_cb: Optional[Callable[[str], None]] = None) -> List[str]:
        ids, texts = [], []
        for l in lines_with_ids:
            if '-' in l:
                i, t = l.split('-', 1)
                ids.append(i.strip())
                texts.append(t.strip())
            else:
                ids.append("0")
                texts.append("")
        
        indices = [i for i, t in enumerate(texts) if t]
        if not indices: return lines_with_ids
            
        results = [""] * len(texts)
        batch_size = self._auto_batch_size()
        
        log.info(f"Starting generic local translation on {self.device} (Batch Size: {batch_size})...")
        
        total = len(indices)
        processed = 0
        start_time = time.time()
        
        for i in range(0, total, batch_size):
            batch_indices = indices[i : i + batch_size]
            batch_texts = [texts[k] for k in batch_indices]
            
            try:
                with self.torch.no_grad():
                    encoded = self.tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
                    
                    gen_kwargs = {
                        "max_length": 512,
                        "num_beams": 2,
                        "early_stopping": True
                    }
                    if self.forced_bos_token_id is not None:
                        gen_kwargs["forced_bos_token_id"] = self.forced_bos_token_id
                        
                    generated = self.model.generate(**encoded, **gen_kwargs)
                    decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
                    
                for k, idx in enumerate(batch_indices):
                    results[idx] = decoded[k].strip()
                    
            except Exception as e:
                log.error(f"Batch translation error: {e}")
            
            processed += len(batch_indices)
            self._print_progress(processed, total, start_time, progress_cb)
            
        if progress_cb: progress_cb("") # Clear or newline equivalent
        print() 
        return [f"{ids[i]}-{results[i]}" for i in range(len(ids))]

    def _auto_batch_size(self):
        if not HAVE_PSUTIL: return 16
        mem = psutil.virtual_memory().total / (1024**3)
        if mem < 8: return 4
        if mem < 16: return 8
        if mem < 32: return 16
        return 32 # Lower batch size for generic models which might be larger (like NLLB 1.3B)

    def _print_progress(self, current, total, start_time, cb=None):
        elapsed = time.time() - start_time
        rate = elapsed / current if current else 0
        remaining = (total - current) * rate
        msg = f"Translating: {current}/{total} ({current/total*100:.1f}%) - ETA: {int(remaining)}s"
        sys.stdout.write(f"\r{msg}")
        sys.stdout.flush()
        if cb: cb(msg)

class LLMTranslator(BaseTranslator):
    def __init__(self, api_base: str, model_name: str, language_prompt: str = "Turkish"):
        self.raw_base = api_base.rstrip('/')
        self.model_name = model_name
        self.target_lang = language_prompt
        self.mode = "openai" # default
        
        # Endpoint Detection
        # 1. Try OpenAI-compatible
        if self._check_endpoint(f"{self.raw_base}/chat/completions"):
            self.mode = "openai"
            self.api_url = f"{self.raw_base}/chat/completions"
            log.info(f"Using OpenAI-compatible API at {self.api_url}")
        
        # 2. Try Ollama Native
        elif self._check_endpoint(f"{self.raw_base}/api/chat"):
            self.mode = "ollama"
            self.api_url = f"{self.raw_base}/api/chat"
            log.info(f"Using Native Ollama API at {self.api_url}")
            
        # 3. Try adjusting path (if user gave base without /v1 but meant OpenAI? or base without /api)
        elif self._check_endpoint(f"{self.raw_base}/v1/chat/completions"):
            self.mode = "openai"
            self.api_url = f"{self.raw_base}/v1/chat/completions"
            log.info(f"Using OpenAI-compatible API at {self.api_url}")
            
        else:
            log.warning(f"Could not verify endpoints at {self.raw_base}. Defaulting to OpenAI style at {self.raw_base}/chat/completions")
            self.api_url = f"{self.raw_base}/chat/completions"

    def _check_endpoint(self, url: str) -> bool:
        """Checks if an endpoint exists (returns 400/401/405/200, not 404)."""
        try:
            # We use POST because these are POST-only endpoints often.
            # A 404 means "not found". A 400/422 means "bad request" (but endpoint exists).
            r = requests.post(url, json={}, timeout=2)
            return r.status_code != 404
        except:
            return False

    def translate(self, lines_with_ids: List[str], progress_cb: Optional[Callable[[str], None]] = None) -> List[str]:
        BATCH_SIZE = 25 
        
        ids = []
        texts = []
        for l in lines_with_ids:
            if '-' in l:
                i, t = l.split('-', 1)
                ids.append(i.strip())
                texts.append(t.strip())
            else:
                continue

        indices = [i for i, t in enumerate(texts) if t]
        results = [""] * len(texts)
        
        log.info(f"Sending to LLM ({self.model_name}) via {self.mode}. Batch Size: {BATCH_SIZE}")
        
        total = len(indices)
        processed = 0
        start_time = time.time()

        for i in range(0, total, BATCH_SIZE):
            batch_indices = indices[i : i + BATCH_SIZE]
            batch_items = [f"{ids[k]}: {texts[k]}" for k in batch_indices]
            
            prompt_content = "\n".join(batch_items)
            system_prompt = (
                f"You are a professional subtitle translator. Translate the following lines to {self.target_lang}. "
                "Maintain the exact format 'ID: Translated Text' for each line. "
                "Do not translate the ID. Do not add bolding or markdown. "
                "Keep the tone consistent with the media (anime/movie)."
            )
            
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_content}
                ],
                "stream": False
            }
            if self.mode == "openai":
                payload["temperature"] = 0.3
            else:
                # Ollama options
                payload["options"] = {"temperature": 0.3}

            try:
                response = requests.post(self.api_url, json=payload, timeout=120)
                if response.status_code != 200:
                    log.error(f"API Error {response.status_code}: {response.text}")
                    raise RuntimeError("API Request Failed")
                
                data = response.json()
                content = ""
                
                if self.mode == "openai":
                    content = data['choices'][0]['message']['content']
                else: # ollama
                    content = data['message']['content']
                
                file_map = {item.split(':',1)[0].strip(): item.split(':',1)[1].strip() for item in content.splitlines() if ':' in item}
                
                for k in batch_indices:
                    orig_id = ids[k]
                    if orig_id in file_map:
                        results[k] = file_map[orig_id]
                    else:
                        results[k] = texts[k]
                        
            except Exception as e:
                log.error(f"LLM Request failed: {e}")
                for k in batch_indices:
                    results[k] = texts[k]

            processed += len(batch_indices)
            self._print_progress(processed, total, start_time, progress_cb)

        if progress_cb: progress_cb("")
        print()
        return [f"{ids[i]}-{results[i]}" for i in range(len(ids))]

    def _print_progress(self, current, total, start_time, cb=None):
        elapsed = time.time() - start_time
        rate = elapsed / current if current else 0
        remaining = (total - current) * rate
        msg = f"LLM Processing: {current}/{total} - ETA: {int(remaining)}s"
        sys.stdout.write(f"\r{msg}")
        sys.stdout.flush()
        if cb: cb(msg)
