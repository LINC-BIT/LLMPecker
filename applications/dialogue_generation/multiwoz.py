from __future__ import annotations

import json
import math
import os
import random
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, Subset


DATA_ROOT_DEFAULT = str(Path('data/raw/multiwoz_2_4'))
STREAM_ROOT_DEFAULT = str(Path('data/streams/multiwoz'))
BASE_MODEL_DEFAULT = str(Path('checkpoints/backbones/tinyllama_1_1b'))
SOURCE_LORA_DEFAULT = str(Path('checkpoints/dialogue_generation/source_tinyllama_lora.pt'))
DOMAINS = ['hotel', 'restaurant', 'attraction', 'mixed_domain']
SOURCE_DOMAIN = 'taxi'


def load_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f'empty jsonl: {path}')
    return rows


def write_jsonl(path: str, rows: Sequence[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def sample_subset(dataset, n: int, seed: int):
    n = min(int(n), len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def infer_domains(goal: Dict) -> List[str]:
    out = []
    for domain, val in goal.items():
        if domain in {'message', 'topic'}:
            continue
        if isinstance(val, dict) and any(bool(v) for v in val.values()):
            out.append(str(domain).lower())
    return sorted(set(out))


def classify_stream_domain(domains: Sequence[str]) -> str | None:
    ds = set(d.lower() for d in domains)
    if SOURCE_DOMAIN in ds and len(ds) == 1:
        return 'source_train'
    for d in ['hotel', 'restaurant', 'attraction']:
        if d in ds and len(ds) == 1:
            return d
    target = {'hotel', 'restaurant', 'attraction'}
    if len(ds & target) >= 2:
        return 'mixed_domain'
    return None


def build_prompt(context: Sequence[Tuple[str, str]]) -> str:
    lines = [
        'You are a helpful task-oriented dialogue assistant for travel services.',
        'Generate the next system response given the conversation history.',
        '',
        'Conversation:'
    ]
    for speaker, text in context[-6:]:
        role = 'User' if speaker == 'user' else 'System'
        lines.append(f'{role}: {text}')
    lines.append('System:')
    return '\n'.join(lines)


def extract_examples(data_root: str) -> Dict[str, List[Dict]]:
    zip_path = Path(data_root) / 'data/MULTIWOZ2.4.zip'
    if not zip_path.exists():
        raise FileNotFoundError(f'MultiWOZ zip not found: {zip_path}')
    by_domain: Dict[str, List[Dict]] = {'source_train': [], 'hotel': [], 'restaurant': [], 'attraction': [], 'mixed_domain': []}
    with zipfile.ZipFile(zip_path) as z:
        data = json.loads(z.read('MULTIWOZ2.4/data.json'))
        val_ids = set(z.read('MULTIWOZ2.4/valListFile.json').decode('utf-8').split())
        test_ids = set(z.read('MULTIWOZ2.4/testListFile.json').decode('utf-8').split())
    heldout = val_ids | test_ids
    for dialog_id, dialog in data.items():
        domains = infer_domains(dialog.get('goal', {}))
        stream_domain = classify_stream_domain(domains)
        if stream_domain is None:
            continue
        split = 'train' if dialog_id not in heldout else ('dev' if dialog_id in val_ids else 'test')
        turns = dialog.get('log', [])
        context: List[Tuple[str, str]] = []
        for idx, turn in enumerate(turns):
            speaker = 'user' if idx % 2 == 0 else 'system'
            text = normalize_text(str(turn.get('text', '')))
            if speaker == 'system' and context and text:
                by_domain[stream_domain].append({
                    'dialog_id': dialog_id,
                    'turn_id': idx,
                    'domains': domains,
                    'stream_domain': stream_domain,
                    'split': split,
                    'prompt': build_prompt(context),
                    'response': text,
                })
            context.append((speaker, text))
    return by_domain


class DialogueDataset(Dataset):
    def __init__(self, rows: Sequence[Dict], tokenizer, max_length: int = 512):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        prompt = str(row['prompt'])
        response = str(row['response'])
        # Preserve a supervised response when the conversation exceeds the context budget.
        if self.max_length < 2:
            raise ValueError("max_length must allow a prompt token and a response token")
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        answer_ids = self.tokenizer(' ' + response, add_special_tokens=False).input_ids
        answer_ids = answer_ids[:self.max_length - 2] + [self.tokenizer.eos_token_id]
        prompt_ids = prompt_ids[-(self.max_length - len(answer_ids)):]
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'prompt': prompt,
            'response': response,
            'domain': row.get('stream_domain', ''),
        }


def collate_dialogue(batch: Sequence[Dict], pad_id: int):
    max_len = max(len(x['input_ids']) for x in batch)
    input_ids = torch.full((len(batch), max_len), int(pad_id), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    prompts, responses, domains = [], [], []
    for i, item in enumerate(batch):
        n = len(item['input_ids'])
        input_ids[i, :n] = item['input_ids']
        labels[i, :n] = item['labels']
        attention_mask[i, :n] = 1
        prompts.append(item['prompt'])
        responses.append(item['response'])
        domains.append(item.get('domain', ''))
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels, 'prompt': prompts, 'response': responses, 'domain': domains}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        return self.base(x) + (self.dropout(x) @ a.t() @ b.t()) * self.scaling


def inject_lora(model: nn.Module, target_modules: Sequence[str], rank: int, alpha: float, dropout: float) -> int:
    target_modules = set(target_modules)
    count = 0
    for p in model.parameters():
        p.requires_grad = False
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                count += 1
    return count


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if '.lora_A' in k or '.lora_B' in k}


def load_lora_state(model: nn.Module, ckpt_path: str, strict: bool = False) -> Dict:
    obj = torch.load(ckpt_path, map_location='cpu')
    state = obj.get('lora_state_dict', obj)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_adapters = [key for key in missing if key.endswith(('.lora_A', '.lora_B'))]
    if strict and (unexpected or missing_adapters):
        raise RuntimeError(f'incompatible adapter checkpoint {ckpt_path}: missing={missing_adapters}, unexpected={unexpected}')
    return {'missing': list(missing), 'unexpected': list(unexpected), 'meta': obj.get('meta', {}) if isinstance(obj, dict) else {}}


def save_lora_checkpoint(path: str, model: nn.Module, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'lora_state_dict': lora_state_dict(model), 'meta': meta}, path)


def trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def set_lora_trainable(model: nn.Module, train_lm_head: bool = False) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = ('.lora_A' in name or '.lora_B' in name)
    if train_lm_head and hasattr(model, 'lm_head'):
        for p in model.lm_head.parameters():
            p.requires_grad = True


def _tokens(text: str) -> List[str]:
    return normalize_text(text).split()


def _ngram_counts(tokens: Sequence[str], n: int) -> Dict[Tuple[str, ...], int]:
    from collections import Counter
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hyps: Sequence[str], refs: Sequence[str], max_order: int = 4, smooth: float = 1.0) -> float:
    """Corpus BLEU-N with add-k smoothing, returned in [0, 1]."""
    matches = [0.0 for _ in range(max_order)]
    totals = [0.0 for _ in range(max_order)]
    hyp_len = 0
    ref_len = 0
    for hyp, ref in zip(hyps, refs):
        ht = _tokens(hyp)
        rt = _tokens(ref)
        hyp_len += len(ht)
        ref_len += len(rt)
        for order in range(1, max_order + 1):
            hc = _ngram_counts(ht, order)
            rc = _ngram_counts(rt, order)
            matches[order - 1] += sum((hc & rc).values())
            totals[order - 1] += max(sum(hc.values()), 0)
    if hyp_len == 0 or ref_len == 0:
        return 0.0
    precisions = []
    for m, t in zip(matches, totals):
        precisions.append((m + smooth) / (t + smooth))
    geo = math.exp(sum(math.log(max(pv, 1e-12)) for pv in precisions) / max_order)
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - float(ref_len) / max(float(hyp_len), 1.0))
    return float(max(0.0, min(1.0, bp * geo)))


def distinct_n(hyps: Sequence[str], n: int) -> float:
    grams = []
    for hyp in hyps:
        toks = _tokens(hyp)
        grams.extend(tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))
    if not grams:
        return 0.0
    return float(len(set(grams)) / max(len(grams), 1))


def unigram_f1(pred: str, ref: str) -> float:
    p = _tokens(pred)
    r = _tokens(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    from collections import Counter
    cp, cr = Counter(p), Counter(r)
    overlap = sum((cp & cr).values())
    if overlap <= 0:
        return 0.0
    prec = overlap / max(len(p), 1)
    rec = overlap / max(len(r), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-12))


def decode_response(text: str) -> str:
    if 'System:' in text:
        text = text.split('System:')[-1]
    return normalize_text(text.split('</s>')[0])


@torch.no_grad()
def evaluate_dialogue(model, tokenizer, loader, device, max_gen_batches: int = 1, max_new_tokens: int = 48) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    f1s: List[float] = []
    hyps: List[str] = []
    refs_all: List[str] = []
    n = 0
    for bi, batch in enumerate(loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        losses.append(float(out.loss.detach().item()))
        if max_gen_batches < 0 or bi < max_gen_batches:
            prompts = batch['prompt']
            refs = batch['response']
            enc = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=int(os.environ.get('DA_MAX_PROMPT_TOKENS', '384'))).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
            for i in range(gen.shape[0]):
                new_ids = gen[i, enc['input_ids'].shape[1]:]
                hyp = decode_response(tokenizer.decode(new_ids, skip_special_tokens=True))
                ref = refs[i]
                hyps.append(hyp)
                refs_all.append(ref)
                f1s.append(unigram_f1(hyp, ref))
        n += int(input_ids.shape[0])
    loss = float(np.mean(losses)) if losses else 0.0
    bleu = corpus_bleu(hyps, refs_all, max_order=4) if hyps else 0.0
    return {
        'eval_loss': loss,
        'eval_ppl': float(math.exp(min(loss, 20.0))),
        'response_bleu': float(bleu),
        'response_bleu_pct': float(100.0 * bleu),
        'response_f1': float(np.mean(f1s)) if f1s else 0.0,
        'distinct_1': distinct_n(hyps, 1) if hyps else 0.0,
        'distinct_2': distinct_n(hyps, 2) if hyps else 0.0,
        'num_generated_examples': int(len(hyps)),
        'num_eval_examples': int(n),
    }
