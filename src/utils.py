import os
import re
import json
import torch
import yaml
import string
import numpy as np
from typing import List, Union
from collections import Counter

from transformers import AutoModelForCausalLM, AutoTokenizer


# ------------------------------------------ llm model ------------------------------------------

def get_model_path(model_name, config=None):
    from src.runtime import load_config
    from pathlib import Path
    config = config if config is not None else load_config()
    path = config["models"].get(model_name)
    if not path:
        raise ValueError(f"No verified model path configured for {model_name}; update config.models")
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(f"Missing model config at {path}")
    return str(path)


def get_model(model_name, max_new_tokens=128, config=None):
    print(f'Loading {model_name}...')
    model_path = get_model_path(model_name, config=config)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="auto",
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    generation_config = dict(
        num_beams=1, 
        do_sample=False,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        # temperature=0.9,
        # top_p=0.8
    )
    return model, tokenizer, generation_config


def model_generate(prompt, model, tokenizer, generation_config):
    messages = [
        {'role': 'user', 'content': prompt}
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True
    )
    input_len = len(input_ids)
    input_ids = torch.tensor(input_ids).unsqueeze(0).to(model.device)
    output = model.generate(
        input_ids, 
        attention_mask = torch.ones(input_ids.shape).to(model.device),
        **generation_config
    )
    output = output.sequences[0][input_len:]
    text = tokenizer.decode(output, skip_special_tokens=True)
    return text


def _get_prompt(question, passages=None, answer=None):
    question = question.strip()
    if not question.endswith('?'):
        question = question.strip() + '?'
    elif question.endswith(' ?'):
        question = (question[:-1]).strip() + '?'
     
    if passages and not isinstance(passages, list):
        passages = [passages]
    
    if answer is None:
        answer = ""
    else:
        answer = str(answer).strip()
        if not answer.endswith('.'):
            answer += "."
    return question, passages, answer

USER_PROMPT_LORA = "You should answer the question by referring to the knowledge provided below and integrating your own knowledge.\n\
{passages}\n\n\
Question: {question}"
ASSISTANT_PROMPT = "Answer: {answer}"

def get_prompt(tokenizer, question, passages=None, answer=None):
    question, passages, answer = _get_prompt(question, passages, answer)
    contexts = ""
    if passages:
        for pid, psg in enumerate(passages):
            contexts += f"Passage {pid+1}: {psg}\n"
    user_content = USER_PROMPT_LORA.format(question=question, passages=contexts)
    assistant_content = ASSISTANT_PROMPT.format(answer=answer)

    messages = [{
        "role": "user",
        "content": user_content,
    }]

    inputs = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True)
    inputs += tokenizer.encode(assistant_content, add_special_tokens=False)
    return inputs



# --------------------------------------- evaluate ----------------------------------------

from src.evaluation import BaseDataset, evaluate

# --------------------------------------- dataset ----------------------------------------

def id2psg(id, aug_list):
    if hasattr(aug_list, 'passage'):
        return aug_list.passage(id)
    for aug in aug_list:
        for psg in aug['passages']:
            if str(id) == str(psg['id']):
                return psg['passage']
    raise Exception(f"id {id} not found")

def id2aug(id, aug_list):
    if hasattr(aug_list, 'augmentation'):
        return aug_list.augmentation(id)
    for aug in aug_list:
        for aaa in aug['augments']:
            if str(id) == str(aaa['id']):
                return aaa
    raise Exception(f"id {id} not found")


def load_bitpacked_mask(mask_path):
    bitpacked_mask_dict = torch.load(mask_path, weights_only=False)
    dense_mask_dict = {}

    for name, data in bitpacked_mask_dict.items():
        shape = data['shape']
        bitpacked = data['bitpack']
        length = data['length']

        unpacked = np.unpackbits(bitpacked, bitorder='little')[:length]
        dense_mask = torch.tensor(unpacked.reshape(shape)).float()
        dense_mask_dict[name] = dense_mask

    return dense_mask_dict


# --------------------------------------- communication ----------------------------------------
import os
import sys
def get_size(obj_or_path):
    if isinstance(obj_or_path, str) and os.path.exists(obj_or_path):
        if os.path.isdir(obj_or_path):
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(obj_or_path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if os.path.isfile(fp):
                        total_size += os.path.getsize(fp)
            size_b = total_size
        elif os.path.isfile(obj_or_path):
            size_b = os.path.getsize(obj_or_path)
        else:
            size_b = sys.getsizeof(obj_or_path)
    
    else:
        seen_ids = set()
        def inner_size(o):
            obj_id = id(o)
            if obj_id in seen_ids:
                return 0
            seen_ids.add(obj_id)

            size = sys.getsizeof(o)

            if isinstance(o, dict):
                size += sum(inner_size(k) + inner_size(v) for k, v in o.items())
            elif hasattr(o, '__dict__'):
                size += inner_size(vars(o))
            elif hasattr(o, '__iter__') and not isinstance(o, (str, bytes, bytearray)):
                size += sum(inner_size(i) for i in o)
            return size

        size_b = inner_size(obj_or_path)

    size_mb = size_b / (1024 * 1024)
    return size_mb


def device_precision(config, device_id):
    """Resolve explicit device registration; never infer from selected_bits."""
    mapping = {str(key): value for key, value in config['offline']['device_bits'].items()}
    bits = mapping[str(device_id)]
    if bits not in (2, 3, 4, 8):
        raise ValueError(f'Unsupported device precision: {bits}')
    return bits


def artifact_directories(config, dataset_name, dataset_type, model_name, bits):
    """Shared offline/online paths for precision-specific LoRA and mask artifacts."""
    from pathlib import Path
    from src.data import dataset_split
    t = config['train']
    root = (Path(t['save_dir']) / config['project']['artifact_namespace']
            / config['project'].get('artifact_variant', 'default')
            / dataset_split(config) / dataset_name / dataset_type / model_name
            / f"C={config['offline']['clustering']['C']}le={t['lora_epoch']}" / f'{bits}bit')
    mask_setting = (f"mask_me={t['mask_epoch']}lambda_l1={float(t['lambda_l1']):g}"
                    f"lambda_reliability={float(t.get('lambda_reliability', 0)):g}")
    return str(root / 'lora'), str(root / mask_setting)
