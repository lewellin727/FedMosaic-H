from src.data import load_dataset, dataset_split
import os
import gc
import torch
import time
import json
import random
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from tqdm import tqdm
from src.utils import *
from src.cluster import *
from src.train import *

def offline(root_dir, dataset_name, model_name, augment_model, dataset_type, config):
   from pathlib import Path
   from src.quant import load_quantized_model
   from src.quant.common import resolve
   if Path(get_model_path(model_name, config)).resolve() != resolve(config['quant']['base_model_path']).resolve():
      raise ValueError('Device quantized bases must match the requested model')
   data = load_dataset(config, dataset_name, dataset_type, require_devices=True,
                       augment_model=augment_model,
                       filter_incomplete_augmentations=True)
   # Resolve every registered device before producing training artifacts.
   bits_by_device = {str(d): device_precision(config, d) for d in data.devices}
   print('Start device data clustering...')
   clustering(root_dir, dataset_name, dataset_type, data.devices, config, data=data)
   C = config['offline']['clustering']['C']
   doc_clusters = load_clustered_doc(data.path / f'C={C}/clu.json', data, augment_model)
   for bits in sorted(set(bits_by_device.values())):
      clusters = [c for c in doc_clusters if bits_by_device[str(c.device_id)] == bits]
      if not clusters:
         continue
      lora_dir, mask_dir = artifact_directories(config, dataset_name, dataset_type, model_name, bits)
      print(f'Loading {bits}-bit base for {len(clusters)} clusters...')
      model, tokenizer = load_quantized_model(bits=bits, device='cuda:0', for_training=True, config=config)
      try:
         for index, cluster in enumerate(clusters):
            print(f'{bits}-bit cluster {index + 1}/{len(clusters)}: device={cluster.device_id}')
            train_lora(cluster, model, tokenizer, lora_dir, config)
            train_mask_with_fixed_lora_cluster(cluster, model, tokenizer, lora_dir, mask_dir,
                                               config, source_bits=bits)
      finally:
         del model, tokenizer
         gc.collect()
         torch.cuda.empty_cache()


def load_clustered_doc(cluster_path, data, augment_model):
   cluster = json.load(open(os.path.join(cluster_path), 'r', encoding='utf-8'))
   augment = data

   def get_cluster(c_list, s_id, c_id):
      for c in c_list:
         if c.device_id == s_id and c.cluster_id == c_id:
            return c
      return None
   
   cluster_list = []
   for device_id, device_data in cluster.items():
      for doc_id, cluster_id in device_data.items():
         passage = id2psg(doc_id, augment)
         aug_item = id2aug(doc_id, augment)
         doc = Document(passage, aug_item, augment_model)
         tar_cluster = get_cluster(cluster_list, device_id, cluster_id)
         if tar_cluster is None:
            tar_cluster = DocCluster(device_id, cluster_id, [doc])
            cluster_list.append(tar_cluster)
         else:
            tar_cluster.Documents.append(doc)
   return cluster_list
