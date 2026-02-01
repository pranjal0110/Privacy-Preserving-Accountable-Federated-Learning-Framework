import pickle
import numpy as np
import base64
import os
import requests
import time
import logging
import sys
from typing import Dict, List, Tuple

# Cryptography imports
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa, ec
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UpdateUtils")

# PATHS
PROJECT_ROOT = "/content/drive/MyDrive/fed-hospital-project"
KEYS_DIR = os.path.join(PROJECT_ROOT, "src", "keys")

# ==============================================================================
#  STRICT KEY LOADING (No Generation Allowed)
# ==============================================================================
def get_key_pair(cid, gm_url="http://localhost:5001/register"):
    """
    STRICT MODE: Loads existing key from disk. 
    CRASHES if key is missing. NEVER generates a new one.
    """
    key_filename = f"client_state_{cid}.pkl"
    key_path = os.path.join(KEYS_DIR, key_filename)
    
    private_key = None

    # 1. READ ONLY
    if not os.path.exists(key_path):
        logger.error(f"❌ [{cid}] FATAL: Key file missing at {key_path}")
        logger.error(f"   Run the 'Pre-Bake' script first!")
        sys.exit(1) # Crash intentionally

    try:
        with open(key_path, "rb") as f:
            data = pickle.load(f)
            if isinstance(data, dict) and "private_key" in data:
                private_key = serialization.load_pem_private_key(
                    data["private_key"], password=None
                )
            logger.info(f"[{cid}] ✅ Loaded Persistent Key from {key_filename}")
    except Exception as e:
        logger.error(f"❌ [{cid}] FATAL: Key file corrupt: {e}")
        sys.exit(1) # Crash intentionally

    # 2. Register (Idempotent)
    # We still register to tell GM "I am here", but we NEVER change the key.
    public_key = private_key.public_key()
    pem_public = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode('utf-8')

    for attempt in range(5):
        try:
            payload = {"client_id": cid, "pubkey_pem": pem_public}
            r = requests.post(gm_url, json=payload, timeout=5)
            if r.status_code == 200:
                logger.info(f"[{cid}] Identity Verified with GM.")
                break
        except Exception:
            time.sleep(2)

    return private_key

# ==============================================================================
#  CRYPTO HELPERS
# ==============================================================================
def load_public_key(path: str):
    with open(path, "rb") as f:
        return serialization.load_pem_public_key(f.read())

def sign_bytes(private_key, data_blob):
    if isinstance(private_key, ec.EllipticCurvePrivateKey):
        return private_key.sign(data_blob, ec.ECDSA(hashes.SHA256()))
    raise TypeError("Unsupported key type")

def verify_signature(public_key, data_blob, signature):
    try:
        if isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(signature, data_blob, ec.ECDSA(hashes.SHA256()))
            return True
    except Exception:
        return False
    return False

# ==============================================================================
#  SERIALIZATION
# ==============================================================================
def state_dict_to_numpy(state_dict) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in state_dict.items():
        try:
            import torch
            if isinstance(v, torch.Tensor):
                out[k] = v.cpu().detach().numpy().copy()
            else:
                out[k] = np.asarray(v).copy()
        except Exception:
            out[k] = np.asarray(v).copy()
    return out

def serialize_numpy_state(numpy_state: Dict[str, np.ndarray], meta: dict=None) -> bytes:
    payload = {"meta": meta or {}, "state": {k: v for k, v in numpy_state.items()}}
    return pickle.dumps(payload, protocol=4)

def fedavg_aggregate_named(state_list, weights=None):
    if not state_list: return {}
    keys = list(state_list[0].keys())
    agg = {}
    weights = weights or [1.0]*len(state_list)
    total_w = sum(weights)
    for k in keys:
        acc = sum(s[k] * (w/total_w) for s, w in zip(state_list, weights))
        agg[k] = acc
    return agg
