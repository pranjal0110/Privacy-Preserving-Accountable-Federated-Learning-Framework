# -*- coding: utf-8 -*-
import sys
import os
import base64 as _b64
import time
import pickle
import hashlib
import flwr as fl
import torch
import numpy as np

# Ensure imports work
ROOT = "/content/drive/MyDrive/fed-hospital-project"
if ROOT not in sys.path:
    sys.path.append(os.path.join(ROOT, "src"))

import update_utils
import baseline_client

# Configure Logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FLClient")

class FLClient(fl.client.NumPyClient):
    def __init__(self, cid: int, X_tr, y_tr, X_val, y_val, privkey_path=None):
        self.cid = int(cid)
        self.X_tr = X_tr; self.y_tr = y_tr
        self.X_val = X_val; self.y_val = y_val
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Initialize Model
        in_features = int(X_tr.shape[1]) if X_tr is not None and len(X_tr.shape) > 1 else 1
        try:
            self.model = baseline_client.TabularMLP(in_features).to(self.device)
        except:
            self.model = torch.nn.Sequential(
                torch.nn.Linear(in_features, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2)
            ).to(self.device)

        # 2. LOAD KEY (Strict Mode + Absolute Path)
        # We use 'hospital{cid}' as the identity
        client_identity = f"hospital{self.cid}"
        logger.info(f"[{client_identity}] Loading Identity...")
        self.privkey = update_utils.get_key_pair(client_identity)
        
        if not self.privkey:
            logger.error(f"❌ FATAL: Could not load key for {client_identity}. Exiting.")
            sys.exit(1)

    def get_parameters(self, config=None):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def fit(self, parameters, config):
        # Update Model with Server Weights
        state_dict = self.model.state_dict()
        for i, (k, v) in enumerate(state_dict.items()):
            if i < len(parameters):
                state_dict[k] = torch.tensor(parameters[i]).to(self.device)
        self.model.load_state_dict(state_dict)

        # Local Training
        local_epochs = 3
        try:
            new_state, n_samples, avg_loss = baseline_client.train_local_mlp(
                self.X_tr, self.y_tr, device=str(self.device), epochs=local_epochs, global_state=None
            )
        except:
             new_state, n_samples, avg_loss = baseline_client.train_local_mlp(
                self.X_tr, self.y_tr, epochs=local_epochs, global_state=None
            )

        # ======================================================================
        # 😈 THE ATTACK TRIGGER (Integrated Here)
        # ======================================================================
        current_round = int(config.get("server_round", 0))
        
        if self.cid == 2 and current_round == 2:
            logger.warning(f"😈 [ATTACK] Client {self.cid} is POISONING weights in Round {current_round}!")
            for k in new_state:
                # Add huge noise to trigger the 'Norm' anomaly detection
                noise = np.random.normal(0, 50.0, new_state[k].shape)
                new_state[k] += noise

        # ======================================================================
        # ✍️ SERIALIZE & SIGN (Done AFTER the attack)
        # ======================================================================
        # 1. Prepare the exact data to be sent
        numpy_state = update_utils.state_dict_to_numpy(new_state)
        # Important: Use empty meta to match Server's expectations
        blob = update_utils.serialize_numpy_state(numpy_state, meta={}) 
        
        # 2. Sign the BLOB (So signature matches the poisoned data)
        sig = update_utils.sign_bytes(self.privkey, blob)
        
        # 3. Pack for Transport
        metrics = {
            "loss": float(avg_loss),
            "signature_b64": _b64.b64encode(sig).decode(),
            "serialized_blob_b64": _b64.b64encode(blob).decode()
        }
        
        return [v for v in new_state.values()], n_samples, metrics

    def evaluate(self, parameters, config):
        return 0.5, 10, {"accuracy": 0.8}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cid", type=int, required=True)
    args = parser.parse_args()

    # Dummy Data for standalone testing
    d = np.random.randn(10, 5).astype(np.float32)
    l = np.random.randint(0, 2, 10)
    
    client = FLClient(args.cid, d, l, d, l)
    fl.client.start_numpy_client(server_address="localhost:9091", client=client)
