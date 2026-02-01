import sys, os, logging, base64, flwr as fl, torch, numpy as np
from sklearn.metrics import accuracy_score

if "/content/drive/MyDrive/fed-hospital-project/src" not in sys.path:
    sys.path.append("/content/drive/MyDrive/fed-hospital-project/src")
import update_utils, baseline_client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Hospital2")

PROJECT_ROOT = "/content/drive/MyDrive/fed-hospital-project"
DATA_PATH = os.path.join(PROJECT_ROOT, "data")

class FLClient(fl.client.NumPyClient):
    def __init__(self, cid=2):
        self.cid = cid
        self.device = torch.device("cpu")
        self.TARGET_SHAPE = 8
        
        try:
            raw_X_tr = np.load(os.path.join(DATA_PATH, f"client{cid}_X_train.npy"))
            self.y_tr = np.load(os.path.join(DATA_PATH, f"client{cid}_y_train.npy"))
            raw_X_val = np.load(os.path.join(DATA_PATH, f"client{cid}_X_val.npy"))
            self.y_val = np.load(os.path.join(DATA_PATH, f"client{cid}_y_val.npy"))
            
            # Robust Data Alignment
            self.X_tr = self.align_data_shape(raw_X_tr, self.TARGET_SHAPE)
            self.X_val = self.align_data_shape(raw_X_val, self.TARGET_SHAPE)
            
            logger.info(f"✅ Data Loaded & Aligned: {self.X_tr.shape}")
            self.model = baseline_client.TabularMLP(self.TARGET_SHAPE).to(self.device)
        except Exception as e:
            logger.error(f"Init failed: {e}")
            sys.exit(1)
        
        self.privkey = update_utils.get_key_pair(f"hospital{cid}")

    def align_data_shape(self, data, target_dim):
        rows, current_dim = data.shape
        if current_dim == target_dim: return data
        if current_dim > target_dim: return data[:, :target_dim]
        padding = np.zeros((rows, target_dim - current_dim))
        return np.hstack((data, padding))

    def get_parameters(self, config):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        keys = list(state_dict.keys())
        for i, k in enumerate(keys):
            if i < len(parameters):
                state_dict[k] = torch.tensor(parameters[i]).to(self.device)
        self.model.load_state_dict(state_dict, strict=False)

    def fit(self, parameters, config):
        try:
            # 1. Load Server Weights
            self.set_parameters(parameters)

            # 2. Train
            new_state_numpy, n, loss = baseline_client.train_local_mlp(
                self.X_tr, self.y_tr, device=str(self.device), epochs=3, global_state=None
            )
            
            # 3. Log Accuracy (The Fix!)
            tensor_state = {
                k: torch.tensor(v).to(self.device) for k, v in new_state_numpy.items()
            }
            self.model.load_state_dict(tensor_state)

            self.model.eval()
            with torch.no_grad():
                out = self.model(torch.tensor(self.X_tr).float().to(self.device))
                acc = accuracy_score(self.y_tr, torch.argmax(out, dim=1).cpu().numpy())
            logger.info(f"✅ [Round {config.get('server_round','?')}] Train Loss: {loss:.4f} | Acc: {acc:.4f}")

            # 4. Attack Logic (on NumPy dict)
            # Create a copy so we don't mess up the tensor state we just loaded
            attack_state = {k: v.copy() for k, v in new_state_numpy.items()}
            
            if int(config.get("server_round", 0)) == 2:
                logger.warning(f"🚨 [Round 2] Injecting NOISE Attack...")
                for k in attack_state:
                    attack_state[k] += np.random.normal(0, 4.0, attack_state[k].shape)

            # 5. Sign & Return
            blob = update_utils.serialize_numpy_state(attack_state, meta={})
            sig = update_utils.sign_bytes(self.privkey, blob)
            
            return [attack_state[k] for k in list(self.model.state_dict().keys())], n, {
                "signature_b64": base64.b64encode(sig).decode(),
                "serialized_blob_b64": base64.b64encode(blob).decode()
            }

        except Exception as e:
            logger.error(f"❌ TRAINING FAILED: {e}")
            return [], 0, {}

    def evaluate(self, parameters, config):
        try:
            self.set_parameters(parameters)
            self.model.eval()
            with torch.no_grad():
                out = self.model(torch.tensor(self.X_val).float().to(self.device))
                loss = torch.nn.functional.cross_entropy(out, torch.tensor(self.y_val).long().to(self.device)).item()
                acc = accuracy_score(self.y_val, torch.argmax(out, dim=1).cpu().numpy())
            return float(loss), len(self.X_val), {"accuracy": float(acc)}
        except: return 0.0, 0, {}

if __name__ == "__main__":
    CERT_DIR = "/content/drive/MyDrive/fed-hospital-project/certificates"
    if os.path.exists(os.path.join(CERT_DIR, "ca.crt")):
        with open(os.path.join(CERT_DIR, "ca.crt"), "rb") as f: root_ca = f.read()
        fl.client.start_numpy_client(server_address="localhost:9091", client=FLClient(2), root_certificates=root_ca)
    else:
        fl.client.start_numpy_client(server_address="localhost:9091", client=FLClient(2))
