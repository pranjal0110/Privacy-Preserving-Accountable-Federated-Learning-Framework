import sys, os, logging, hashlib, pickle, numpy as np, requests, flwr as fl

# Ensure we can import update_utils from the same directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import update_utils

PROJECT_ROOT = "/content/drive/MyDrive/fed-hospital-project"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AccountableFedAvg")
logger.setLevel(logging.INFO)

class AccountableFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, gm_url="http://localhost:5001/open", save_root=PROJECT_ROOT, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gm_url = gm_url
        self.save_root = save_root
        os.makedirs(os.path.join(save_root, "outputs", "evidence"), exist_ok=True)
        os.makedirs(os.path.join(save_root, "outputs", "global_weights"), exist_ok=True)
        self.last_weights = None 

    def configure_fit(self, server_round: int, parameters, client_manager):
        config = super().configure_fit(server_round, parameters, client_manager)
        new_config = []
        for client, fit_ins in config:
            fit_ins.config["server_round"] = server_round  
            new_config.append((client, fit_ins))
        return new_config
    
    def aggregate_fit(self, rnd, results, failures):
        parsed = []
        for client_proxy, fit_res in results:
            cid = client_proxy.cid
            # 🛡️ SAFETY CHECK: Ignore Failed Clients
            try:
                params = fl.common.parameters_to_ndarrays(fit_res.parameters)
                
                # If Client failed and returned [], SKIP IT.
                if not params or len(params) == 0:
                    logger.warning(f"⚠️ [Round {rnd}] Skipping Client {cid} (Empty Update / Failed).")
                    continue
                
                metrics = fit_res.metrics or {}
                parsed.append({
                    "cid": cid, "params": params, "n": fit_res.num_examples,
                    "metrics": metrics, "sig_b64": metrics.get("signature_b64"), 
                    "blob_b64": metrics.get("serialized_blob_b64")
                })
            except Exception as e:
                logger.warning(f"Skipping Client {cid} due to parse error: {e}")
                continue

        if not parsed:
            logger.error(f"❌ [Round {rnd}] No valid updates received! Skipping aggregation.")
            return None, {}

        # Anomaly Detection (Check norms)
        suspicious = []
        if self.last_weights is not None:
            ref_vector = np.concatenate([w.flatten() for w in self.last_weights]).reshape(1, -1)
            norms = []
            client_metrics = []

            for item in parsed:
                try:
                    client_vector = np.concatenate([w.flatten() for w in item["params"]])
                    # Shape check
                    if client_vector.shape != ref_vector.flatten().shape:
                        continue
                    
                    update_vector = (client_vector - ref_vector.flatten()).reshape(1, -1)
                    norm = np.linalg.norm(update_vector)
                    item["delta_norm"] = norm
                    norms.append(norm)
                    client_metrics.append(item)
                except: pass

            valid_norms = [n for n in norms if not np.isnan(n)]
            
            # Dynamic Threshold
            if len(valid_norms) > 0:
                if len(valid_norms) < 5:
                    baseline = np.min(valid_norms)
                    if baseline < 0.1: baseline = 0.1
                    threshold_norm = baseline * 5.0
                else:
                    threshold_norm = np.mean(valid_norms) + 2.0 * np.std(valid_norms)

                for item in client_metrics:
                    if item["delta_norm"] > threshold_norm:
                        msg = f"!!! [Round {rnd}] FLAGGED CLIENT {item['cid']} -> Norm {item['delta_norm']:.2f}"
                        suspicious.append(item)
                        logger.warning(msg)

        if suspicious:
            for item in suspicious:
                self.report_to_gm(item, rnd)
        
        return self.standard_aggregation(parsed)

    def aggregate_evaluate(self, server_round, results, failures):
        # Filter out failed evaluations (missing accuracy)
        valid = [r for _, r in results if "accuracy" in r.metrics]
        
        if not valid:
            logger.warning(f"⚠️ [Round {server_round}] No valid evaluation metrics received.")
            return None, {}
        
        # Calculate Weighted Averages
        total_examples = sum([r.num_examples for r in valid])
        weighted_acc = sum([r.metrics["accuracy"] * r.num_examples for r in valid]) / total_examples
        
        try:
            weighted_loss = sum([r.loss * r.num_examples for r in valid]) / total_examples
        except:
            weighted_loss = 0.0
        
        logger.info(f"📊 [Round {server_round}] Global Accuracy: {weighted_acc:.4f} | Global Loss: {weighted_loss:.4f}")
        return float(weighted_loss), {"accuracy": weighted_acc, "loss": weighted_loss}

    def report_to_gm(self, item, rnd):
        try:
            payload = {
                "evidence": {
                    "serialized_blob_b64": item.get("blob_b64"),
                    "signature_b64": item.get("sig_b64"),
                    "round": rnd
                },
                "requestor": "server", "reason": "delta_norm_outlier"
            }
            if payload["evidence"]["serialized_blob_b64"]:
                requests.post(self.gm_url, json=payload, timeout=5)
        except Exception:
            pass

    def standard_aggregation(self, parsed):
        if not parsed: return None, {}
        n_params = len(parsed[0]["params"])
        aggregated_ndarrays = []
        for i in range(n_params):
            weighted_sum = sum([item["params"][i] * item["n"] for item in parsed])
            total_examples = sum([item["n"] for item in parsed])
            aggregated_ndarrays.append(weighted_sum / total_examples)
        self.last_weights = aggregated_ndarrays
        return fl.common.ndarrays_to_parameters(aggregated_ndarrays), {}

if __name__ == "__main__":
    strategy = AccountableFedAvg(gm_url="http://localhost:5001/open", save_root=PROJECT_ROOT)
    
    # Check for SSL
    CERT_DIR = "/content/drive/MyDrive/fed-hospital-project/certificates"
    ca_cert = server_cert = server_key = None

    if os.path.exists(os.path.join(CERT_DIR, "server.crt")):
        with open(os.path.join(CERT_DIR, "ca.crt"), "rb") as f: ca_cert = f.read()
        with open(os.path.join(CERT_DIR, "server.crt"), "rb") as f: server_cert = f.read()
        with open(os.path.join(CERT_DIR, "server.key"), "rb") as f: server_key = f.read()
        print("--> Starting SECURE SSL Server on 9091...")
        fl.server.start_server(
            server_address="0.0.0.0:9091",
            config=fl.server.ServerConfig(num_rounds=3),
            strategy=strategy,
            certificates=(ca_cert, server_cert, server_key)
        )
    else:
        print("--> Starting INSECURE Server on 9091...")
        fl.server.start_server(
            server_address="0.0.0.0:9091",
            config=fl.server.ServerConfig(num_rounds=3),
            strategy=strategy
        )
