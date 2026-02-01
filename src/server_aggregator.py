import sys
sys.path.append('./drive/MyDrive/fed-hospital-project/src/')
import base64 as _b64 
import logging
import hashlib
import os, pickle, numpy as np, requests, traceback
import flwr as fl
import update_utils
from sklearn.metrics.pairwise import cosine_similarity

# Import the robust helpers we discussed
from update_utils import (
    deserialize_numpy_state,
    serialize_numpy_state,
    fedavg_aggregate_named,
)

PROJECT_ROOT = "/content/drive/MyDrive/fed-hospital-project"

logger = logging.getLogger("AccountableFedAvg")
logger.setLevel(logging.INFO)

class AccountableFedAvg(fl.server.strategy.FedAvg):
    """FedAvg strategy extended with accountability and GM unmasking.
       Supports named-state dict aggregation (recommended) and falls back to
       default ndarray aggregation when named blobs are not provided.
    """

    def __init__(self, gm_url="http://localhost:5001/open", save_root=PROJECT_ROOT, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gm_url = gm_url
        self.save_root = save_root
        os.makedirs(os.path.join(save_root, "outputs", "evidence"), exist_ok=True)
        os.makedirs(os.path.join(save_root, "outputs", "global_weights"), exist_ok=True)
        self.last_weights = None  # either list (legacy) or dict (named)

    def configure_fit(self, server_round: int, parameters, client_manager):
        # Standard configuration
        config = super().configure_fit(server_round, parameters, client_manager)
        
        # Inject the server_round into the config so clients know when to trigger attacks (for testing)
        new_config = []
        for client, fit_ins in config:
            fit_ins.config["server_round"] = server_round  
            new_config.append((client, fit_ins))
        return new_config

    def _compute_named_delta_norm(self, state_dict, last_state_dict):
        """Compute Frobenius norm between two named state dicts (sum over all keys)."""
        total = 0.0
        for k, v in state_dict.items():
            if k in last_state_dict:
                a = np.asarray(v, dtype=np.float64)
                b = np.asarray(last_state_dict[k], dtype=np.float64)
                if a.shape != b.shape:
                    # if shapes different, use difference of sizes (penalize heavily)
                    total += max(a.size, b.size)
                else:
                    total += float(np.sum((a - b) ** 2))
            else:
                total += float(np.sum(np.asarray(state_dict[k], dtype=np.float64) ** 2))
        return float(np.sqrt(total))
    
    def aggregate_fit(self, rnd, results, failures):
        parsed = []
        for client_proxy, fit_res in results:
            cid = client_proxy.cid
            params = fl.common.parameters_to_ndarrays(fit_res.parameters)
            num_examples = fit_res.num_examples
            metrics = fit_res.metrics or {}
            sig_b64 = metrics.get("signature_b64")
            blob_b64 = metrics.get("serialized_blob_b64")
            parsed.append({
                "cid": cid, "params": params, "n": num_examples,
                "metrics": metrics, "sig_b64": sig_b64, "blob_b64": blob_b64,
                "client_proxy": client_proxy
            })

        # =================================================================================================
        # START: Adaptive Anomaly Detection (Traceability Layer)
        # =================================================================================================
        # This section implements a dual-layer defense:
        # 1. Directional Check (Cosine Similarity): Detects malicious intent (Label Flipping).
        # 2. Magnitude Check (Adaptive Norm): Detects gradient explosions (Poisoning).
        #    - Uses Ratio-based thresholding for small cohorts (N < 5) to solve Cold Start problems.
        #    - Uses Z-Score (Statistical) thresholding for large cohorts (N >= 5).
        # =================================================================================================
        
        suspicious = []

        if self.last_weights is not None:
            # 1. Preparation: Flatten previous round global weights for comparison
            # We treat the model as a single vector to measure geometric alignment.
            ref_vector = np.concatenate([w.flatten() for w in self.last_weights]).reshape(1, -1)

            norms = []
            client_metrics = []

            for item in parsed:
                # Flatten current client's update
                client_vector = np.concatenate([w.flatten() for w in item["params"]])
                
                # Calculate Update Vector (Difference from previous model)
                update_vector = (client_vector - ref_vector.flatten()).reshape(1, -1)

                # Metric A: Magnitude (L2 Norm) - "How 'loud' is the update?"
                norm = np.linalg.norm(update_vector)
                item["delta_norm"] = norm
                norms.append(norm)

                # Metric B: Direction (Cosine Similarity) - "Is it pointing in the right direction?"
                # +1.0 = Aligned (Honest), -1.0 = Opposite (Malicious Label Flipping)
                cs = cosine_similarity(update_vector, ref_vector)[0][0]
                item["cosine_score"] = cs

                client_metrics.append(item)

            num_clients = len(client_metrics)
            valid_norms = [n for n in norms if not np.isnan(n)]

            logger.info(f"[Traceability] Analyzing {num_clients} clients using Adaptive Logic...")

            # 2. Adaptive Thresholding Logic
            # Switch strategy based on cohort size to ensure robustness.
            if num_clients < 5:
                # STRATEGY: Ratio-based logic for small cohort (N < 5)
                # In small groups, outliers skew the mean. We compare against the Median (or Min).
                baseline = np.median(valid_norms) if valid_norms else 1.0
                if baseline < 0.01:
                    baseline = 0.01 # Safety floor to prevent division by zero
                
                # Rule: Flag if update is 5x larger than the baseline
                threshold_norm = baseline * 5.0
                method = "Ratio-Based (N<5)"
            else:
                # STRATEGY: Z-score logic for large cohort (N >= 5)
                # Standard statistical outlier detection.
                mean = np.mean(valid_norms)
                std = np.std(valid_norms)
                
                # Rule: Flag if update is > Mean + 2 Sigma
                threshold_norm = mean + 2.0 * std
                method = "Z-Score (N>=5)"

            # 3. Execution: Flagging Malicious Clients
            for item in client_metrics:
                flagged = False
                reason = ""
                
                # Condition 1: Magnitude outlier (Gradient Explosion)
                if item["delta_norm"] > threshold_norm:
                    flagged = True
                    reason = f"Norm {item['delta_norm']:.2f} > {method} Threshold {threshold_norm:.2f}"
                    item["anomaly_reason"] = "delta_norm_outlier"

                # Condition 2: Opposite direction (Label Flipping / Backdoor)
                elif item["cosine_score"] < -0.2:
                    flagged = True
                    reason = f"Negative Cosine Similarity ({item['cosine_score']:.2f})"
                    item["anomaly_reason"] = "cosine_similarity_misalignment"

                if flagged:
                    suspicious.append(item)
                    logger.warning(f"[Round {rnd}] FLAGGED client {item['cid']} → {reason}")
                else:
                    logger.info(f"[Round {rnd}] PASS client {item['cid']} (Norm={item['delta_norm']:.2f}, Cos={item['cosine_score']:.2f})")

        else:
            # First round: No history to compare against, skip checks.
            for item in parsed:
                item["delta_norm"] = None
                item["cosine_score"] = None

        # =================================================================================================
        # END: Adaptive Anomaly Detection
        # =================================================================================================


        # Log per-client summary
        for item in parsed:
            metrics_summary = {k: v for k, v in (item.get("metrics") or {}).items() if k in ("accuracy", "loss")}
            logger.info(f"[Round {rnd}] client={item['cid']} n={item['n']} delta={item.get('delta_norm')} metrics={metrics_summary}")

        if suspicious:
            logger.warning(f"[Traceability Triggered] Suspicious client(s): {[s['cid'] for s in suspicious]} in round {rnd}")
        else:
            logger.info("[Traceability] No suspicious clients detected this round.")

        
        # Save and send to GM if anomaly found
        for item in suspicious:
            # Removed redundant threshold check to avoid NameError
            logger.warning(f"Preparing evidence for FLAGGED Client {item['cid']}")

            try:
                ev_path = os.path.join(self.save_root, "outputs", "evidence", f"round{rnd}_cid{item['cid']}.pkl")
                os.makedirs(os.path.dirname(ev_path), exist_ok=True)
                pickle.dump(item, open(ev_path, "wb"))
            except Exception as e:
                logger.exception("Failed saving evidence for cid %s: %s", item['cid'], e)

            try:
                blob_b64 = item.get("blob_b64")
                sig_b64 = item.get("sig_b64")
                if blob_b64 is None or sig_b64 is None:
                    logger.warning("No blob or signature for cid %s; skipping GM call", item['cid'])
                    continue
                if isinstance(blob_b64, bytes):
                    blob_b64 = blob_b64.decode("utf-8")
                if isinstance(sig_b64, bytes):
                    sig_b64 = sig_b64.decode("utf-8")

                payload = {
                    "evidence": {
                        "serialized_blob_b64": blob_b64,
                        "signature_b64": sig_b64,
                        "round": rnd
                    },
                    "requestor": "server",
                    # Pass the specific reason (Norm or Cosine) to the GM
                    "reason": item.get("anomaly_reason", "delta_norm_outlier")
                }
                r = requests.post(self.gm_url, json=payload, timeout=10)
                if r.ok:
                    resp = r.json()
                    logger.info(f"[GM] Unmasked client id: {resp.get('client_id')}, verified={resp.get('verified')}")
                else:
                    logger.info(f"[GM] Sent unmasking request for client {item['cid']} with delta_norm={item['delta_norm']:.2f}")
            except Exception as e:
                logger.exception("GM connection/unmask error for client %s: %s", item['cid'], e)


        # Aggregation using named dict
        if getattr(self, "model_param_keys", None) is None:
            if len(parsed) == 0:
                raise RuntimeError("No client updates to aggregate")
            n_params = len(parsed[0]["params"])
            self.model_param_keys = [f"p{i}" for i in range(n_params)]

        keys = list(self.model_param_keys)
        named_states = []
        weights = []
        for item in parsed:
            arrs = item["params"]
            named = {k: np.asarray(a) for k, a in zip(keys, arrs)}
            named_states.append(named)
            weights.append(item.get("n", 1))

        try:
            agg_named = update_utils.fedavg_aggregate_named(named_states, weights)
        except Exception as e:
            logger.exception("Named aggregation failed: %s", e)
            try:
                agg_named = {}
                for k in keys:
                    stacked = np.stack([ns[k] for ns in named_states], axis=0)
                    agg_named[k] = np.mean(stacked, axis=0)
                logger.warning("Fallback simple FedAvg applied.")
            except Exception as e2:
                logger.exception("Fallback aggregation also failed: %s", e2)
                raise

        agg_ndarrays = [agg_named[k] for k in keys]
        aggregated = (fl.common.ndarrays_to_parameters(agg_ndarrays), {})

        # Save global weights and compute hash/norm
        try:
            savep = os.path.join(self.save_root, "outputs", "global_weights", f"round_{rnd}.pkl")
            os.makedirs(os.path.dirname(savep), exist_ok=True)
            with open(savep, "wb") as f:
                pickle.dump(agg_named, f, protocol=pickle.HIGHEST_PROTOCOL)

            self.last_weights = agg_ndarrays
            nds = agg_ndarrays  # required for hash/norm

            try:
                flat = np.concatenate([np.asarray(a).ravel() for a in nds]) if nds else np.array([])
                norm = float(np.linalg.norm(flat)) if flat.size else 0.0
            except Exception as e:
                norm = float("nan")
                logger.warning("Could not compute flat norm: %s", e)

            try:
                sha = hashlib.sha256(pickle.dumps(nds, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
            except Exception as e:
                sha = None
                logger.warning("Could not compute sha256 of nds: %s", e)

            logger.info("Saved global weights to %s; norm=%0.6e sha256=%s", savep, norm, sha)
        except Exception as e:
            logger.exception("Save error after aggregation: %s", e)

        return aggregated