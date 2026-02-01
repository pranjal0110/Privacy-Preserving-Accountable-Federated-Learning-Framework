import sys
import os
import json
import base64
import logging

# Set up project root
PROJECT_ROOT = "/content/drive/MyDrive/fed-hospital-project"
src_path = os.path.join(PROJECT_ROOT, "src")

sys.path.append(src_path)
try:
    import update_utils
except ImportError:
    sys.path.append(os.getcwd())
    import update_utils

from flask import Flask, request, jsonify

app = Flask(__name__)

# --- CONFIGURATION ---
DB = os.path.join(PROJECT_ROOT, "src", "gm_db")
os.makedirs(DB, exist_ok=True)
PUBS = os.path.join(DB, "pubkeys")
os.makedirs(PUBS, exist_ok=True)
AUDIT = os.path.join(DB, "audit.log")

# Force unbuffered output helper
def log(msg):
    print(msg, flush=True)

log(f"--> GM Server Configured.")
log(f"--> Database Path: {DB}")

def audit(entry):
    try:
        with open(AUDIT, "a") as f:
            f.write(json.dumps(entry) + "\n")
        log(f"[AUDIT] Written: {entry}") 
    except Exception as e:
        log(f"[ERROR] Could not write to audit file: {e}")

@app.route("/register", methods=["POST"])
def register():
    try:
        j = request.get_json()
        cid = j.get("client_id")
        pem = j.get("pubkey_pem")

        if not cid or not pem:
            return jsonify({"status": "error"}), 400
        
        # Save key (Overwrites if exists)
        key_path = os.path.join(PUBS, f"{cid}.pem")
        with open(key_path, "wb") as f:
            f.write(pem.encode())

        log(f"[REGISTER] Client {cid} registered. Key saved to {key_path}")
        audit({"action": "register", "cid": cid})
        return jsonify({"status": "ok"})
    except Exception as e:
        log(f"[ERROR] Register failed: {e}")
        return jsonify({"status": "error"}), 500

@app.route("/open", methods=["POST"])
def open_sig():
    log(f"\n[OPEN] Received unmasking request...")
    try:
        j = request.get_json()
        blob_b64 = j["evidence"]["serialized_blob_b64"]
        sig_b64 = j["evidence"]["signature_b64"]
        
        blob = base64.b64decode(blob_b64)
        signature = base64.b64decode(sig_b64)

        registered_keys = [f for f in os.listdir(PUBS) if f.endswith(".pem")]
        log(f"[OPEN] Testing evidence against {len(registered_keys)} keys: {registered_keys}")

        for fn in registered_keys:
            cid = fn.replace(".pem", "")
            key_path = os.path.join(PUBS, fn)
            
            try:
                pub = update_utils.load_public_key(key_path)
                ok = update_utils.verify_signature(pub, blob, signature)
                if ok:
                    log(f" ++ [MATCH] Signature matches Client ID: {cid}")
                    audit({
                        "action": "open",
                        "cid": cid,
                        "status": "UNMASKED"
                    })
                    return jsonify({"verified": True, "client_id": cid})
            except Exception as e:
                log(f"[WARNING] Key check failed for {cid}: {e}")
                continue

        log(" X [FAILURE] No matching signature found among registered keys.")
        audit({"action": "open_fail", "reason": "no_matching_key"})
        return jsonify({"verified": False}), 404

    except Exception as e:
        log(f"[ERROR] Open request crash: {e}")
        return jsonify({"verified": False}), 500

if __name__ == "__main__":
    log("--> Starting GM Server on Port 5001...")
    app.run(host="0.0.0.0", port=5001)