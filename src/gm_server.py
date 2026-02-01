import flask
from flask import request, jsonify
import logging
import os
import pickle
import base64
import sys

# Ensure we can import update_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import update_utils

app = flask.Flask(__name__)

# CONFIG
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gm_db")
PUBKEY_DIR = os.path.join(DB_PATH, "pubkeys")
AUDIT_LOG = os.path.join(DB_PATH, "audit.log")

os.makedirs(PUBKEY_DIR, exist_ok=True)

# LOGGING
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GMServer")

def log_audit(entry):
    with open(AUDIT_LOG, "a") as f:
        f.write(str(entry) + "\n")
    print(f"[AUDIT] Written: {entry}")

@app.route('/register', methods=['POST'])
def register():
    """Register a new client Identity (Public Key)."""
    data = request.json
    cid = data.get("client_id")
    pem_str = data.get("pubkey_pem")
    
    if not cid or not pem_str:
        return jsonify({"error": "missing_data"}), 400
        
    # Save Key to Disk (PEM format)
    # We overwrite if exists (Simulating 'Latest Valid Key')
    key_path = os.path.join(PUBKEY_DIR, f"{cid}.pem")
    with open(key_path, "wb") as f:
        f.write(pem_str.encode('utf-8'))
        
    logger.info(f"[REGISTER] Client {cid} registered. Key saved to {key_path}")
    log_audit({"action": "register", "cid": cid})
    return jsonify({"status": "registered", "cid": cid})

@app.route('/open', methods=['POST'])
def open_evidence():
    """
    The Core Function:
    Receives 'Evidence' (Data + Signature).
    Tries to find WHICH Public Key can verify it.
    """
    logger.info("\n[OPEN] Received unmasking request...")
    payload = request.json
    
    evidence = payload.get("evidence", {})
    blob_b64 = evidence.get("serialized_blob_b64")
    sig_b64 = evidence.get("signature_b64")
    
    if not blob_b64 or not sig_b64:
        logger.error(" X [FAILURE] Missing evidence blob or signature.")
        return jsonify({"error": "incomplete_evidence"}), 400

    try:
        # 1. DECODE (Base64 -> Raw Bytes)
        evidence_blob = base64.b64decode(blob_b64)
        signature = base64.b64decode(sig_b64)
        
        # DEBUG: Print size to catch corruption
        logger.info(f"[DEBUG] Evidence Blob Size: {len(evidence_blob)} bytes")
        logger.info(f"[DEBUG] Signature Size: {len(signature)} bytes")

        # 2. LOAD ALL KEYS
        # We iterate through every key in our phonebook to see who signed this.
        key_files = [f for f in os.listdir(PUBKEY_DIR) if f.endswith(".pem")]
        logger.info(f"[OPEN] Testing evidence against {len(key_files)} keys: {key_files}")
        
        match_cid = None
        
        for kf in key_files:
            cid = kf.replace(".pem", "")
            kpath = os.path.join(PUBKEY_DIR, kf)
            
            try:
                # Load Key
                pub_key = update_utils.load_public_key(kpath)
                
                # VERIFY (Using the Fixed Logic)
                is_valid = update_utils.verify_signature(pub_key, evidence_blob, signature)
                
                if is_valid:
                    match_cid = cid
                    logger.info(f"✅ [MATCH] Signature matches Client ID: {cid}")
                    break
                else:
                    # Silent fail (try next key)
                    pass
            except Exception as e:
                logger.warning(f"[WARNING] Key check failed for {cid}: {e}")

        if match_cid:
            log_audit({"action": "open_success", "suspect": match_cid})
            return jsonify({"status": "identified", "identity": match_cid})
        else:
            logger.error(" X [FAILURE] No matching signature found among registered keys.")
            log_audit({"action": "open_fail", "reason": "no_matching_key"})
            return jsonify({"status": "unidentified"}), 404

    except Exception as e:
        logger.error(f"CRITICAL ERROR in /open: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("--> GM Server Configured.")
    print(f"--> Database Path: {DB_PATH}")
    print("--> Starting GM Server on Port 5001...")
    app.run(host="0.0.0.0", port=5001)
