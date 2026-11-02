"""
site/server.py
==============
Lightweight, self-contained server for the ML Showcase Website.
- Serves static assets from site/
- Provides genuine 5-fold LightGBM numeric model inference via /api/predict
- Uses bidirectional swap-averaging as specified in the research protocol
- Binds strictly to 127.0.0.1
"""

import http.server
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure repository root is on sys.path to import src.features
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from src.features import compute_features, get_feature_names, swap_numeric_features

# Preload the 5 LightGBM fold models
MODEL_PATHS = [
    REPO_ROOT / f"outputs/artifacts/lgbm/fold_{k}/lgbm_model.txt"
    for k in range(5)
]

BOOSTERS = []
for p in MODEL_PATHS:
    if not p.exists():
        print(f"Warning: Model file not found at {p}")
    else:
        BOOSTERS.append(lgb.Booster(model_file=str(p)))

FEATURE_NAMES = get_feature_names()
print(f"Loaded {len(BOOSTERS)}/5 LightGBM fold models.")
print(f"Using {len(FEATURE_NAMES)} engineered numeric features.")


def run_model_inference(
    prompt: str,
    resp_a: str,
    resp_b: str,
    overrides: Dict[str, float] = None,
) -> Dict[str, Any]:
    if not BOOSTERS:
        raise RuntimeError("No LightGBM models loaded.")

    # 1. Build single-row DataFrame
    df = pd.DataFrame([{
        "prompt": prompt,
        "response_a": resp_a,
        "response_b": resp_b,
    }])

    # 2. Compute 39 numeric features
    feat_df = compute_features(df)
    feat_mat = feat_df.values.copy()

    # 3. Apply any user slider overrides
    if overrides:
        for feat_name, val in overrides.items():
            if feat_name in FEATURE_NAMES:
                idx = FEATURE_NAMES.index(feat_name)
                feat_mat[0, idx] = float(val)

    # 4. Forward prediction across all 5 models
    preds_fwd = [m.predict(feat_mat) for m in BOOSTERS]
    avg_fwd = np.mean(preds_fwd, axis=0)[0]  # [P(A), P(B), P(Tie)]

    # 5. Swap-averaged prediction:
    # Swap numeric features using symmetry rules (asymmetric diffs negated, symmetric means preserved)
    swapped_feat_mat = swap_numeric_features(feat_mat, FEATURE_NAMES)
    preds_swapped = [m.predict(swapped_feat_mat) for m in BOOSTERS]
    avg_swapped = np.mean(preds_swapped, axis=0)[0]

    # In swapped prediction, output index 0 was Model B, index 1 was Model A, index 2 was Tie
    # Unswap: [P(B), P(A), P(Tie)] -> [P(A), P(B), P(Tie)]
    unswapped = np.array([avg_swapped[1], avg_swapped[0], avg_swapped[2]])

    # Bidirectional swap average
    final_probs = 0.5 * (avg_fwd + unswapped)

    # Normalize to ensure sum == 1.0
    final_probs = final_probs / np.sum(final_probs)
    prob_a, prob_b, prob_tie = float(final_probs[0]), float(final_probs[1]), float(final_probs[2])

    # Determine winner
    pred_idx = int(np.argmax(final_probs))
    class_map = {0: "Response A Preferred", 1: "Response B Preferred", 2: "Tie"}
    pred_label = class_map[pred_idx]

    # Extract key descriptive characteristics for UI
    chars_a, chars_b = len(resp_a), len(resp_b)
    words_a, words_b = len(resp_a.split()), len(resp_b.split())
    lines_a, lines_b = len(resp_a.splitlines()), len(resp_b.splitlines())

    # Raw 39 feature dict
    all_features = {
        name: float(feat_mat[0, i]) for i, name in enumerate(FEATURE_NAMES)
    }

    # Generate explanatory rationale
    reasons = []
    char_diff = chars_a - chars_b
    if abs(char_diff) > 80:
        longer = "Response A" if char_diff > 0 else "Response B"
        reasons.append(f"{longer} is notably more detailed (+{abs(char_diff)} characters), aligning with the observed human length preference.")
    elif abs(char_diff) <= 20:
        reasons.append("Both responses are very close in length, increasing the probability of a Tie.")

    refusal_a = all_features.get("refusal_phrases_asym_diff", 0.0)
    if refusal_a < 0:
        reasons.append("Response A contains refusal language while Response B attempts an answer, favoring Response B.")
    elif refusal_a > 0:
        reasons.append("Response B contains refusal language while Response A attempts an answer, favoring Response A.")

    code_diff = all_features.get("code_blocks_asym_diff", 0.0)
    if code_diff > 0:
        reasons.append("Response A includes structured code formatting that Response B lacks.")
    elif code_diff < 0:
        reasons.append("Response B includes structured code formatting that Response A lacks.")

    overlap_diff = all_features.get("prompt_overlap_asym_diff", 0.0)
    if abs(overlap_diff) > 0.1:
        higher_ov = "Response A" if overlap_diff > 0 else "Response B"
        reasons.append(f"{higher_ov} shows greater vocabulary overlap with the user prompt.")

    if not reasons:
        reasons.append("Probabilities are driven by balanced stylistic and syntactic markers across both responses.")

    return {
        "probabilities": {
            "A": prob_a,
            "B": prob_b,
            "Tie": prob_tie,
        },
        "predicted_index": pred_idx,
        "predicted_label": pred_label,
        "confidence": float(np.max(final_probs)),
        "characteristics": {
            "chars_a": chars_a,
            "chars_b": chars_b,
            "char_diff": char_diff,
            "words_a": words_a,
            "words_b": words_b,
            "word_diff": words_a - words_b,
            "lines_a": lines_a,
            "lines_b": lines_b,
            "line_diff": lines_a - lines_b,
        },
        "explanation": " ".join(reasons),
        "features": all_features,
    }


class ShowcaseHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # Set directory to site/
        site_dir = str(Path(__file__).resolve().parent)
        super().__init__(*args, directory=site_dir, **kwargs)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            data = {
                "status": "online",
                "model": "Five-Fold Numeric LightGBM (Swap-Averaged)",
                "models_loaded": len(BOOSTERS),
                "features": len(FEATURE_NAMES),
                "folds": [f"fold_{k}" for k in range(len(BOOSTERS))],
            }
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return
        super().do_GET()

    def do_POST(self):
        if self.path == "/api/predict":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode("utf-8")
                payload = json.loads(body)

                prompt = payload.get("prompt", "")
                resp_a = payload.get("response_a", "")
                resp_b = payload.get("response_b", "")
                overrides = payload.get("feature_overrides", {})

                result = run_model_inference(prompt, resp_a, resp_b, overrides)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                err_data = {"error": str(e)}
                self.wfile.write(json.dumps(err_data).encode("utf-8"))
            return

        self.send_error(404, "Endpoint not found")


def start_server(port=8000):
    host = "127.0.0.1"
    server_address = (host, port)
    try:
        httpd = http.server.ThreadingHTTPServer(server_address, ShowcaseHTTPRequestHandler)
        print(f"=== Showcase Server Running at http://{host}:{port}/ ===")
        print("Press Ctrl+C to stop.")
        httpd.serve_forever()
    except OSError as e:
        if port < 8010:
            print(f"Port {port} busy, trying {port+1}...")
            start_server(port + 1)
        else:
            raise e


if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    start_server(port)
