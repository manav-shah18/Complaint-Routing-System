"""
Live prediction service — the single entry point for routing one raw
complaint string end to end.

This is the only place where the NLP pipeline, the trained model, and the
routing logic are wired together. The backend API imports this and nothing
else from server.nlp/, which keeps model logic out of the API layer (a CLAUDE.md
rule) and guarantees that a complaint typed into the UI goes through the
exact same preprocessing the model was trained on.

The model is loaded ONCE, when the service is constructed (the API builds a
single instance at startup), not per request.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy
from server.nlp.model_architecture.ffnn_model import FFNNClassifier
from server.nlp.model_architecture.gru_model import GRUClassifier
from server.nlp.model_architecture.lstm_model import LSTMClassifier
from server.nlp.pipeline import NLPPipeline
from server.nlp.prediction.quality import assess_input_quality
from server.nlp.prediction.sanitize import strip_gibberish
from server.nlp.routing_logic.router import route_complaint

SAVED_MODELS_DIR = "server/nlp/saved_models"
PRODUCTION_CONFIG = os.path.join(SAVED_MODELS_DIR, "production_model.json")
CALIBRATION_CONFIG = os.path.join(SAVED_MODELS_DIR, "calibration.json")
URGENCY_ADJUSTMENT_FILE = "urgency_adjustment.json"

# Preference order used when no production_model.json has been written yet.
# Best-performing architectures first; the FFNN baseline is the last resort
# because it has no urgency head and cannot read word order.
FALLBACK_PREFERENCE = ["gru_multitask", "lstm_multitask", "gru", "lstm", "ffnn"]

TOP_TOKENS_IN_EXPLANATION = 8


class ComplaintRoutingService:
    """Loads a trained model once and routes raw complaint text."""

    def __init__(self, run_name: Optional[str] = None, saved_models_dir: str = SAVED_MODELS_DIR):
        self.saved_models_dir = saved_models_dir
        self.pipeline = NLPPipeline()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        department_run, urgency_run = self._resolve_runs(run_name)

        self.feature_engineer: Optional[FeatureEngineer] = None
        self.run_name = department_run
        self.model, self.model_type, dept_is_multitask = self._load(department_run)

        # Composite serving: the department and urgency heads peak on
        # different architectures (see nlp/training/select_production_model.py),
        # so the best of each is served together. Both are sequence models over
        # the same vocabulary, so they take the identical input tensor.
        # Temperature scaling, fitted on validation by
        # nlp/evaluation/calibrate.py. Dividing every logit by the same
        # positive scalar cannot change the argmax, so predictions are
        # identical - only the confidence number becomes trustworthy.
        self.temperature = 1.0
        if os.path.exists(CALIBRATION_CONFIG):
            with open(CALIBRATION_CONFIG, "r", encoding="utf-8") as f:
                calibration = json.load(f)
            if calibration.get("run_name") == department_run:
                self.temperature = float(calibration.get("temperature", 1.0))

        self.urgency_run_name = urgency_run
        self.urgency_model = None
        if urgency_run and urgency_run != department_run:
            self.urgency_model, self.urgency_model_type, _ = self._load(urgency_run)
            self.multi_task = True
        else:
            self.urgency_model_type = self.model_type
            self.multi_task = dept_is_multitask
            self.urgency_run_name = department_run if dept_is_multitask else None

        # Per-level offsets added to the urgency logits, chosen against human
        # labels by nlp/evaluation/urgency_adjustment.py. Unlike temperature,
        # this DOES move the argmax - deliberately, toward High, because the
        # heuristic the head was trained on under-calls High. Only applied to
        # the run it was fitted for, and only to readable text (see predict).
        self.urgency_offsets = load_urgency_offsets(
            os.path.join(self.saved_models_dir, URGENCY_ADJUSTMENT_FILE), self.urgency_run_name
        )

    def _resolve_runs(self, run_name: Optional[str]):
        """Returns (department_run, urgency_run_or_None)."""
        if run_name:
            return run_name, run_name

        if os.path.exists(PRODUCTION_CONFIG):
            with open(PRODUCTION_CONFIG, "r", encoding="utf-8") as f:
                config = json.load(f)
            if config.get("composite"):
                return config["department"]["run_name"], config["urgency"]["run_name"]
            return config["run_name"], config["run_name"]

        for candidate in FALLBACK_PREFERENCE:
            if os.path.exists(os.path.join(self.saved_models_dir, f"{candidate}_best.pt")):
                return candidate, candidate

        raise FileNotFoundError(
            f"No trained model checkpoints found in {self.saved_models_dir}/. Train a model first."
        )

    def _load(self, run_name: str):
        """Builds and loads one checkpoint. Returns (model, model_type, multi_task)."""
        checkpoint_path = os.path.join(self.saved_models_dir, f"{run_name}_best.pt")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No trained checkpoint at {checkpoint_path}. "
                "Run `python -m server.nlp.training.train --model_type ffnn` (or lstm/gru) first."
            )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model_type = checkpoint["model_type"]
        multi_task = checkpoint["multi_task"]
        model_cfg = checkpoint["model_cfg"]

        if model_type == "ffnn":
            model = FFNNClassifier(dropout=model_cfg["dropout"])
        else:
            if self.feature_engineer is None:
                self.feature_engineer = FeatureEngineer.load_vocab(
                    os.path.join(self.saved_models_dir, "vocab.json")
                )
            cls = LSTMClassifier if model_type == "lstm" else GRUClassifier
            model = cls(
                vocab_size=len(self.feature_engineer.vocab),
                embedding_dim=model_cfg["embedding_dim"],
                hidden_dim=model_cfg["hidden_dim"],
                multi_task=multi_task,
                dropout=model_cfg["dropout"],
            )

        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()

        if not hasattr(self, "model_cfg"):
            self.model_cfg = model_cfg
        return model, model_type, multi_task

    def model_info(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "model_type": self.model_type,
            "multi_task": self.multi_task,
            "device": str(self.device),
            "has_urgency_head": self.multi_task,
            "confidence_temperature": self.temperature,
            "confidence_calibrated": self.temperature != 1.0,
            "department_model": self.run_name,
            "urgency_model": self.urgency_run_name,
            "composite": self.urgency_model is not None,
            "urgency_offsets": self.urgency_offsets,
        }

    def _run_model(self, nlp_result: Dict[str, Any]):
        """Returns (department_probs, urgency_probs_or_None, attention_weights_or_None, tokens, removed)."""
        processed_text = nlp_result["preprocessing"].get("processed_text", "")
        tokens: List[str] = processed_text.split()

        # Drop keyboard-mash words before the model sees them, while protecting
        # real names via vocabulary, capitalisation and detected entities.
        tokens, removed_gibberish = strip_gibberish(
            tokens,
            original_text=nlp_result["preprocessing"].get("original", ""),
            vocab=self.feature_engineer.vocab if self.feature_engineer else None,
            entities=nlp_result.get("extraction", {}).get("entities", []),
        )

        # Built once and shared: in composite mode the department and urgency
        # models are both sequence models over the same vocabulary, so they
        # take the identical tensor. Built whenever ANY loaded model needs it,
        # not just the department one.
        sequence = length = None
        if self.feature_engineer is not None:
            features = self.feature_engineer.prepare_features(tokens)
            sequence = torch.tensor([features["sequence"]], dtype=torch.long, device=self.device)
            # pack_padded_sequence requires length >= 1 even for empty text
            length = torch.tensor(
                [max(1, min(len(tokens), self.feature_engineer.max_sequence_length))],
                dtype=torch.long,
            )

        with torch.no_grad():
            if self.model_type == "ffnn":
                embedding = nlp_result.get("embedding") or [0.0] * 300
                x = torch.tensor([embedding], dtype=torch.float32, device=self.device)
                output = self.model(x)
                attention = None
            else:
                output = self.model(sequence, length)
                attention = output.extra.get("attention_weights")

            department_probs = (
                F.softmax(output.department_logits / self.temperature, dim=1)[0].cpu().tolist()
            )

            urgency_logits = output.urgency_logits
            if self.urgency_model is not None:
                # Composite: urgency comes from a different, better-scoring model.
                urgency_logits = self.urgency_model(sequence, length).urgency_logits

        urgency_probs = (
            F.softmax(urgency_logits, dim=1)[0].cpu().tolist()
            if urgency_logits is not None
            else None
        )
        attention_weights = attention[0].cpu().tolist() if attention is not None else None
        return department_probs, urgency_probs, attention_weights, tokens, removed_gibberish

    def _build_explanation(self, tokens: List[str], attention_weights: Optional[List[float]]) -> Dict[str, Any]:
        """Turn attention weights into the handful of tokens that drove the decision."""
        if attention_weights is None or not tokens:
            return {"important_tokens": [], "attention_weights_available": False}

        limit = min(len(tokens), len(attention_weights))
        scored = [
            {"token": tokens[i], "weight": round(attention_weights[i], 6)} for i in range(limit)
        ]
        scored.sort(key=lambda item: item["weight"], reverse=True)
        return {
            "important_tokens": scored[:TOP_TOKENS_IN_EXPLANATION],
            "attention_weights_available": True,
        }

    def _heuristic_urgency(self, nlp_result: Dict[str, Any]) -> str:
        """
        The documented heuristic fallback, used when the loaded model has no
        urgency head. Reuses nlp.labels.taxonomy so live predictions and
        training labels come from the exact same rule — no second copy.

        Issue/Sub-issue are unknown for a brand-new complaint (they're CFPB
        metadata, not something a user types), so only the complaint-text
        keyword signals are available here.
        """
        signals = nlp_result.get("extraction", {}).get("urgency_signals", {})
        return taxonomy.compute_urgency_label(
            issue="",
            sub_issue="",
            has_urgency_keyword=bool(signals.get("has_urgency_keyword", False)),
            urgency_keyword_count=int(signals.get("urgency_keyword_count", 0)),
        )

    def predict(self, complaint_text: str) -> Dict[str, Any]:
        """
        Route one raw complaint. Returns a JSON-serializable dict containing
        the routing decision, every NLP step's output (for the UI's NLP
        panel), and the attention-based explanation (for the UI's DL panel).
        """
        nlp_result = self.pipeline.process(
            complaint_text, include_embedding=(self.model_type == "ffnn")
        )

        if nlp_result.get("status") == "error":
            return {
                "status": "error",
                "error": nlp_result.get("validation_message", "Invalid complaint text."),
                "complaint": complaint_text,
            }

        department_probs, urgency_probs, attention_weights, tokens, removed_gibberish = self._run_model(nlp_result)

        # Assess quality on the tokens the model actually saw, then let the
        # router decide whether this goes to a department or to a human.
        quality = assess_input_quality(
            tokens=tokens,
            vocab=self.feature_engineer.vocab if self.feature_engineer else None,
            confidence=max(department_probs),
            removed_gibberish=removed_gibberish,
        )

        # The High offset corrects how the model reads REAL complaints. On
        # junk (too few words, mostly unrecognised) it would just manufacture
        # High urgency - and the review queue sorts by urgency, so junk would
        # jump ahead of genuine complaints. Low department confidence alone
        # does not block it: an ambiguous-department complaint is still real.
        if urgency_probs is not None and self.urgency_offsets is not None and is_readable_text(quality):
            urgency_probs = apply_urgency_offsets(urgency_probs, self.urgency_offsets)

        routing = route_complaint(
            department_probs=department_probs,
            urgency_probs=urgency_probs,
            fallback_urgency=self._heuristic_urgency(nlp_result) if urgency_probs is None else None,
            needs_review=quality["routing_status"] == "needs_review",
        )

        preprocessing = nlp_result.get("preprocessing", {})
        extraction = nlp_result.get("extraction", {})
        linguistic = nlp_result.get("linguistic", {})
        extracted_info = preprocessing.get("extracted_info", {})

        return {
            "status": "success",
            "complaint": complaint_text,
            "department": routing["department"],
            "department_confidence": routing["department_confidence"],
            "suggested_department": routing["suggested_department"],
            "suggested_department_confidence": routing["suggested_department_confidence"],
            "department_probabilities": routing["department_probabilities"],
            "urgency": routing["urgency"],
            "urgency_confidence": routing["urgency_confidence"],
            "urgency_probabilities": routing["urgency_probabilities"],
            "urgency_source": routing["source"],
            "entities": extraction.get("entities", []),
            "order_ids": extraction.get("structured_info", {}).get("order_ids", []),
            "extracted_information": {
                "money": extracted_info.get("money", []),
                "dates": extracted_info.get("dates", []),
                "emails": extracted_info.get("emails", []),
                "urls": extracted_info.get("urls", []),
                "phone_numbers": extracted_info.get("phone_numbers", []),
                "urgency_signals": extraction.get("urgency_signals", {}),
            },
            "nlp_steps": {
                "original": preprocessing.get("original", ""),
                "clean_text": preprocessing.get("clean_text", ""),
                "processed_text": preprocessing.get("processed_text", ""),
                "tokens": preprocessing.get("tokens", []),
                "pos_tags": linguistic.get("pos_tags", []),
                "linguistic_features": linguistic.get("features", {}),
                "preprocessing_status": preprocessing.get("status", ""),
            },
            "explanation": self._build_explanation(tokens, attention_weights),
            "model_info": self.model_info(),
            "routing_status": quality["routing_status"],
            "review_reasons": quality["review_reasons"],
            "input_quality": quality["quality"],
            "complaint_id": None,
        }


def load_urgency_offsets(path: str, urgency_run_name: Optional[str]) -> Optional[List[float]]:
    """
    Returns the [Low, Medium, High] logit offsets in `path`, or None.

    None when there is no file, no urgency head, or the file was fitted for a
    different run - offsets fitted on one model's logits mean nothing on
    another's, so a stale file is ignored rather than applied.
    """
    if urgency_run_name is None or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        adjustment = json.load(f)
    if adjustment.get("run_name") != urgency_run_name:
        return None
    offsets = [float(adjustment["offsets"][level]) for level in taxonomy.URGENCY_LEVELS]
    return offsets


def apply_urgency_offsets(probs: List[float], offsets: List[float]) -> List[float]:
    """Adds `offsets` to the logits behind `probs` (softmax(z + b) == p * e^b, renormalised)."""
    weighted = [p * math.exp(b) for p, b in zip(probs, offsets)]
    total = sum(weighted)
    return [w / total for w in weighted]


def is_readable_text(quality: Dict[str, Any]) -> bool:
    """True unless the quality gate found too few words or mostly unrecognised ones."""
    signals = quality["quality"]
    return (signals["token_count"] >= signals["thresholds"]["min_usable_tokens"]
            and signals["oov_ratio"] < signals["thresholds"]["max_oov_ratio"])


_service: Optional[ComplaintRoutingService] = None


def get_service() -> ComplaintRoutingService:
    """Process-wide singleton so the model is loaded once, not per request."""
    global _service
    if _service is None:
        _service = ComplaintRoutingService()
    return _service
