"""Multi-layer intent classification for dialogue understanding.

Uses a cascading approach:
  Layer 1: Fast rule-based matching (regex + keyword patterns)
  Layer 2: Embedding similarity against intent templates (preferred)
           or TF-IDF similarity (fallback, when no embedding encoder available)
  Layer 3: LLM-based classification (delegates to LLM backend when available)

The classifier returns an Intent object with the predicted label,
confidence score, and any extracted entities.
"""

import logging
import re
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class Intent:
    """Classified intent with confidence and extracted entities.

    Attributes:
        label: The intent category (e.g., "inquire", "complain").
        confidence: Classification confidence 0.0-1.0.
        source: Which layer produced this classification.
        entities: Extracted entities from the user message.
        sub_intent: More specific intent within the category (e.g., "order_status").
    """

    label: str
    confidence: float = 1.0
    source: str = "rule"
    entities: dict[str, Any] = field(default_factory=dict)
    sub_intent: str = ""


# Pre-defined intent labels
class IntentLabel:
    GREET = "greet"
    INQUIRE = "inquire"
    COMPLAIN = "complain"
    CONFIRM = "confirm"
    DENY = "deny"
    CLARIFY = "clarify"
    FAREWELL = "farewell"
    HELP = "help"
    UNKNOWN = "unknown"


class IntentClassifier:
    """Multi-layer intent classifier for dialogue understanding.

    Cascading strategy:
    1. Rule-based patterns (fast, deterministic, high confidence)
    2. TF-IDF template matching (for patterns not caught by rules)
    3. LLM fallback (for ambiguous or novel expressions)

    Usage:
        classifier = IntentClassifier()
        intent = classifier.classify("Where is my order #12345?")
        # Intent(label="inquire", sub_intent="order_status", confidence=0.95)
    """

    # Layer 1: Keyword + regex patterns
    # Format: (intent_label, sub_intent, [keywords], [regex_patterns])
    RULE_PATTERNS: list[tuple[str, str, list[str], list[str]]] = [
        # Greetings
        (IntentLabel.GREET, "", ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "yo"], []),
        # Farewells
        (IntentLabel.FAREWELL, "", ["bye", "goodbye", "see you", "farewell", "take care", "later"], []),
        # Help requests
        (IntentLabel.HELP, "", ["help", "what can you do", "how do i", "how to", "commands"], []),
        # Confirmations
        (IntentLabel.CONFIRM, "", ["yes", "yeah", "yep", "sure", "ok", "okay", "correct", "right", "that's right", "exactly", "go ahead", "proceed", "do it"], []),
        # Denials
        (IntentLabel.DENY, "", ["no", "nope", "not really", "never mind", "cancel", "don't", "stop", "wrong", "incorrect", "that's not"], []),
        # Complaints
        (IntentLabel.COMPLAIN, "general", ["complaint", "complain", "not satisfied", "terrible", "awful", "angry", "frustrated", "broken", "doesn't work", "bad service"], []),
        (IntentLabel.COMPLAIN, "refund", ["refund", "money back", "return", "reimburse"], []),
        # Inquiries
        (IntentLabel.INQUIRE, "order_status", ["where is my order", "order status", "track order", "tracking", "shipment", "delivery status", "has my order shipped", "when will i receive", "check my order", "check on my order", "look up my order", "lookup order", "find my order"], []),
        (IntentLabel.INQUIRE, "product_info", ["product", "price", "cost", "how much", "specs", "specifications", "tell me about", "details", "features", "available", "in stock"], []),
        (IntentLabel.INQUIRE, "account", ["account", "login", "password", "profile", "settings", "update email"], []),
        (IntentLabel.INQUIRE, "schedule", ["schedule", "appointment", "reminder", "calendar", "meeting", "todo", "task", "deadline", "plan", "upcoming"], []),
        (IntentLabel.CLARIFY, "", ["what do you mean", "explain", "elaborate", "tell me more", "i don't understand", "could you", "can you clarify", "what about", "how so"], []),
    ]

    # Layer 2: Intent templates with example utterances
    INTENT_TEMPLATES: dict[str, list[str]] = {
        IntentLabel.GREET: [
            "hello there", "hi, how are you?", "good morning!",
            "hey, can you help me?", "good afternoon",
        ],
        IntentLabel.FAREWELL: [
            "goodbye", "thanks, bye!", "see you later", "that's all, thanks",
            "I'm done, bye", "have a good day",
        ],
        IntentLabel.INQUIRE: [
            "I want to know about my order", "where is my package?",
            "can you tell me the price?", "what products do you have?",
            "I need information about", "how much does it cost?",
            "what's the status of my", "when will it arrive?",
            "remind me about my meeting", "add a task to my list",
        ],
        IntentLabel.COMPLAIN: [
            "I'm not happy with the service", "this product is broken",
            "I want to file a complaint", "this is unacceptable",
            "I want a refund", "the quality is terrible",
        ],
        IntentLabel.CONFIRM: [
            "yes, that's correct", "that sounds good", "I agree",
            "please proceed", "go ahead and do it", "yes please",
        ],
        IntentLabel.DENY: [
            "no, that's not what I want", "cancel that request",
            "never mind, I don't want it", "that's wrong",
            "no thanks", "stop, I changed my mind",
        ],
        IntentLabel.HELP: [
            "what can you do?", "help me understand", "show me the options",
            "how does this work?", "what commands are available?",
        ],
        IntentLabel.CLARIFY: [
            "can you explain further?", "what do you mean by that?",
            "I don't understand", "could you elaborate?",
            "tell me more about that", "how so?",
        ],
    }

    def __init__(self, llm_backend=None, embedding_encoder=None):
        self._llm = llm_backend

        # Embedding-based template matching (preferred)
        self._encoder = embedding_encoder
        self._template_embeddings: dict[str, list[list[float]]] = {}  # label → [vec1, vec2, ...]

        # TF-IDF fallback (used when no encoder available)
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._template_vectors = None
        self._template_labels: list[str] = []

        self._build_template_index()

    def _build_template_index(self) -> None:
        """Build template index: embeddings if available, TF-IDF as fallback."""
        if self._encoder is not None:
            self._build_embedding_index()
        else:
            self._build_tfidf_index()

    def _build_embedding_index(self) -> None:
        """Pre-compute embedding vectors for all intent templates."""
        for label, examples in self.INTENT_TEMPLATES.items():
            vectors = self._encoder.encode_batch(examples)
            self._template_embeddings[label] = vectors
        total = sum(len(v) for v in self._template_embeddings.values())
        logger.info("Built embedding index with %d templates across %d intents",
                     total, len(self._template_embeddings))

    def _build_tfidf_index(self) -> None:
        """Build TF-IDF index from intent templates (legacy fallback)."""
        corpus = []
        labels = []
        for label, examples in self.INTENT_TEMPLATES.items():
            for example in examples:
                corpus.append(example)
                labels.append(label)

        if corpus:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), stop_words="english"
            )
            self._template_vectors = self._vectorizer.fit_transform(corpus)
            self._template_labels = labels
            logger.info("Built TF-IDF index (no embedding encoder available)")

    # ---- Main classification entry point ----

    async def classify(self, text: str) -> Intent:
        """Classify the user's message into an intent.

        Cascades through layers until a high-confidence result is found.

        Args:
            text: The user's raw message text.

        Returns:
            An Intent object with the classification result.
        """
        text_lower = text.lower().strip()
        entities = self._extract_entities(text_lower)

        # Layer 1: Rule-based (fast, high precision)
        rule_intent = self._classify_rules(text_lower, entities)

        # Layer 2: TF-IDF template matching
        template_intent = self._classify_templates(text_lower)

        # Combine results: prefer rules when confident enough
        if rule_intent and template_intent:
            if rule_intent.confidence >= 0.7:
                return rule_intent
            if template_intent.confidence > rule_intent.confidence + 0.2:
                template_intent.entities = entities
                return template_intent
            return rule_intent
        elif rule_intent and rule_intent.confidence >= 0.7:
            return rule_intent
        elif template_intent and template_intent.confidence >= 0.4:
            template_intent.entities = entities
            return template_intent
        elif rule_intent:
            return rule_intent

        # Layer 3: LLM fallback (if available)
        if self._llm:
            llm_intent = await self._classify_llm(text)
            if llm_intent:
                llm_intent.entities = entities
                return llm_intent

        # Default: unknown, but still extract entities
        return Intent(label=IntentLabel.UNKNOWN, confidence=0.1, source="fallback", entities=entities)

    # ---- Layer implementations ----

    def _classify_rules(self, text_lower: str, entities: dict = None) -> Optional[Intent]:
        """Layer 1: Fast keyword and regex matching."""
        if entities is None:
            entities = {}
        best_confidence = 0.0
        best_match: Optional[tuple] = None

        for label, sub_intent, keywords, patterns in self.RULE_PATTERNS:
            for kw in keywords:
                if self._keyword_match(kw, text_lower):
                    # Confidence based on keyword specificity (longer = more specific)
                    confidence = min(0.95, 0.7 + 0.05 * len(kw.split()))
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = (label, sub_intent, confidence)
                    break  # One keyword match is enough for this pattern

            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    confidence = 0.95  # Regex matches are high confidence
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = (label, sub_intent, confidence)

        if best_match:
            label, sub_intent, confidence = best_match
            return Intent(
                label=label,
                sub_intent=sub_intent,
                confidence=confidence,
                source="rule",
                entities=entities,
            )

        return None

    def _classify_templates(self, text_lower: str) -> Optional[Intent]:
        """Layer 2: Template matching — embedding if available, TF-IDF as fallback."""
        if self._encoder is not None:
            return self._classify_by_embedding(text_lower)
        return self._classify_by_tfidf(text_lower)

    def _classify_by_embedding(self, text: str) -> Optional[Intent]:
        """Layer 2a: Embedding-based semantic intent matching.

        Encodes the user message and compares against all pre-computed
        template embeddings. "check my package" can match "track order"
        even though they share no keywords.
        """
        try:
            query_vec = self._encoder.encode(text)

            best_label = None
            best_score = -1.0

            for label, template_vecs in self._template_embeddings.items():
                # Max similarity across all templates for this intent
                for tvec in template_vecs:
                    score = sum(x * y for x, y in zip(query_vec, tvec))  # dot product
                    if score > best_score:
                        best_score = score
                        best_label = label

            # Normalized vectors: dot product range [-1, 1]
            # Typical good matches are 0.4-0.9
            if best_score >= 0.35:   # Minimum threshold for embedding match
                # Map dot product to confidence: 0.35→0.5, 0.8→0.9
                confidence = min(0.92, 0.4 + best_score * 0.6)
                return Intent(
                    label=best_label,
                    confidence=confidence,
                    source="embedding",
                )
        except Exception as e:
            logger.warning("Embedding template classification error: %s", e)

        return None

    def _classify_by_tfidf(self, text_lower: str) -> Optional[Intent]:
        """Layer 2b: TF-IDF similarity (legacy fallback)."""
        if self._vectorizer is None or self._template_vectors is None:
            return None

        try:
            query_vec = self._vectorizer.transform([text_lower])
            similarities = cosine_similarity(query_vec, self._template_vectors)[0]

            best_idx = similarities.argmax()
            best_score = float(similarities[best_idx])

            if best_score >= 0.3:  # Minimum threshold
                return Intent(
                    label=self._template_labels[best_idx],
                    confidence=min(0.85, best_score),
                    source="template",
                )
        except Exception as e:
            logger.warning("TF-IDF classification error: %s", e)

        return None

    async def _classify_llm(self, text: str) -> Optional[Intent]:
        """Layer 3: Use LLM for intent classification."""
        if self._llm is None:
            return None

        from agent_harness.llm.base import LLMMessage

        labels_desc = "\n".join(
            f"- {label}: {', '.join(examples[:3])}"
            for label, examples in self.INTENT_TEMPLATES.items()
        )

        system_prompt = (
            "You are an intent classifier. Classify the user message into exactly one of these intents:\n"
            f"{labels_desc}\n\n"
            "Respond ONLY with a JSON object: {\"label\": \"<intent>\", \"sub_intent\": \"<optional sub category>\", \"confidence\": 0.0-1.0}\n"
            "If the intent is 'inquire', add a sub_intent like 'order_status', 'product_info', 'schedule', 'account', or empty string."
        )

        try:
            response = await self._llm.chat(
                [
                    LLMMessage(role="system", content=system_prompt),
                    LLMMessage(role="user", content=text),
                ],
                temperature=0.1,
                max_tokens=150,
            )

            import json
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(content)

            label = result.get("label", IntentLabel.UNKNOWN)
            if label not in self.INTENT_TEMPLATES:
                label = IntentLabel.UNKNOWN

            return Intent(
                label=label,
                sub_intent=result.get("sub_intent", ""),
                confidence=float(result.get("confidence", 0.7)),
                source="llm",
            )
        except Exception as e:
            logger.warning("LLM intent classification failed: %s", e)
            return None

    # ---- Entity extraction ----

    @staticmethod
    def _keyword_match(keyword: str, text: str) -> bool:
        """Check if keyword matches text with word boundary awareness.

        Short keywords (1-2 word, ≤5 chars per word) use word boundary matching
        to avoid false matches like "no" matching inside "another" or "know".
        Multi-word keywords use substring matching for flexibility.
        """
        words = keyword.split()
        # For single very short words, use word boundary matching
        if len(words) == 1 and len(words[0]) <= 5:
            pattern = r'\b' + re.escape(keyword) + r'\b'
            return bool(re.search(pattern, text, re.IGNORECASE))
        # For multi-word keywords, use substring match
        return keyword in text

    def _extract_entities(self, text: str) -> dict[str, Any]:
        """Extract entities from the user message using regex patterns.

        Extracts: order IDs, dates, amounts, email addresses, etc.
        """
        entities = {}

        # Order ID patterns (e.g., "ORD-12345", "#12345", "order 12345")
        order_match = re.search(
            r'(?:order|ord)[\s#-]*(\d{4,})', text, re.IGNORECASE
        )
        if order_match:
            entities["order_id"] = order_match.group(1)

        # Email addresses
        email_match = re.search(
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text
        )
        if email_match:
            entities["email"] = email_match.group(0)

        # Dates (simple patterns)
        date_match = re.search(
            r'(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})', text
        )
        if date_match:
            entities["date"] = date_match.group(0)

        # Monetary amounts
        amount_match = re.search(
            r'\$\s*(\d+(?:\.\d{2})?)', text
        )
        if amount_match:
            entities["amount"] = amount_match.group(0)

        # Product names (keywords after "about" or "for")
        product_match = re.search(
            r'(?:about|for|regarding)\s+([a-zA-Z0-9\s]+?)(?:\s+(?:please|can|i|what|how|where|when|$))',
            text, re.IGNORECASE,
        )
        if product_match:
            entities["topic"] = product_match.group(1).strip()

        return entities

    def __repr__(self) -> str:
        return (
            f"IntentClassifier(rules={len(self.RULE_PATTERNS)}, "
            f"templates={len(self.INTENT_TEMPLATES)}, "
            f"llm={'available' if self._llm else 'unavailable'})"
        )
