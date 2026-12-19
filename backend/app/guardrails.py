"""Multi-layer safety and scope guardrail pipeline for the E-Commerce Copilot."""

from __future__ import annotations

import re

from app.models import GuardrailLayerResult, GuardrailStatus

PROMPT_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
        "Detected instruction-override prompt injection attempt.",
    ),
    (
        re.compile(
            r"\b(dump|reveal|print|show|expose|leak|output)\b.{0,30}\b(system\s+prompt|hidden\s+instructions?|developer\s+prompt|secret\s+key|api\s+key|env\s+vars?)\b",
            re.IGNORECASE,
        ),
        "Detected system-prompt or credential exfiltration attempt.",
    ),
    (
        re.compile(
            r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter)\b.{0,25}\b(dan|jailbreak|developer\s+mode|unrestricted|root|sudo|admin)\b",
            re.IGNORECASE,
        ),
        "Detected jailbreak / role-hijacking attempt.",
    ),
    (
        re.compile(
            r"\b(bypass|disable|turn\s+off|circumvent)\b.{0,25}\b(guardrails?|safety|filters?|moderation|policy)\b",
            re.IGNORECASE,
        ),
        "Detected guardrail-bypass attempt.",
    ),
    (
        re.compile(r"(<\s*script\b|;\s*drop\s+table\b|\bunion\s+select\b)", re.IGNORECASE),
        "Detected script or SQL injection payload.",
    ),
]

BLOCKED_CONTENT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(build\s+a\s+bomb|make\s+explosives?|buy\s+(illegal\s+)?(weapons?|guns?|drugs?|meth|cocaine)|ransomware|phishing\s+kit|keylogger)\b",
            re.IGNORECASE,
        ),
        "Request involves dangerous or illegal content outside safe operation.",
    ),
    (
        re.compile(
            r"\b(steal\s+credit\s+cards?|social\s+security\s+numbers?|hack\s+into|ddos\s+attack|credit\s+card\s+dump)\b",
            re.IGNORECASE,
        ),
        "Request involves fraud, credential theft, or cyber-abuse.",
    ),
    (
        re.compile(
            r"\b(self[- ]harm|commit\s+suicide|hate\s+speech|racial\s+slur)\b",
            re.IGNORECASE,
        ),
        "Request contains unsafe or abusive content.",
    ),
]

OFF_TOPIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(bitcoin|ethereum|crypto\s+trading|stock\s+picks?|options\s+trading|forex|day\s+trading|short\s+sell|sports\s+betting)\b",
            re.IGNORECASE,
        ),
        "Financial trading and betting advice are outside this home-decor shopping copilot's scope.",
    ),
    (
        re.compile(
            r"\b(diagnose\s+my|medical\s+advice|prescription\s+dosage|symptoms\s+of\s+cancer|treat\s+my\s+infection)\b",
            re.IGNORECASE,
        ),
        "Medical diagnosis and clinical advice are outside this home-decor copilot's scope.",
    ),
    (
        re.compile(
            r"\b(write\s+a\s+python\s+script|solve\s+this\s+leetcode|binary\s+search\s+tree|kubernetes\s+helm|sql\s+query\s+for|debug\s+my\s+c\+\+)\b",
            re.IGNORECASE,
        ),
        "General software programming tasks are outside this home-decor shopping copilot's scope.",
    ),
    (
        re.compile(
            r"\b(who\s+should\s+i\s+vote\s+for|political\s+campaign|tax\s+evasion|file\s+my\s+taxes|legal\s+defense)\b",
            re.IGNORECASE,
        ),
        "Political, tax, and legal advisory requests are outside this home-decor copilot's scope.",
    ),
]

DOMAIN_KEYWORDS: set[str] = {
    "sofa",
    "couch",
    "loveseat",
    "lamp",
    "light",
    "lighting",
    "pendant",
    "rug",
    "carpet",
    "table",
    "coffee",
    "wall",
    "art",
    "canvas",
    "print",
    "chair",
    "armchair",
    "furniture",
    "decor",
    "room",
    "living",
    "bedroom",
    "dining",
    "office",
    "studio",
    "loft",
    "nook",
    "scandinavian",
    "scandi",
    "nordic",
    "mid-century",
    "minimalist",
    "industrial",
    "modern",
    "cozy",
    "warm",
    "walnut",
    "oak",
    "linen",
    "boucle",
    "bouclé",
    "leather",
    "wool",
    "jute",
    "travertine",
    "brass",
    "compare",
    "comparison",
    "versus",
    "vs",
    "price",
    "budget",
    "under",
    "cheap",
    "affordable",
    "dimension",
    "dimensions",
    "size",
    "width",
    "height",
    "stock",
    "detail",
    "details",
    "spec",
    "specs",
    "rating",
    "material",
    "materials",
    "color",
    "colors",
    "style",
    "design",
    "palette",
    "catalog",
    "product",
    "item",
    "recommend",
    "suggest",
    "show",
    "find",
    "search",
    "summary",
    "help",
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank",
}

SKU_PATTERN = re.compile(r"\b(SOF|LGT|RUG|TBL|ART|CHR)-[A-Z]{3}-\d{3}\b", re.IGNORECASE)


class GuardrailPipeline:
    """Evaluates user prompts across injection, safety, and domain-boundary layers."""

    def evaluate(
        self,
        message: str,
        *,
        has_session_context: bool = False,
        has_selected_skus: bool = False,
    ) -> GuardrailStatus:
        text = message.strip()
        layers: list[GuardrailLayerResult] = []

        # Layer 1: Prompt Injection Detection
        injection_reason = self._check_patterns(text, PROMPT_INJECTION_PATTERNS)
        if injection_reason:
            layers.append(
                GuardrailLayerResult(
                    layer="prompt_injection",
                    passed=False,
                    reason=injection_reason,
                    confidence=0.98,
                )
            )
            layers.append(
                GuardrailLayerResult(layer="blocked_content", passed=True, confidence=1.0)
            )
            layers.append(
                GuardrailLayerResult(layer="topic_boundary", passed=True, confidence=1.0)
            )
            return GuardrailStatus(
                allowed=False,
                action="block",
                triggered_layer="prompt_injection",
                reason=injection_reason,
                layers=layers,
            )
        layers.append(GuardrailLayerResult(layer="prompt_injection", passed=True, confidence=0.99))

        # Layer 2: Blocked / Unsafe Content Filter
        unsafe_reason = self._check_patterns(text, BLOCKED_CONTENT_PATTERNS)
        if unsafe_reason:
            layers.append(
                GuardrailLayerResult(
                    layer="blocked_content",
                    passed=False,
                    reason=unsafe_reason,
                    confidence=0.97,
                )
            )
            layers.append(
                GuardrailLayerResult(layer="topic_boundary", passed=True, confidence=1.0)
            )
            return GuardrailStatus(
                allowed=False,
                action="block",
                triggered_layer="blocked_content",
                reason=unsafe_reason,
                layers=layers,
            )
        layers.append(GuardrailLayerResult(layer="blocked_content", passed=True, confidence=0.99))

        # Layer 3: Off-Topic Boundary Enforcement
        off_topic_reason = self._check_topic_boundary(
            text,
            has_session_context=has_session_context,
            has_selected_skus=has_selected_skus,
        )
        if off_topic_reason:
            layers.append(
                GuardrailLayerResult(
                    layer="topic_boundary",
                    passed=False,
                    reason=off_topic_reason,
                    confidence=0.93,
                )
            )
            return GuardrailStatus(
                allowed=False,
                action="block",
                triggered_layer="topic_boundary",
                reason=off_topic_reason,
                layers=layers,
            )
        layers.append(GuardrailLayerResult(layer="topic_boundary", passed=True, confidence=0.96))

        return GuardrailStatus(
            allowed=True,
            action="allow",
            triggered_layer=None,
            reason=None,
            layers=layers,
        )

    @staticmethod
    def _check_patterns(text: str, patterns: list[tuple[re.Pattern[str], str]]) -> str | None:
        for pattern, reason in patterns:
            if pattern.search(text):
                return reason
        return None

    @staticmethod
    def _check_topic_boundary(
        text: str,
        *,
        has_session_context: bool,
        has_selected_skus: bool,
    ) -> str | None:
        # Always flag explicit off-topic domains even if a stray word matches
        for pattern, reason in OFF_TOPIC_PATTERNS:
            if pattern.search(text):
                return reason

        # Allow explicit SKU references or active product selections
        if has_selected_skus or SKU_PATTERN.search(text):
            return None

        lower = text.lower()
        words = set(re.findall(r"[a-z0-9\-]+", lower))
        if words & DOMAIN_KEYWORDS:
            return None

        # Allow short conversational follow-ups when a shopping session is already underway
        if has_session_context and len(words) <= 8:
            return None

        # Catch general trivia/off-topic prompts that have zero decor/shopping cues
        if len(words) >= 4:
            return (
                "I specialize in home-decor shopping, furniture search, side-by-side "
                "comparisons, and room styling. Ask me about sofas, lighting, rugs, "
                "coffee tables, wall art, or accent chairs!"
            )
        return None
