"""Curated home-decor catalog and hybrid BM25 + dense feature-vector search engine."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

import numpy as np

from app.models import Dimensions, Product, ScoredProduct, SearchMetadata

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "be",
    "by",
    "can",
    "do",
    "find",
    "for",
    "from",
    "get",
    "i",
    "in",
    "is",
    "it",
    "looking",
    "me",
    "my",
    "need",
    "of",
    "on",
    "or",
    "please",
    "recommend",
    "show",
    "some",
    "something",
    "that",
    "the",
    "to",
    "want",
    "with",
    "would",
    "you",
}

SYNONYM_MAP: dict[str, list[str]] = {
    "couch": ["sofa", "sectional", "loveseat"],
    "sofa": ["couch", "seating"],
    "lamp": ["lighting", "pendant", "sconce", "floor", "table"],
    "light": ["lighting", "lamp", "pendant"],
    "lights": ["lighting", "lamp"],
    "carpet": ["rug", "woven", "wool"],
    "table": ["coffee", "walnut", "oak", "travertine"],
    "art": ["wall", "canvas", "print", "triptych", "frame"],
    "painting": ["wall", "art", "canvas"],
    "chair": ["accent", "armchair", "lounge", "seating"],
    "scandi": ["scandinavian", "nordic", "oak", "birch"],
    "nordic": ["scandinavian", "birch", "light", "minimalist"],
    "mcm": ["mid-century", "mid", "century", "walnut", "tapered"],
    "modern": ["minimalist", "contemporary", "mid-century"],
    "cozy": ["warm", "boucle", "wool", "soft", "plush", "textured"],
    "sleek": ["minimalist", "clean", "matte", "low-profile"],
    "loft": ["industrial", "iron", "reclaimed", "leather", "steel"],
    "affordable": ["budget", "value", "compact"],
    "cheap": ["budget", "value", "under"],
}

# Semantic concept axes used for dense feature-vector cosine similarity.
CONCEPT_AXES: list[tuple[str, set[str]]] = [
    ("cat_sofa", {"sofa", "couch", "loveseat", "sectional", "seater", "upholstered", "cushion"}),
    ("cat_lighting", {"lighting", "lamp", "pendant", "sconce", "chandelier", "bulb", "shade", "glow", "ambient", "warm"}),
    ("cat_rug", {"rug", "carpet", "woven", "wool", "jute", "tufted", "runner", "floor", "pile"}),
    ("cat_table", {"coffee", "table", "center", "walnut", "travertine", "marble", "surface", "shelf", "oval", "round"}),
    ("cat_art", {"wall", "art", "canvas", "print", "framed", "triptych", "botanical", "abstract", "relief", "gallery"}),
    ("cat_chair", {"accent", "chair", "armchair", "lounge", "slipper", "club", "reading", "swivel"}),
    ("style_scandinavian", {"scandinavian", "nordic", "scandi", "oak", "birch", "ash", "airy", "hygge", "pale", "boucle"}),
    ("style_mid_century", {"mid", "century", "mcm", "walnut", "tapered", "brass", "retro", "tufted", "cognac", "teak"}),
    ("style_minimalist", {"minimalist", "minimal", "clean", "monochrome", "travertine", "matte", "sleek", "serene", "linen"}),
    ("style_industrial", {"industrial", "iron", "steel", "reclaimed", "loft", "blackened", "leather", "distressed", "raw"}),
    ("style_japandi", {"japandi", "zen", "organic", "wabi", "low", "natural", "rattan", "calm"}),
    ("vibe_cozy", {"cozy", "warm", "plush", "soft", "inviting", "boucle", "wool", "textured", "comfort", "hygge"}),
    ("vibe_statement", {"statement", "sculptural", "bold", "gallery", "architectural", "focal", "dramatic"}),
    ("vibe_compact", {"compact", "small", "apartment", "studio", "slim", "narrow", "petite", "space"}),
    ("mat_wood", {"wood", "walnut", "oak", "ash", "birch", "reclaimed", "timber", "teak"}),
    ("mat_metal", {"metal", "brass", "iron", "steel", "aluminum", "bronze", "copper"}),
    ("mat_textile", {"fabric", "linen", "velvet", "boucle", "wool", "cotton", "jute", "weave"}),
    ("mat_leather", {"leather", "cognac", "saddle", "hide", "grain"}),
    ("mat_stone_glass", {"travertine", "marble", "stone", "ceramic", "glass", "opal", "plaster"}),
    ("room_living", {"living", "lounge", "family", "entertaining", "conversation"}),
    ("room_bedroom", {"bedroom", "bedside", "suite", "restful", "calm"}),
    ("room_office", {"office", "study", "desk", "reading", "nook", "work"}),
    ("room_dining", {"dining", "entryway", "hallway", "foyer"}),
    ("color_warm", {"ivory", "cream", "oatmeal", "sand", "camel", "cognac", "terracotta", "ochre", "amber", "walnut"}),
    ("color_cool", {"sage", "olive", "slate", "charcoal", "navy", "forest", "smoke", "stone", "gray", "grey"}),
    ("color_dark", {"black", "espresso", "obsidian", "iron", "graphite", "dark"}),
    ("color_light", {"white", "alabaster", "chalk", "birch", "pale", "natural", "cream", "ivory"}),
]

HASH_DIM = 48


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with simple singularization."""
    raw = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw:
        if tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def expand_tokens(tokens: list[str]) -> list[str]:
    """Expand query tokens with domain synonyms for semantic recall."""
    expanded = list(tokens)
    for tok in tokens:
        if tok in SYNONYM_MAP:
            expanded.extend(SYNONYM_MAP[tok])
    return expanded


def embed_text(text: str) -> np.ndarray:
    """Create a deterministic normalized dense vector combining domain concepts + n-gram hashing."""
    tokens = expand_tokens(tokenize(text))
    token_counts = Counter(tokens)

    concept_vec = np.zeros(len(CONCEPT_AXES), dtype=np.float64)
    for idx, (_, vocab) in enumerate(CONCEPT_AXES):
        score = sum(token_counts[w] for w in vocab if w in token_counts)
        if score > 0:
            concept_vec[idx] = 1.0 + math.log1p(score)

    hash_vec = np.zeros(HASH_DIM, dtype=np.float64)
    for tok, count in token_counts.items():
        # Include character 3-grams for partial word similarity (e.g., scandi/scandinavian)
        grams = [tok]
        if len(tok) >= 4:
            grams.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest[:2], "big") % HASH_DIM
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            weight = 1.0 if gram == tok else 0.35
            hash_vec[bucket] += sign * weight * math.sqrt(count)

    # Weight domain concepts stronger than hashed lexical sub-features
    combined = np.concatenate([concept_vec * 2.2, hash_vec * 0.6])
    norm = float(np.linalg.norm(combined))
    if norm > 0:
        combined /= norm
    return combined


CATALOG_PRODUCTS: list[Product] = [
    # ── SOFAS (5) ──────────────────────────────────────────────────────────────
    Product(
        sku="SOF-MCM-001",
        name="Soren Mid-Century Walnut 3-Seater Sofa",
        category="Sofas",
        style="Mid-Century",
        price=1095.0,
        rating=4.8,
        review_count=214,
        in_stock=True,
        stock_count=11,
        colors=["Olive Moss", "Camel Tan", "Charcoal"],
        materials=["Kiln-Dried Walnut", "Performance Linen", "High-Density Foam"],
        dimensions=Dimensions(width_cm=214, depth_cm=88, height_cm=81),
        room_tags=["Living Room", "Lounge"],
        description=(
            "Tailored mid-century modern sofa with tapered solid walnut legs, "
            "button-tufted bench cushion, and stain-resistant woven upholstery."
        ),
        highlights=[
            "Solid walnut tapered leg frame",
            "Reversible performance-linen cushions",
            "Fits standard apartments under 220 cm wide",
        ],
        image_accent="#6D7A58",
    ),
    Product(
        sku="SOF-SCA-002",
        name="Fjord Scandinavian Bouclé Cloud Sofa",
        category="Sofas",
        style="Scandinavian",
        price=1340.0,
        rating=4.9,
        review_count=178,
        in_stock=True,
        stock_count=7,
        colors=["Oatmeal Ivory", "Warm Sand"],
        materials=["White Oak", "Textured Bouclé", "Feather-Down Blend"],
        dimensions=Dimensions(width_cm=226, depth_cm=96, height_cm=78),
        room_tags=["Living Room", "Family Room"],
        description=(
            "Cozy Nordic sofa wrapped in tactile ivory bouclé with deep lounge "
            "seating and pale white-oak plinth accents."
        ),
        highlights=[
            "Plush feather-down wrapped seat cores",
            "OEKO-TEX certified ivory bouclé weave",
            "Warm hygge silhouette for airy rooms",
        ],
        image_accent="#C9B99B",
    ),
    Product(
        sku="SOF-MIN-003",
        name="Kanso Minimalist Low-Profile Linen Sofa",
        category="Sofas",
        style="Minimalist",
        price=980.0,
        rating=4.6,
        review_count=132,
        in_stock=True,
        stock_count=14,
        colors=["Warm Chalk", "Stone Grey"],
        materials=["FSC Ash Wood", "Belgian Linen Blend", "Pocket Coils"],
        dimensions=Dimensions(width_cm=204, depth_cm=90, height_cm=73),
        room_tags=["Living Room", "Studio"],
        description=(
            "Architectural low-profile minimalist sofa featuring crisp squared "
            "arms, removable slipcovers, and calm monochrome upholstery."
        ),
        highlights=[
            "Machine-washable linen slipcovers",
            "Compact 204 cm footprint for urban living",
            "Clean architectural linework",
        ],
        image_accent="#B6B0A4",
    ),
    Product(
        sku="SOF-IND-004",
        name="Mercer Industrial Cognac Leather Sofa",
        category="Sofas",
        style="Industrial",
        price=1680.0,
        rating=4.7,
        review_count=96,
        in_stock=True,
        stock_count=5,
        colors=["Cognac Saddle", "Espresso"],
        materials=["Full-Grain Aniline Leather", "Blackened Steel", "Hardwood Frame"],
        dimensions=Dimensions(width_cm=220, depth_cm=92, height_cm=80),
        room_tags=["Living Room", "Loft", "Home Office"],
        description=(
            "Loft-inspired full-grain cognac leather sofa supported by a matte "
            "blackened-steel sled base that develops a rich patina over time."
        ),
        highlights=[
            "Full-grain vegetable-tanned leather",
            "Welded matte blackened-steel frame",
            "Deep bolsters for relaxed lounging",
        ],
        image_accent="#8F4E2B",
    ),
    Product(
        sku="SOF-MCM-005",
        name="Alder Compact Mid-Century Velvet Loveseat",
        category="Sofas",
        style="Mid-Century",
        price=760.0,
        rating=4.5,
        review_count=89,
        in_stock=True,
        stock_count=18,
        colors=["Terracotta Rust", "Forest Green", "Navy"],
        materials=["Solid Beechwood", "Matte Cotton Velvet", "Sinuous Springs"],
        dimensions=Dimensions(width_cm=158, depth_cm=82, height_cm=79),
        room_tags=["Living Room", "Studio", "Reading Nook", "Bedroom"],
        description=(
            "Space-saving mid-century loveseat with flared wood legs and soft "
            "matte velvet upholstery ideal for compact living rooms or studios."
        ),
        highlights=[
            "Budget-friendly mid-century silhouette",
            "Compact 158 cm width for tight spaces",
            "Tool-free leg assembly in 10 minutes",
        ],
        image_accent="#A8553A",
    ),
    # ── LIGHTING (5) ───────────────────────────────────────────────────────────
    Product(
        sku="LGT-SCA-001",
        name="Lumi Scandinavian Ash & Linen Floor Lamp",
        category="Lighting",
        style="Scandinavian",
        price=215.0,
        rating=4.8,
        review_count=163,
        in_stock=True,
        stock_count=26,
        colors=["Natural Ash", "Warm White"],
        materials=["Solid Ash Wood", "Woven Oatmeal Linen", "Brushed Brass"],
        dimensions=Dimensions(width_cm=42, depth_cm=42, height_cm=158),
        room_tags=["Living Room", "Bedroom", "Reading Nook"],
        description=(
            "Airy Scandinavian tripod floor lamp pairing pale ash wood legs "
            "with a diffused linen drum shade for warm ambient evening light."
        ),
        highlights=[
            "Warm 2700K dimmable LED bulb included",
            "Soft glare-free linen diffuser",
            "Foot-pedal brass dimmer switch",
        ],
        image_accent="#D8C29D",
    ),
    Product(
        sku="LGT-SCA-002",
        name="Norden Scandinavian Dome Table Lamp",
        category="Lighting",
        style="Scandinavian",
        price=145.0,
        rating=4.7,
        review_count=121,
        in_stock=True,
        stock_count=31,
        colors=["Chalk White", "Sage Mist", "Birch"],
        materials=["Powder-Coated Aluminum", "Turned Birch Wood"],
        dimensions=Dimensions(width_cm=28, depth_cm=28, height_cm=43),
        room_tags=["Bedroom", "Home Office", "Living Room"],
        description=(
            "Iconic Nordic mushroom-dome table lamp crafted in matte aluminum "
            "with a warm birch stem for gentle downward task and bedside glow."
        ),
        highlights=[
            "Three-stage touch dimmer",
            "Zero-glare curved metal reflector",
            "Compact bedside or desk footprint",
        ],
        image_accent="#93A392",
    ),
    Product(
        sku="LGT-MCM-003",
        name="Vega Mid-Century Brass Globe Pendant",
        category="Lighting",
        style="Mid-Century",
        price=290.0,
        rating=4.9,
        review_count=145,
        in_stock=True,
        stock_count=15,
        colors=["Aged Brass", "Milk Glass"],
        materials=["Brushed Brass", "Hand-Blown Opal Glass"],
        dimensions=Dimensions(width_cm=38, depth_cm=38, height_cm=52),
        room_tags=["Dining Room", "Living Room", "Entryway"],
        description=(
            "Sculptural mid-century chandelier pendant featuring a hand-blown "
            "opal glass globe suspended from an articulated aged-brass stem."
        ),
        highlights=[
            "Adjustable drop rod (60–140 cm)",
            "Hand-blown diffused milk glass globe",
            "Compatible with sloped ceilings",
        ],
        image_accent="#C49A45",
    ),
    Product(
        sku="LGT-MIN-004",
        name="Aura Minimalist Ribbed Ceramic Table Lamp",
        category="Lighting",
        style="Minimalist",
        price=165.0,
        rating=4.6,
        review_count=84,
        in_stock=True,
        stock_count=22,
        colors=["Alabaster", "Warm Clay"],
        materials=["Matte Stoneware Ceramic", "Raw Linen"],
        dimensions=Dimensions(width_cm=30, depth_cm=30, height_cm=48),
        room_tags=["Living Room", "Bedroom", "Minimalist Studio"],
        description=(
            "Tactile minimalist stoneware table lamp with subtle vertical "
            "fluting and a raw-linen shade that softens monochrome interiors."
        ),
        highlights=[
            "Hand-glazed matte ceramic vessel",
            "Braided natural-cotton power cord",
            "Pairs effortlessly with travertine and oak",
        ],
        image_accent="#CFC7BC",
    ),
    Product(
        sku="LGT-IND-005",
        name="Foundry Industrial Matte Black Arc Lamp",
        category="Lighting",
        style="Industrial",
        price=340.0,
        rating=4.7,
        review_count=77,
        in_stock=True,
        stock_count=9,
        colors=["Matte Black", "Antique Bronze"],
        materials=["Powder-Coated Steel", "Honed Black Marble Base"],
        dimensions=Dimensions(width_cm=40, depth_cm=118, height_cm=192),
        room_tags=["Living Room", "Loft", "Reading Nook"],
        description=(
            "Dramatic cantilevered industrial arc floor lamp anchored by a "
            "solid black marble counterweight to overhang sectionals and chairs."
        ),
        highlights=[
            "118 cm sweeping overhang reach",
            "Weighted solid marble base prevents tipping",
            "Swivel cage-free matte dome shade",
        ],
        image_accent="#3B3D40",
    ),
    # ── RUGS (4) ───────────────────────────────────────────────────────────────
    Product(
        sku="RUG-SCA-001",
        name="Bergen Handwoven Scandinavian Wool Rug",
        category="Rugs",
        style="Scandinavian",
        price=420.0,
        rating=4.9,
        review_count=192,
        in_stock=True,
        stock_count=16,
        colors=["Ivory Cream", "Warm Oat"],
        materials=["100% New Zealand Wool", "Organic Cotton Backing"],
        dimensions=Dimensions(width_cm=240, depth_cm=170, height_cm=2),
        room_tags=["Living Room", "Bedroom"],
        description=(
            "Plush low-shed handwoven Scandinavian wool area rug with subtle "
            "herringbone texture that warms hardwood floors instantly."
        ),
        highlights=[
            "100% undyed New Zealand wool",
            "Naturally stain-resistant dense loop pile",
            "Ideal 240 × 170 cm living room anchor",
        ],
        image_accent="#DDD3C0",
    ),
    Product(
        sku="RUG-MIN-002",
        name="Sora Minimalist Braided Jute & Wool Rug",
        category="Rugs",
        style="Minimalist",
        price=310.0,
        rating=4.7,
        review_count=138,
        in_stock=True,
        stock_count=20,
        colors=["Natural Sand", "Chalk"],
        materials=["Sustainably Harvested Jute", "Felted Wool"],
        dimensions=Dimensions(width_cm=240, depth_cm=170, height_cm=1.5),
        room_tags=["Living Room", "Dining Room", "Bedroom", "Home Office"],
        description=(
            "Organic minimalist flatweave blending golden jute with soft felted "
            "wool for barefoot warmth without visual clutter."
        ),
        highlights=[
            "Softer underfoot than pure jute",
            "Low 1.5 cm clearance for doors and chairs",
            "Reversible double-sided weave",
        ],
        image_accent="#C6B18F",
    ),
    Product(
        sku="RUG-MCM-003",
        name="Bauhaus Mid-Century Geometric Tufted Rug",
        category="Rugs",
        style="Mid-Century",
        price=465.0,
        rating=4.6,
        review_count=104,
        in_stock=True,
        stock_count=10,
        colors=["Ochre Gold", "Terracotta", "Cream", "Charcoal"],
        materials=["Hand-Tufted Wool", "Cotton Canvas"],
        dimensions=Dimensions(width_cm=270, depth_cm=185, height_cm=2),
        room_tags=["Living Room", "Lounge", "Home Office"],
        description=(
            "Bold mid-century geometric area rug with curved architectural color "
            "blocking that ties together walnut furniture and brass accents."
        ),
        highlights=[
            "Generous 270 × 185 cm statement scale",
            "Carved high-low pile definition",
            "Rich ochre and terracotta palette",
        ],
        image_accent="#B97B3A",
    ),
    Product(
        sku="RUG-IND-004",
        name="Ironworks Industrial Charcoal Flatweave Rug",
        category="Rugs",
        style="Industrial",
        price=285.0,
        rating=4.5,
        review_count=68,
        in_stock=True,
        stock_count=13,
        colors=["Charcoal Slate", "Ash Grey"],
        materials=["Recycled Wool Blend", "Heavy Cotton Warp"],
        dimensions=Dimensions(width_cm=240, depth_cm=170, height_cm=1.2),
        room_tags=["Living Room", "Loft", "Home Office"],
        description=(
            "Durable distressed-heather flatweave rug engineered for high-traffic "
            "loft floors, grounding cognac leather and raw steel pieces."
        ),
        highlights=[
            "High-traffic pet- and chair-friendly weave",
            "Subtle tonal distress hides everyday wear",
            "Made with 70% recycled wool fibers",
        ],
        image_accent="#54585D",
    ),
    # ── COFFEE TABLES (4) ──────────────────────────────────────────────────────
    Product(
        sku="TBL-MCM-001",
        name="Eames-Era Mid-Century Oval Walnut Coffee Table",
        category="Coffee Tables",
        style="Mid-Century",
        price=480.0,
        rating=4.8,
        review_count=171,
        in_stock=True,
        stock_count=12,
        colors=["American Walnut"],
        materials=["Solid Walnut Veneer", "Solid Walnut Legs"],
        dimensions=Dimensions(width_cm=122, depth_cm=64, height_cm=42),
        room_tags=["Living Room", "Lounge"],
        description=(
            "Sculpted oval mid-century coffee table with beveled tabletop edges, "
            "a floating slatted lower magazine shelf, and splayed legs."
        ),
        highlights=[
            "Kid-friendly rounded oval corners",
            "Integrated slatted storage shelf",
            "Satin oil-rubbed walnut finish",
        ],
        image_accent="#734A2D",
    ),
    Product(
        sku="TBL-SCA-002",
        name="Oslo Scandinavian Round White Oak Coffee Table",
        category="Coffee Tables",
        style="Scandinavian",
        price=390.0,
        rating=4.7,
        review_count=119,
        in_stock=True,
        stock_count=19,
        colors=["Natural White Oak"],
        materials=["Solid FSC White Oak", "Matte Water-Based Lacquer"],
        dimensions=Dimensions(width_cm=92, depth_cm=92, height_cm=40),
        room_tags=["Living Room", "Studio"],
        description=(
            "Light-toned round Scandinavian coffee table crafted from solid "
            "white oak with gently curved apron rails and airy proportions."
        ),
        highlights=[
            "Solid wood top resists water rings",
            "92 cm round silhouette improves flow",
            "Matches Nordic bouclé and wool palettes",
        ],
        image_accent="#C9AA7E",
    ),
    Product(
        sku="TBL-MIN-003",
        name="Monolith Minimalist Travertine Plinth Coffee Table",
        category="Coffee Tables",
        style="Minimalist",
        price=540.0,
        rating=4.9,
        review_count=94,
        in_stock=True,
        stock_count=8,
        colors=["Honed Cream Travertine"],
        materials=["Natural Honed Travertine Stone", "Reinforced Core"],
        dimensions=Dimensions(width_cm=115, depth_cm=68, height_cm=34),
        room_tags=["Living Room", "Minimalist Studio"],
        description=(
            "Gallery-grade low minimalist plinth coffee table clad in honed "
            "Italian travertine with organic stone veining and matte seal."
        ),
        highlights=[
            "Every slab has one-of-a-kind veining",
            "Low 34 cm architectural profile",
            "Sealed matte surface against coffee stains",
        ],
        image_accent="#D9CFC1",
    ),
    Product(
        sku="TBL-IND-004",
        name="Bridge Industrial Reclaimed Oak & Iron Coffee Table",
        category="Coffee Tables",
        style="Industrial",
        price=430.0,
        rating=4.6,
        review_count=83,
        in_stock=True,
        stock_count=11,
        colors=["Weathered Oak", "Matte Iron"],
        materials=["Reclaimed Oak Timber", "Powder-Coated Iron"],
        dimensions=Dimensions(width_cm=126, depth_cm=66, height_cm=44),
        room_tags=["Living Room", "Loft"],
        description=(
            "Sturdy industrial coffee table pairing thick reclaimed oak planks "
            "with a rigid welded-iron frame and open lower display deck."
        ),
        highlights=[
            "Authentic reclaimed timber grain",
            "Heavy-duty welded iron cross-bracing",
            "Generous surface for books and trays",
        ],
        image_accent="#665445",
    ),
    # ── WALL ART (4) ───────────────────────────────────────────────────────────
    Product(
        sku="ART-MIN-001",
        name="Quietude Minimalist Textured Plaster Canvas",
        category="Wall Art",
        style="Minimalist",
        price=195.0,
        rating=4.8,
        review_count=112,
        in_stock=True,
        stock_count=24,
        colors=["Warm Chalk", "Stone Sand"],
        materials=["Hand-Troweled Mineral Plaster", "Cotton Canvas", "White Oak Float Frame"],
        dimensions=Dimensions(width_cm=90, depth_cm=4, height_cm=120),
        room_tags=["Living Room", "Bedroom", "Entryway"],
        description=(
            "Sculptural minimalist relief canvas hand-finished with arching "
            "mineral plaster strokes framed in pale white oak."
        ),
        highlights=[
            "Real 3D hand-troweled plaster texture",
            "Hang vertically or horizontally",
            "Solid oak floater frame included",
        ],
        image_accent="#D5CEC3",
    ),
    Product(
        sku="ART-MCM-002",
        name="Solstice Mid-Century Abstract Framed Triptych",
        category="Wall Art",
        style="Mid-Century",
        price=260.0,
        rating=4.7,
        review_count=98,
        in_stock=True,
        stock_count=15,
        colors=["Burnt Sienna", "Olive", "Cream", "Walnut Frame"],
        materials=["Archival Giclée Rag Paper", "Solid Walnut Frames", "Anti-Glare Acrylic"],
        dimensions=Dimensions(width_cm=150, depth_cm=3, height_cm=70),
        room_tags=["Living Room", "Dining Room", "Home Office"],
        description=(
            "Coordinated 3-panel mid-century geometric art set printed on "
            "museum-grade cotton rag paper inside thin walnut frames."
        ),
        highlights=[
            "3-piece gallery wall ready out of the box",
            "Shatter-resistant anti-glare glazing",
            "Spans 150 cm cleanly above a 3-seater sofa",
        ],
        image_accent="#A85C3A",
    ),
    Product(
        sku="ART-SCA-003",
        name="Nordic Botanical Fine-Art Print Duo",
        category="Wall Art",
        style="Scandinavian",
        price=155.0,
        rating=4.6,
        review_count=76,
        in_stock=True,
        stock_count=28,
        colors=["Sage Green", "Warm Ivory", "Natural Birch"],
        materials=["310gsm Archival Matte Paper", "Birch Wood Frames"],
        dimensions=Dimensions(width_cm=106, depth_cm=3, height_cm=70),
        room_tags=["Living Room", "Bedroom", "Dining Room"],
        description=(
            "Serene Scandinavian botanical diptych featuring muted sage-leaf "
            "line illustrations mounted in light natural birch frames."
        ),
        highlights=[
            "Two matched 50 × 70 cm framed prints",
            "Archival fade-resistant pigment inks",
            "Pre-installed brass hanging hardware",
        ],
        image_accent="#8FA088",
    ),
    Product(
        sku="ART-IND-004",
        name="Forge Industrial Brushed Metal Wall Relief",
        category="Wall Art",
        style="Industrial",
        price=245.0,
        rating=4.5,
        review_count=59,
        in_stock=False,
        stock_count=0,
        colors=["Burnished Graphite", "Raw Brass"],
        materials=["Brushed Steel", "Burnished Brass Accents"],
        dimensions=Dimensions(width_cm=110, depth_cm=5, height_cm=75),
        room_tags=["Living Room", "Loft", "Home Office"],
        description=(
            "Dimensional industrial wall sculpture composed of overlapping "
            "brushed steel plates with subtle warm brass edge highlights."
        ),
        highlights=[
            "Dramatic architectural shadow depth",
            "Hand-burnished metallic patina",
            "Cleat mount hardware supports flush hang",
        ],
        image_accent="#4A4D52",
    ),
    # ── ACCENT CHAIRS (4) ──────────────────────────────────────────────────────
    Product(
        sku="CHR-MCM-001",
        name="Hansa Mid-Century Walnut & Leather Lounge Chair",
        category="Accent Chairs",
        style="Mid-Century",
        price=640.0,
        rating=4.9,
        review_count=154,
        in_stock=True,
        stock_count=9,
        colors=["Saddle Tan", "Walnut"],
        materials=["Bent Walnut Plywood", "Top-Grain Leather", "High-Resilience Foam"],
        dimensions=Dimensions(width_cm=74, depth_cm=81, height_cm=79),
        room_tags=["Living Room", "Reading Nook", "Home Office"],
        description=(
            "Sculptural mid-century accent chair with curved walnut armrests, "
            "angled reading posture, and supple top-grain saddle leather."
        ),
        highlights=[
            "Ergonomic 105-degree reclined lounge pitch",
            "Hand-stitched saddle leather cushions",
            "Hero accent piece beside floor lamps",
        ],
        image_accent="#9B5E36",
    ),
    Product(
        sku="CHR-SCA-002",
        name="Hygge Scandinavian Bouclé Barrel Armchair",
        category="Accent Chairs",
        style="Scandinavian",
        price=495.0,
        rating=4.8,
        review_count=142,
        in_stock=True,
        stock_count=14,
        colors=["Cream Bouclé", "Warm Taupe"],
        materials=["Curved Bouclé Fabric", "Solid White Oak Swivel Base"],
        dimensions=Dimensions(width_cm=78, depth_cm=76, height_cm=75),
        room_tags=["Living Room", "Bedroom", "Reading Nook"],
        description=(
            "Cocooning Scandinavian barrel accent chair upholstered in plush "
            "cream bouclé with a concealed 360-degree white-oak swivel base."
        ),
        highlights=[
            "Smooth 360-degree hidden swivel",
            "Wraparound curved backrest for reading",
            "Arrives fully assembled",
        ],
        image_accent="#D7CCB8",
    ),
    Product(
        sku="CHR-MIN-003",
        name="Forma Minimalist Linen & Oak Slipper Chair",
        category="Accent Chairs",
        style="Minimalist",
        price=385.0,
        rating=4.6,
        review_count=88,
        in_stock=True,
        stock_count=17,
        colors=["Sandstone Linen", "Alabaster"],
        materials=["Solid White Oak", "Heavyweight Belgian Linen"],
        dimensions=Dimensions(width_cm=68, depth_cm=75, height_cm=74),
        room_tags=["Living Room", "Bedroom", "Minimalist Studio"],
        description=(
            "Armless minimalist slipper chair with exposed joinery and tailored "
            "linen cushioning that slides cleanly into corners or living rooms."
        ),
        highlights=[
            "Slim 68 cm width fits cozy bedrooms",
            "Exposed mortise-and-tenon oak joinery",
            "Breathable heavyweight Belgian linen",
        ],
        image_accent="#C4BAA8",
    ),
    Product(
        sku="CHR-IND-004",
        name="Bleecker Industrial Distressed Leather Club Chair",
        category="Accent Chairs",
        style="Industrial",
        price=590.0,
        rating=4.7,
        review_count=73,
        in_stock=True,
        stock_count=6,
        colors=["Aged Espresso", "Brandy Cognac"],
        materials=["Distressed Top-Grain Leather", "Blackened Iron Frame"],
        dimensions=Dimensions(width_cm=76, depth_cm=82, height_cm=78),
        room_tags=["Living Room", "Loft", "Home Office"],
        description=(
            "Structured industrial club chair combining stitched distressed "
            "leather cushions with an open blackened-iron architectural frame."
        ),
        highlights=[
            "Supple waxed distressed leather",
            "Open iron frame keeps small lofts airy",
            "Pairs directly with Mercer Cognac Sofa",
        ],
        image_accent="#6D432D",
    ),
]


class HybridCatalogIndex:
    """BM25 lexical + dense feature-vector cosine hybrid search with progressive fallback."""

    def __init__(self, products: list[Product] | None = None) -> None:
        self.products: list[Product] = list(products or CATALOG_PRODUCTS)
        self.by_sku: dict[str, Product] = {p.sku.upper(): p for p in self.products}
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._embeddings: np.ndarray = np.zeros((len(self.products), 1), dtype=np.float64)
        self._build_index()

    def _product_document(self, product: Product) -> str:
        # Repeat high-signal fields to boost lexical BM25 precision
        return " ".join(
            [
                product.name,
                product.name,
                product.category,
                product.category,
                product.style,
                product.style,
                " ".join(product.colors),
                " ".join(product.materials),
                " ".join(product.room_tags),
                product.description,
                " ".join(product.highlights),
            ]
        )

    def _build_index(self) -> None:
        self._doc_tokens = []
        self._doc_tf = []
        self._df = Counter()
        vectors: list[np.ndarray] = []

        for product in self.products:
            doc_text = self._product_document(product)
            tokens = tokenize(doc_text)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._doc_tf.append(tf)
            for term in tf:
                self._df[term] += 1
            vectors.append(embed_text(doc_text))

        total_len = sum(len(t) for t in self._doc_tokens)
        self._avgdl = max(1.0, total_len / max(1, len(self.products)))
        self._embeddings = np.vstack(vectors)

    def get_by_sku(self, sku: str) -> Product | None:
        return self.by_sku.get(sku.strip().upper())

    def list_categories(self) -> list[str]:
        return sorted({p.category for p in self.products})

    def list_styles(self) -> list[str]:
        return sorted({p.style for p in self.products})

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = expand_tokens(tokenize(query))
        if not q_tokens:
            return np.zeros(len(self.products), dtype=np.float64)

        n_docs = len(self.products)
        k1 = 1.5
        b = 0.75
        scores = np.zeros(n_docs, dtype=np.float64)

        for idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx])
            score = 0.0
            for term in set(q_tokens):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / self._avgdl)
                score += idf * (freq * (k1 + 1.0)) / denom
            scores[idx] = score

        max_score = float(scores.max()) if scores.size else 0.0
        if max_score > 0:
            scores = scores / max_score
        return scores

    def _semantic_scores(self, query: str) -> np.ndarray:
        if not query.strip():
            return np.zeros(len(self.products), dtype=np.float64)
        q_vec = embed_text(query)
        sims = self._embeddings @ q_vec
        return np.clip(sims, 0.0, 1.0)

    def _matches_filters(
        self,
        product: Product,
        *,
        category: str | None = None,
        style: str | None = None,
        max_price: float | None = None,
        min_price: float | None = None,
        in_stock_only: bool = False,
        room_type: str | None = None,
    ) -> bool:
        if category and product.category.lower() != category.lower():
            return False
        if style and product.style.lower() != style.lower():
            return False
        if max_price is not None and product.price > max_price:
            return False
        if min_price is not None and product.price < min_price:
            return False
        if in_stock_only and not product.in_stock:
            return False
        if room_type:
            room_norm = room_type.lower()
            if not any(room_norm in tag.lower() for tag in product.room_tags):
                return False
        return True

    def search(
        self,
        query: str = "",
        *,
        category: str | None = None,
        style: str | None = None,
        max_price: float | None = None,
        min_price: float | None = None,
        in_stock_only: bool = False,
        room_type: str | None = None,
        limit: int = 6,
        min_results_before_fallback: int = 2,
        allow_fallback: bool = True,
    ) -> tuple[list[ScoredProduct], SearchMetadata]:
        """Run hybrid BM25 + dense cosine search with progressive filter fallback."""
        applied_filters: dict[str, Any] = {}
        if category:
            applied_filters["category"] = category
        if style:
            applied_filters["style"] = style
        if max_price is not None:
            applied_filters["max_price"] = max_price
        if min_price is not None:
            applied_filters["min_price"] = min_price
        if in_stock_only:
            applied_filters["in_stock_only"] = True
        if room_type:
            applied_filters["room_type"] = room_type

        bm25 = self._bm25_scores(query)
        semantic = self._semantic_scores(query)

        def rank_subset(
            *,
            cat: str | None,
            sty: str | None,
            max_p: float | None,
            min_p: float | None,
            stock: bool,
            room: str | None,
        ) -> list[ScoredProduct]:
            scored: list[ScoredProduct] = []
            for idx, product in enumerate(self.products):
                if not self._matches_filters(
                    product,
                    category=cat,
                    style=sty,
                    max_price=max_p,
                    min_price=min_p,
                    in_stock_only=stock,
                    room_type=room,
                ):
                    continue
                lex = float(bm25[idx])
                sem = float(semantic[idx])
                quality_prior = (product.rating / 5.0) * 0.08 + (0.04 if product.in_stock else 0.0)
                if query.strip():
                    combined = 0.55 * lex + 0.45 * sem + quality_prior
                else:
                    combined = product.rating / 5.0 + (0.05 if product.in_stock else 0.0)
                scored.append(
                    ScoredProduct(
                        product=product,
                        score=round(combined, 4),
                        lexical_score=round(lex, 4),
                        semantic_score=round(sem, 4),
                    )
                )
            scored.sort(key=lambda item: (item.score, item.product.rating, -item.product.price), reverse=True)
            return scored

        cur_cat = category
        cur_style = style
        cur_max_price = max_price
        cur_min_price = min_price
        cur_stock = in_stock_only
        cur_room = room_type

        results = rank_subset(
            cat=cur_cat,
            sty=cur_style,
            max_p=cur_max_price,
            min_p=cur_min_price,
            stock=cur_stock,
            room=cur_room,
        )

        relaxed_filters: list[str] = []
        fallback_reasons: list[str] = []
        has_any_filter = bool(applied_filters)

        if allow_fallback and has_any_filter and len(results) < min_results_before_fallback:
            # Step 1: Gently widen max_price (+30%) first
            if cur_max_price is not None and len(results) < min_results_before_fallback:
                widened = round(cur_max_price * 1.30, 2)
                widened_results = rank_subset(
                    cat=cur_cat,
                    sty=cur_style,
                    max_p=widened,
                    min_p=cur_min_price,
                    stock=cur_stock,
                    room=cur_room,
                )
                if len(widened_results) > len(results):
                    results = widened_results
                    relaxed_filters.append("max_price (+30%)")
                    fallback_reasons.append(
                        f"widened price ceiling from ${cur_max_price:.0f} to ${widened:.0f}"
                    )
                    cur_max_price = widened

            # Step 2: Relax strict style constraint while preserving category & semantic ranking
            if cur_style is not None and len(results) < min_results_before_fallback:
                no_style_results = rank_subset(
                    cat=cur_cat,
                    sty=None,
                    max_p=cur_max_price,
                    min_p=cur_min_price,
                    stock=cur_stock,
                    room=cur_room,
                )
                if len(no_style_results) > len(results):
                    results = no_style_results
                    relaxed_filters.append("style")
                    fallback_reasons.append(f"relaxed strict '{cur_style}' style filter")
                    cur_style = None

            # Step 3: Remove max_price / min_price altogether (still keeping category & style)
            if (cur_max_price is not None or cur_min_price is not None) and len(
                results
            ) < min_results_before_fallback:
                no_price_results = rank_subset(
                    cat=cur_cat,
                    sty=cur_style,
                    max_p=None,
                    min_p=None,
                    stock=cur_stock,
                    room=cur_room,
                )
                if len(no_price_results) > len(results):
                    results = no_price_results
                    if "max_price" not in relaxed_filters and cur_max_price is not None:
                        relaxed_filters.append("max_price")
                        fallback_reasons.append("removed price ceiling to show closest options")
                    if cur_min_price is not None:
                        relaxed_filters.append("min_price")
                    cur_max_price = None
                    cur_min_price = None

            # Step 3b: If still < min_results and style is still active, relax style while keeping category
            if cur_style is not None and len(results) < min_results_before_fallback:
                cat_only_results = rank_subset(
                    cat=cur_cat,
                    sty=None,
                    max_p=cur_max_price,
                    min_p=cur_min_price,
                    stock=cur_stock,
                    room=cur_room,
                )
                if len(cat_only_results) > len(results):
                    results = cat_only_results
                    relaxed_filters.append("style")
                    fallback_reasons.append(f"relaxed strict '{cur_style}' style filter")
                    cur_style = None

            # Step 4: Relax room_type or category as final safety net
            if cur_room is not None and len(results) < min_results_before_fallback:
                no_room_results = rank_subset(
                    cat=cur_cat,
                    sty=cur_style,
                    max_p=cur_max_price,
                    min_p=cur_min_price,
                    stock=cur_stock,
                    room=None,
                )
                if len(no_room_results) > len(results):
                    results = no_room_results
                    relaxed_filters.append("room_type")
                    fallback_reasons.append(f"broadened beyond '{cur_room}' room tag")
                    cur_room = None

            if cur_cat is not None and len(results) < min_results_before_fallback:
                broad_results = rank_subset(
                    cat=None,
                    sty=cur_style,
                    max_p=cur_max_price,
                    min_p=cur_min_price,
                    stock=cur_stock,
                    room=cur_room,
                )
                if len(broad_results) > len(results):
                    results = broad_results
                    relaxed_filters.append("category")
                    fallback_reasons.append(f"broadened beyond '{cur_cat}' category")

        fallback_triggered = bool(relaxed_filters)
        fallback_reason = (
            "Strict filters matched fewer than 2 items; " + ", ".join(fallback_reasons) + "."
            if fallback_triggered
            else None
        )

        metadata = SearchMetadata(
            query=query,
            applied_filters=applied_filters,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            relaxed_filters=relaxed_filters,
            total_matches=len(results),
        )
        return results[:limit], metadata
