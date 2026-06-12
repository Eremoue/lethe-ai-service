"""Layer B — Microsoft Presidio with the French spaCy model.

Loaded lazily at FastAPI lifespan startup. Disable in environments where the
~600 MB spaCy/Presidio install is undesirable (CI default) by setting
``LETHE_ENABLE_PRESIDIO=false``.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from lethe_ai.models import DetectionSource, PiiCategory, SpanInternal
from lethe_ai.settings import settings

LOGGER = logging.getLogger(__name__)

# Punctuation stripped around tokens before stop-list lookups — includes
# typographic apostrophes/quotes (U+2019: "d'amortissement" written with the
# curly apostrophe must still match "amortissement" after the strip).
_TOKEN_PUNCT = ",.;:()[]—-'\u2019\u00ab\u00bb\""

# Mapping from Presidio entity types to our unified taxonomy.
_PRESIDIO_TO_CATEGORY: dict[str, PiiCategory] = {
    "PERSON": PiiCategory.PRIVATE_PERSON,
    "EMAIL_ADDRESS": PiiCategory.PRIVATE_EMAIL,
    "PHONE_NUMBER": PiiCategory.PRIVATE_PHONE,
    "LOCATION": PiiCategory.PRIVATE_ADDRESS,
    "URL": PiiCategory.PRIVATE_URL,
    "DATE_TIME": PiiCategory.PRIVATE_DATE,
    "CREDIT_CARD": PiiCategory.ACCOUNT_NUMBER,
    "IBAN_CODE": PiiCategory.IBAN,
    "IP_ADDRESS": PiiCategory.SECRET,
}

# spaCy fr_core_news_lg occasionally tags everyday French nouns as PERSON or
# LOCATION (especially when the word is the first token of a line or appears in
# all-caps). Drop hits matching this list to avoid redacting weekday/month names
# and other generic vocabulary that are never PII on their own.
_FR_STOPLIST: frozenset[str] = frozenset(
    word.casefold()
    for word in (
        # Weekdays / months / parts of the day
        "lundi",
        "mardi",
        "mercredi",
        "jeudi",
        "vendredi",
        "samedi",
        "dimanche",
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
        "matin",
        "midi",
        "soir",
        "nuit",
        # Forms of address
        "monsieur",
        "madame",
        "mademoiselle",
        "monsieur,",
        "madame,",
        "objet",
        "destinataire",
        "expéditeur",
        # Generic location nouns NER sometimes flags as LOC
        "ville",
        "pays",
        "adresse",
        "rue",
        "avenue",
        "boulevard",
        "place",
        # Generic admin / contract vocabulary
        "service",
        "société",
        "client",
        "contrat",
        "titulaire",
        "facture",
        "devis",
        "bon",
        "commande",
        "abonné",
        # Invoice / accounting vocabulary
        "total",
        "sous-total",
        "montant",
        "somme",
        "dont",
        "tva",
        "ht",
        "ttc",
        "solde",
        "remise",
        "réduction",
        "acompte",
        "pack",
        "offre",
        "tarif",
        # Legal mentions
        "rcs",
        "siret",
        "siren",
        "siège",
        "capital",
        # Table headers / financial documents
        "valeur",
        "valeurs",
        "date",
        "dates",
        "code",
        "codes",
        "profil",
        "profils",
        "supports",
        "isin",
        "soit",
        "atteinte",
        "désinvesti",
        "réinvesti",
        "nombre",
        "parts",
        "part",
        # Polite forms used in admin/business letters
        "toujours",
        "veuillez",
        "soucieux",
        "soucieuses",
        # Invoice / admin vocabulary the FR NER model tags as PERSON on its own
        "émettrice",
        "émetteur",
        "virement",
        "prestation",
        "prestations",
        "récapitulatif",
        "échéance",
        "émission",
        "moyen",
        # English invoice / business vocabulary — a French NER model run on an
        # English document mis-tags these single words as PERSON/LOCATION.
        "invoice",
        "bill",
        "billing",
        "billed",
        "subscription",
        "workspace",
        "standard",
        "premium",
        "enterprise",
        "amount",
        "due",
        "subtotal",
        "description",
        "details",
        "payment",
        "payments",
        "credit",
        "credits",
        "balance",
        "summary",
        "quantity",
        "price",
        "discount",
        "shipping",
        "tax",
        "vat",
        "reg",
        # Country names (FR + EN) — a country alone is not PII; whole-value match
        # only, so a person called "France …" is unaffected.
        "france",
        "suisse",
        "switzerland",
        "belgique",
        "belgium",
        "luxembourg",
        "allemagne",
        "germany",
        "espagne",
        "spain",
        "italie",
        "italy",
        "portugal",
        "canada",
        "irlande",
        "ireland",
    )
)

# Business / structural document vocabulary (FR + EN) that is *never* a person
# name. Used for a token-level rule: a multi-token PERSON span is rejected as
# soon as one of its tokens is generic, which kills title-cased headings such as
# "Billing Period", "Workspace Standard" or "Amount Due" that a French NER model
# hallucinates as people on a non-French document. Deliberately excludes country
# names (a first name like "France" must survive inside a real full name).
_GENERIC_DOC_TOKENS: frozenset[str] = frozenset(
    (
        "invoice",
        "bill",
        "billing",
        "billed",
        "period",
        "subscription",
        "workspace",
        "standard",
        "premium",
        "enterprise",
        "business",
        "basic",
        "amount",
        "due",
        "total",
        "subtotal",
        "description",
        "detail",
        "details",
        "payment",
        "payments",
        "credit",
        "credits",
        "balance",
        "summary",
        "quantity",
        "unit",
        "price",
        "discount",
        "item",
        "reference",
        "currency",
        "rate",
        "status",
        "shipping",
        "paid",
        "export",
        "next",
        "date",
        "vat",
        "tva",
        "tax",
        "reg",
        # French equivalents not already implied above.
        "facture",
        "montant",
        "abonnement",
        "paiement",
        "période",
        "quantité",
        "prix",
        "remise",
        # Product-sheet vocabulary: "Marque : LAPIERRE\nModèle : …" gets tagged
        # as one PERSON entity by the FR NER; the newline split then leaves a
        # bare "Modèle" fragment that must die here.
        "modèle",
        "model",
        "marque",
        "brand",
        # English invoice vocabulary the FR NER hallucinates as entities
        # (observed on a real Scaleway invoice, 2026-06-11).
        "issued",
        "seller",
        "council",
        "directive",
        "directives",
        "containers",
        "registry",
        "resources",
        "bandwidth",
        "usage",
        # Time/timezone vocabulary ("1:24:47 PM UTC" → ORG "PM UTC").
        "utc",
        "gmt",
        "cet",
        "cest",
        "am",
        "pm",
        # English month names ("May 1" was LOC-tagged 43 times on one invoice).
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        # French accounting (PCG) and corporate-act vocabulary: on a bilan or
        # an AG report the FR NER tags most line items and headings as ORG or
        # PERSON ("ACTIF", "Réserve légale", "QUATRIÈME DÉCISION",
        # "CERTIFIÉ SINCÈRE"...). One generic token kills the span.
        "actif",
        "passif",
        "bilan",
        "exercice",
        "annexe",
        "annexes",
        "résultat",
        "resultat",
        "comptes",
        "compte",
        "comptables",
        "comptable",
        "immobilisations",
        "immobilisation",
        "immo",
        "amortissements",
        "amortissement",
        "amort",
        "provisions",
        "provision",
        "créances",
        "creances",
        "dettes",
        "capitaux",
        "réserves",
        "reserves",
        "réserve",
        "reserve",
        "report",
        "subventions",
        "participations",
        "concessions",
        "constructions",
        "installations",
        "terrains",
        "salaires",
        "cotisations",
        "charges",
        "produits",
        "gains",
        "pertes",
        "perte",
        "exploitation",
        "exceptionnel",
        "financier",
        "financiers",
        "financières",
        "financieres",
        "bancaires",
        "fournisseurs",
        "clients",
        "rubriques",
        "rubrique",
        "postes",
        "poste",
        "ventilation",
        "brut",
        "net",
        "primes",
        "prêts",
        "prets",
        "titres",
        "actions",
        "bénéfices",
        "benefices",
        "chiffre",
        "dotations",
        "reprises",
        "taxes",
        "déductible",
        "deductible",
        "statutaires",
        "légale",
        "legale",
        "mobilières",
        "mobilieres",
        "valeurs",
        # Corporate acts / AG vocabulary.
        "attestation",
        "conformité",
        "conformite",
        "pouvoir",
        "pouvoirs",
        "décision",
        "decision",
        "décisions",
        "decisions",
        "résolution",
        "resolution",
        "assemblée",
        "assemblee",
        "registre",
        "associé",
        "associe",
        "associés",
        "associes",
        "président",
        "president",
        "soussigné",
        "soussigne",
        "déclarant",
        "declarant",
        "certifié",
        "certifie",
        "sincère",
        "sincere",
        "constitue",
        "constituée",
        "constituee",
        "établir",
        "etablir",
        "informations",
        "commentaire",
        "commentaires",
        "mouvements",
        "divers",
        "diverses",
        "anciennement",
        "biens",
        "bureau",
        "bureaux",
        "mode",
        "études",
        "etudes",
        "matériel",
        "materiel",
        "informatique",
        "équipement",
        "equipement",
        "bâtiments",
        "batiments",
        "commerciaux",
        "multirisques",
        "voyages",
        "instruments",
        "groupes",
        "supportée",
        "supportee",
        "règlement",
        "reglement",
        "corporelles",
        "incorporelles",
        "extracommunautaire",
        "fonds",
        "principal",
        "étranger",
        "etranger",
        # A company name never contains a civility.
        "monsieur",
        "madame",
        # E-signature envelope headers.
        "docusign",
        "envelope",
        # Cloud/infra product vocabulary (Scaleway-style invoices: "Network",
        # "Managed Databases", "Snapshot — FR-PAR-1" all ORG-tagged).
        "network",
        "networks",
        "database",
        "databases",
        "managed",
        "snapshot",
        "cache",
        "internal",
        "domain",
        "query",
        "loadbalancer",
        "gateway",
        "instance",
        "instances",
        "server",
        "servers",
        "backup",
        "iops",
    )
)


def _generic_tokens(value: str) -> bool:
    """True if any whitespace token of ``value`` is generic document vocabulary."""
    return any(
        token.strip(_TOKEN_PUNCT).casefold() in _GENERIC_DOC_TOKENS
        for token in value.split()
        if token.strip(_TOKEN_PUNCT)
    )


# French + English articles / prepositions / conjunctions. A span made *only* of
# these is never PII on its own. Matters because the title-cased second pass turns
# "11 PROMENADE DE LA SOURCE" into a "De La" candidate which, promoted to PERSON,
# gets search-then-redacted everywhere it occurs ("DE LA" alone).
_FUNCTION_WORDS: frozenset[str] = frozenset(
    (
        "de",
        "du",
        "des",
        "d",
        "la",
        "le",
        "les",
        "l",
        "un",
        "une",
        "et",
        "ou",
        "en",
        "au",
        "aux",
        "à",
        "the",
        "of",
        "and",
        "or",
        "for",
        "to",
        "from",
        "by",
        "with",
        "a",
        "an",
        "as",
        # "as well" is tagged PERSON (0.85) by the FR NER on English prose.
        "well",
    )
)


def _is_only_function_words(value: str) -> bool:
    """True if every token of ``value`` is an article/preposition/conjunction."""
    tokens = [token.strip(_TOKEN_PUNCT).casefold() for token in value.split()]
    tokens = [token for token in tokens if token]
    return bool(tokens) and all(token in _FUNCTION_WORDS for token in tokens)


# Street-type words that mark a real postal address. Under the physical-persons
# policy, a LOCATION span with neither a digit nor one of these is a bare place
# name (city, region) and is not redacted — only postal addresses are.
_ADDRESS_MARKERS: frozenset[str] = frozenset(
    (
        "rue",
        "avenue",
        "av",
        "bd",
        "boulevard",
        "route",
        "rte",
        "impasse",
        "allée",
        "allee",
        "chemin",
        "place",
        "quai",
        "cours",
        "promenade",
        "passage",
        "square",
        "voie",
        "faubourg",
        "résidence",
        "residence",
        "lotissement",
        "esplanade",
        "sentier",
        "montée",
        "montee",
        "zone",
        "street",
        "st",
        "road",
        "rd",
        "ave",
        "lane",
        "drive",
        "way",
        "court",
        # Postal-routing tokens: "BP 438", "75366 Paris CEDEX 08".
        "cedex",
        "bp",
    )
)


def _has_address_marker(value: str) -> bool:
    """True if ``value`` contains a street-type token (rue, avenue, BP, cedex…).

    A digit alone is NOT enough: the FR NER tags fragments like "May 1" or
    "DEV1-M - fr-par-1" as LOCATION, and they all carry digits. Real numbered
    street addresses are caught deterministically by the regex layer anyway.
    """
    tokens = {token.strip(_TOKEN_PUNCT).casefold() for token in value.split()}
    return bool(tokens & _ADDRESS_MARKERS)


# Company legal forms + business keywords. Under the physical-persons policy a
# PERSON span containing any of these is an organisation, not a person.
_ORG_TERMS: frozenset[str] = frozenset(
    (
        "sas",
        "sasu",
        "sarl",
        "eurl",
        "sci",
        "selarl",
        "scp",
        "sa",
        "ag",
        "gmbh",
        "inc",
        "ltd",
        "llc",
        "plc",
        "bv",
        "nv",
        "spa",
        "srl",
        "cie",
        "compagnie",
        "groupe",
        "group",
        "holding",
        "expertise",
        "audit",
        "conseil",
        "conseils",
        "consulting",
        "services",
        "solutions",
        "technologies",
        "banque",
        "assurance",
        "assurances",
        "associés",
        "associes",
        "partners",
        "cabinet",
        "établissement",
        "etablissement",
        "proforma",
    )
)


def _contains_org_term(value: str) -> bool:
    """True if any token of ``value`` is a company legal form or business keyword."""
    return any(token.strip(_TOKEN_PUNCT).casefold() in _ORG_TERMS for token in value.split())


def _disable_unused_pipes(nlp_engine: Any) -> None:
    """Drop spaCy components the NER path does not need — the dependency
    ``parser`` is the costliest and is unused by Presidio's recognizers — to cut
    per-document latency. Best-effort: silently skips if the engine's internal
    layout differs from the expected ``{lang_code: Language}`` mapping."""
    try:
        models = getattr(nlp_engine, "nlp", None)
        if not isinstance(models, dict):
            return
        for nlp in models.values():
            for pipe in ("parser",):
                if pipe in getattr(nlp, "pipe_names", []):
                    nlp.disable_pipe(pipe)
    except Exception as ex:  # pragma: no cover - defensive
        LOGGER.warning("Could not disable unused spaCy pipes: %s", ex)


def configure_tldextract_offline() -> None:
    """Force ``tldextract`` into offline, lock-free mode.

    Presidio's built-in ``EmailRecognizer`` validates an email's TLD by calling
    the module-level ``tldextract.extract``. By default tldextract downloads the
    Public Suffix List over HTTPS and caches it behind a ``FileLock``. In the AI
    service pod egress is DNS-only (NetworkPolicy) and ``/tmp`` is an in-memory
    emptyDir, so the download never completes and the lock times out — roughly
    40s of stall per request, after which Presidio drops the email recognizer.

    ``suffix_list_urls=()`` disables the network fetch (falls back to the
    snapshot bundled in the tldextract package) and ``cache_dir=None`` disables
    the disk cache and its ``FileLock`` entirely. TLD validation stays correct.
    """
    try:
        import tldextract
    except ImportError:  # pragma: no cover - tldextract ships with Presidio
        return
    offline = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())
    # EmailRecognizer resolves ``tldextract.extract`` on the package at call
    # time, so replace the package attribute and the backing global instance.
    tldextract.extract = offline  # type: ignore[assignment]
    tldextract.tldextract.TLD_EXTRACTOR = offline
    LOGGER.info("tldextract set to offline mode (snapshot-only, no cache/lock).")


class PresidioFrDetector:
    name = "presidio_fr"

    def __init__(self) -> None:
        self._analyzer: Any | None = None
        self._nlp_engine: Any | None = None
        self._enabled = settings.enable_presidio

    def load(self) -> None:
        """Instantiate the Presidio AnalyzerEngine with the French spaCy model.

        Imports are deferred so the module stays importable even when Presidio
        is not installed in the environment (CI, light dev containers).
        """
        if not self._enabled:
            LOGGER.info("Presidio FR detector disabled by configuration.")
            return
        if self._analyzer is not None:
            return
        # Must run before the AnalyzerEngine (and its EmailRecognizer) is built,
        # otherwise the first email validation stalls on tldextract's blocked PSL
        # download + FileLock (see configure_tldextract_offline).
        configure_tldextract_offline()
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
        except ImportError as ex:
            LOGGER.warning("Presidio not installed (%s) — detector disabled.", ex)
            self._enabled = False
            return

        try:
            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "fr", "model_name": settings.spacy_model}],
                }
            )
            nlp_engine = provider.create_engine()
            self._nlp_engine = nlp_engine
            _disable_unused_pipes(nlp_engine)
            self._analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["fr"])
            LOGGER.info("Presidio FR detector loaded with spaCy model '%s'.", settings.spacy_model)
            self._warm_up()
        except Exception as ex:  # pragma: no cover - depends on local env
            LOGGER.warning("Failed to initialise Presidio FR (%s) — detector disabled.", ex)
            self._enabled = False
            self._analyzer = None
            self._nlp_engine = None

    def _warm_up(self) -> None:
        """Trigger one tiny inference at load so the first real request does not
        pay the spaCy/thinc JIT warm-up cost."""
        try:
            self.detect("Jean Dupont")
        except Exception as ex:  # pragma: no cover - defensive
            LOGGER.warning("Presidio FR warm-up failed: %s", ex)

    def detect(self, text: str) -> list[SpanInternal]:
        if not self._enabled or self._analyzer is None or not text:
            return []

        spans: list[SpanInternal] = []
        spans.extend(self._analyze_variant(text))

        # spaCy fr_core_news_lg is trained on case-mixed press corpus and rarely
        # recognizes proper nouns when the input is ALL UPPERCASE (common in
        # French administrative documents : "DUVAL NOEL", "7 RUE DUPONT").
        # Run a second pass on a title-cased copy and map the spans back to
        # offsets in the original text — identical length means index parity.
        if _has_uppercase_runs(text):
            normalized = _normalize_case(text)
            if normalized != text and len(normalized) == len(text):
                spans.extend(self._analyze_variant(normalized, original_text=text))

        return spans

    def _analyze_variant(
        self,
        analysis_text: str,
        original_text: str | None = None,
    ) -> list[SpanInternal]:
        if self._analyzer is None:
            return []

        # Run the spaCy pipeline ONCE and feed the artifacts to both Presidio's
        # analyze() and the MISC sweep. Without this, analyze() re-runs
        # process_text() internally (see AnalyzerEngine.analyze) and
        # _extract_misc_persons() runs it a second time — i.e. 2 spaCy passes per
        # variant, doubled again by the uppercase second pass. Sharing the
        # artifacts halves the model passes with no change to the output.
        artifacts = None
        if self._nlp_engine is not None:
            try:
                artifacts = self._nlp_engine.process_text(analysis_text, "fr")
            except Exception as ex:  # pragma: no cover
                LOGGER.warning("spaCy process_text failed: %s", ex)
                artifacts = None
        try:
            results = self._analyzer.analyze(
                text=analysis_text, language="fr", nlp_artifacts=artifacts
            )
        except Exception as ex:  # pragma: no cover
            LOGGER.warning("Presidio analyze failed: %s", ex)
            return []

        source_text = original_text if original_text is not None else analysis_text
        out: list[SpanInternal] = []
        for result in results:
            category = _PRESIDIO_TO_CATEGORY.get(result.entity_type)
            if category is None:
                continue
            value = source_text[result.start : result.end]
            routed = route_span_category(value, category)
            if routed is None:
                continue
            out.append(
                SpanInternal(
                    text=value,
                    category=routed,
                    confidence=float(result.score),
                    source=DetectionSource.PRESIDIO_FR,
                )
            )

        # spaCy fr_core_news_lg often tags person names as MISC when the surname
        # collides with a common French word (participles, adjectives, names of
        # towns: "Manon Prouvée", "Lucas Lemoine"). Presidio's default mapping
        # drops MISC entirely. Catch them via the underlying NLP engine and
        # promote them to PERSON when they look like proper-noun bigrams.
        if artifacts is not None:
            out.extend(self._extract_misc_persons(artifacts, source_text))
            out.extend(self._extract_org_companies(artifacts, source_text))
        return out

    def _extract_org_companies(
        self,
        artifacts: Any,
        source_text: str,
    ) -> list[SpanInternal]:
        """Surface spaCy organisation entities as COMPANY spans.

        Presidio's NlpArtifacts RENAMES spaCy labels through its entity
        mapping: ORG comes out as ``ORGANIZATION`` (and some ORG land in
        MISC). We therefore accept both, plus MISC entities that carry an
        explicit company marker ("Cabinet Mistral"). The category is opt-in:
        under the default physical-persons scope these spans are filtered out
        by fusion, so emitting them is free.
        """
        out: list[SpanInternal] = []
        for ent in getattr(artifacts, "entities", []):
            label = ent.label_
            if label in ("ORG", "ORGANIZATION"):
                # fr_core_news_lg ORG tagging is decent but unscored via
                # artifacts; fixed confidence above the default threshold.
                confidence = 0.7
            elif label == "MISC" and _contains_org_term(ent.text):
                confidence = 0.6
            else:
                continue
            value = source_text[ent.start_char : ent.end_char]
            cleaned = value.strip()
            if len(cleaned) < 3:
                continue
            # ALL-CAPS acronym runs are mostly hallucinated ORGs on non-French
            # documents (UTC, NAF, EC, "PM UTC"). Real short company names
            # (EDF, BNP) are still reachable through the legal-form regex and
            # user custom_terms — precision wins for the NER layer.
            tokens = cleaned.split()
            if tokens and all(t.isupper() and t.isalpha() and len(t) <= 4 for t in tokens):
                continue
            # NER ORGs carrying digits ("PAR1", "Run — PAR1", "EC and 2008/8/EC")
            # or dash-joined table fragments ("Edge Services — Cache") are
            # product/region codes glued by the extraction, not companies.
            if any(ch.isdigit() for ch in cleaned):
                continue
            if _is_dash_fragment(cleaned):
                continue
            if route_span_category(value, PiiCategory.COMPANY) is None:
                continue
            out.append(
                SpanInternal(
                    text=value,
                    category=PiiCategory.COMPANY,
                    confidence=confidence,
                    source=DetectionSource.PRESIDIO_FR,
                )
            )
        return out

    def _extract_misc_persons(
        self,
        artifacts: Any,
        source_text: str,
    ) -> list[SpanInternal]:
        out: list[SpanInternal] = []
        for ent in getattr(artifacts, "entities", []):
            if ent.label_ != "MISC":
                continue
            if not _looks_like_person_name(ent.text):
                continue
            value = source_text[ent.start_char : ent.end_char]
            if _is_stopword(value, PiiCategory.PRIVATE_PERSON):
                continue
            out.append(
                SpanInternal(
                    text=value,
                    category=PiiCategory.PRIVATE_PERSON,
                    # Below the default min_confidence (0.5): the MISC->PERSON
                    # promotion is intrinsically unreliable (it fired on companies
                    # and document vocabulary — "Qonto", "PROFORMA TROPICAL",
                    # "Virement"), so make it opt-in — only callers that lower
                    # min_confidence get these speculative hits.
                    confidence=0.45,
                    source=DetectionSource.PRESIDIO_FR,
                )
            )
        return out


def _is_stopword(value: str, category: PiiCategory) -> bool:
    """Reject NER hits whose value is clearly not PII.

    Only applied to categories that are prone to false positives on common
    nouns (PERSON, LOCATION/ADDRESS and COMPANY). Strict-shape categories
    already have deterministic validators upstream.

    Two rules:
    1. Hard stop-list of French weekdays/months/admin vocabulary.
    2. Short ALL-CAPS tokens (≤ 4 letters) such as ``OFF``, ``RTT``, ``CP``,
       ``ABS``, ``NA`` — these are overwhelmingly status codes in spreadsheets
       and timesheets, not people or places. Not applied to COMPANY: short
       all-caps company names are common and legitimate (EDF, BNP, SNCF).
    """
    if category not in (
        PiiCategory.PRIVATE_PERSON,
        PiiCategory.PRIVATE_ADDRESS,
        PiiCategory.COMPANY,
    ):
        return False
    # NER spans crossing a line break mix unrelated values ("LAPIERRE\nModèle").
    # Judge each line on its own: the span is only a stopword if every fragment
    # is — otherwise keep it and let the fusion newline-split drop the generic
    # fragments individually.
    if "\n" in value:
        fragments = [fragment.strip() for fragment in value.split("\n") if fragment.strip()]
        return bool(fragments) and all(_is_stopword(fragment, category) for fragment in fragments)
    cleaned = value.strip()
    if cleaned.casefold() in _FR_STOPLIST:
        return True
    if _is_only_function_words(cleaned):
        return True
    if (
        category is not PiiCategory.COMPANY
        and cleaned.isupper()
        and cleaned.isalpha()
        and len(cleaned) <= 4
    ):
        return True
    # Generic document vocabulary ("Billing Period", "Prix u. HT", "Référence",
    # VAT/TVA lines) is never PII, whether NER tagged it PERSON or LOCATION. Safe
    # for addresses too: the generic set carries no street-type words, so a real
    # address ("15 rue Thiers") has no generic token.
    if _generic_tokens(cleaned):
        return True
    # Physical-persons policy: a LOCATION with neither a digit nor a street-type
    # word is a bare place name (city/region), not a postal address — keep it.
    if category is PiiCategory.PRIVATE_ADDRESS and not _has_address_marker(cleaned):
        return True
    # French toponyms ("SUCY-EN-BRIE", "Plan-les-Ouates") get PERSON-tagged in
    # all-caps headers; the hyphenated locative particle is a sure signal.
    if _TOPONYM_PARTICLE.search(cleaned.casefold()):
        return True
    return False


_TOPONYM_PARTICLE = re.compile(r"-(?:en|sur|sous|les|lès|aux|le|la)-")


def route_span_category(value: str, category: PiiCategory) -> PiiCategory | None:
    """Scope routing for NER spans: returns the final category, or None to drop.

    The historical "physical persons only" rule *rejected* anything that looked
    like an organisation. Companies are now a first-class (opt-in) category, so
    the same signal reroutes instead of dropping:

    - a PERSON span carrying a company marker (legal form, business keyword)
      becomes COMPANY — whether it is then redacted depends on the caller's
      enabled categories;
    - a COMPANY span naming a public institution (URSSAF, tribunal, DGFIP…) is
      dropped — institutions are never secrets, and masking them destroys the
      document's meaning;
    - the usual stop-lists apply last.
    """
    if category is PiiCategory.PRIVATE_PERSON and _contains_org_term(value):
        category = PiiCategory.COMPANY
    if category is PiiCategory.COMPANY and _contains_institution_term(value):
        return None
    # A bare legal form ("SAS", "SARL Groupe") is document vocabulary, not a
    # company name — every token must not be an org marker.
    if category is PiiCategory.COMPANY and _is_only_org_terms(value):
        return None
    if _is_stopword(value, category):
        return None
    return category


def _is_only_org_terms(value: str) -> bool:
    tokens = [token.strip(_TOKEN_PUNCT).casefold() for token in value.split()]
    tokens = [token for token in tokens if token]
    return bool(tokens) and all(token in _ORG_TERMS for token in tokens)


# Public bodies and institutions: never redacted, even under the companies
# scope. Single words are matched per token (so "café" does not hit "caf");
# multi-word names are matched as casefolded substrings.
_INSTITUTION_TOKENS: frozenset[str] = frozenset(
    (
        "urssaf",
        "cpam",
        "caf",
        "dgfip",
        "insee",
        "carsat",
        "msa",
        "cnav",
        "cnaf",
        "agirc",
        "arrco",
        "greffe",
        "tribunal",
        "préfecture",
        "prefecture",
        "ministère",
        "ministere",
        "mairie",
        "rectorat",
        "académie",
        "academie",
    )
)

_INSTITUTION_PHRASES: tuple[str, ...] = (
    "pôle emploi",
    "pole emploi",
    "france travail",
    "banque de france",
    "sécurité sociale",
    "securite sociale",
    "cour d'appel",
    "cour de cassation",
    "conseil de prud",
    "trésor public",
    "tresor public",
    "impôts",
    "impots",
    "finances publiques",
    "république française",
    "republique francaise",
    "chambre de commerce",
    "chambre des métiers",
    "chambre des metiers",
    "conseil départemental",
    "conseil departemental",
    "conseil régional",
    "conseil regional",
)


def _is_dash_fragment(value: str) -> bool:
    """True for table-cell fragments glued around a spaced dash ("Run — PAR").

    Company names are written without spaced dashes; PDF extraction however
    concatenates adjacent table cells that way.
    """
    # Plain hyphen, en dash (U+2013), em dash (U+2014) — all spaced.
    return " - " in value or " \u2013 " in value or " \u2014 " in value


def _contains_institution_term(value: str) -> bool:
    folded = value.casefold()
    if any(phrase in folded for phrase in _INSTITUTION_PHRASES):
        return True
    return any(
        token.strip(_TOKEN_PUNCT).casefold() in _INSTITUTION_TOKENS for token in value.split()
    )


def _looks_like_person_name(text: str) -> bool:
    """Heuristic filter on spaCy MISC entities to promote them to PERSON.

    A person-name candidate must:
    - Be at least 4 characters long (filters out initials and most acronyms).
    - Span at least two whitespace-separated tokens (a bare ``"Prouvée"`` is
      ambiguous on its own; ``"Manon Prouvée"`` is the safe signal).
    - Have *every* token start with an uppercase letter — French proper nouns
      are systematically capitalised, generic MISC text (titles of works,
      events, common-noun phrases) usually isn't.

    Returns ``False`` for purely-numeric, accented-only or obviously-non-name
    spans. False positives are filtered downstream by ``_is_stopword``.
    """
    cleaned = text.strip()
    if len(cleaned) < 4:
        return False
    tokens = cleaned.split()
    if len(tokens) < 2:
        return False
    for tok in tokens:
        if not tok:
            return False
        first = tok[0]
        if not first.isalpha() or not first.isupper():
            return False
    # Title-cased document headings ("Billing Period", "Amount Due") are shaped
    # exactly like proper-noun bigrams — reject them when a token is generic
    # document vocabulary so they are never promoted to PERSON.
    if _generic_tokens(cleaned):
        return False
    # Article/preposition clusters ("De La", "Le Les") are never names.
    if _is_only_function_words(cleaned):
        return False
    # Company legal forms / business keywords ("Olinda SAS", "Béka Expertise
    # Audit") are organisations, not physical persons.
    if _contains_org_term(cleaned):
        return False
    return True


def _has_uppercase_runs(text: str, min_length: int = 3) -> bool:
    """Detect blocks of consecutive uppercase letters that may hide proper nouns."""
    run = 0
    for ch in text:
        if ch.isalpha() and ch.isupper():
            run += 1
            if run >= min_length:
                return True
        else:
            run = 0
    return False


def _normalize_case(text: str) -> str:
    """Title-case every ALL-CAPS word (≥ 2 letters) without changing string length."""
    out_chars: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isalpha():
            j = i
            while j < n and text[j].isalpha():
                j += 1
            word = text[i:j]
            if len(word) >= 2 and word.isupper():
                out_chars.append(word[0])
                out_chars.append(word[1:].lower())
            else:
                out_chars.append(word)
            i = j
        else:
            out_chars.append(text[i])
            i += 1
    return "".join(out_chars)
