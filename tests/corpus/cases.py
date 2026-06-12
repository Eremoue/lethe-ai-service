"""Golden corpus: synthetic French business documents with annotated expectations.

Every incident found on a real document should land here as a synthetic
reproduction (never the real document — no PII in the repository). Each case
states, per redaction scope:

- ``expect`` — (category, exact text) pairs the deterministic layer (regex_fr
  + fusion) MUST detect. Recall floor: a missing pair fails the build.
- ``forbid`` — substrings that must NEVER appear in any redacted span under
  that scope. Precision floor: over-redaction fails the build.

NER expectations (spaCy/Presidio) live in ``ner_expect``/``ner_forbid`` and
are only asserted when the model is installed (skipped in CI).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lethe_ai.pipeline.detectors.regex_fr import luhn_valid

# --- Deterministic sample identifiers (validated, intentionally fake) -----------------


def _valid_siren(prefix8: str) -> str:
    """Complete an 8-digit prefix with the Luhn check digit."""
    for check in "0123456789":
        if luhn_valid(prefix8 + check):
            return prefix8 + check
    raise AssertionError("unreachable: one digit always satisfies Luhn")


def _tva_fr(siren: str) -> str:
    key = (12 + 3 * (int(siren) % 97)) % 97
    return f"FR{key:02d}{siren}"


def _nir(body13: str) -> str:
    key = 97 - (int(body13) % 97)
    return f"{body13}{key:02d}"


SIREN_SELLER = _valid_siren("48808771")  # AUVRAY-style seller
SIREN_CLIENT = _valid_siren("53201234")
TVA_SELLER = _tva_fr(SIREN_SELLER)
NIR_EMPLOYEE = _nir("1850375123456")
IBAN_SELLER = "FR76 3000 4000 0312 3456 7890 143"  # mod-97 valid (test fixture canon)


@dataclass(frozen=True)
class CorpusCase:
    name: str
    text: str
    # Scope "persons" (DEFAULT_ENABLED_CATEGORIES) — deterministic layer.
    persons_expect: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    persons_forbid: frozenset[str] = field(default_factory=frozenset)
    # Scope "companies" (persons + company/siren/siret) — deterministic layer.
    companies_expect: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    companies_forbid: frozenset[str] = field(default_factory=frozenset)
    # NER-dependent expectations (asserted only when fr_core_news_lg is there).
    ner_companies_expect: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    ner_companies_forbid: frozenset[str] = field(default_factory=frozenset)


CASES: tuple[CorpusCase, ...] = (
    CorpusCase(
        name="facture",
        text=(
            f"FACTURE N° 2026-042\n"
            # "Facture" glued before the name: the lead-strip must drop it,
            # otherwise the generic-token stop-list rejects the whole span.
            f"Facture AUVRAY SAS — 225 allée du Lyonnais, 26300 Bourg de Péage\n"
            f"SIREN : {SIREN_SELLER} — TVA : {TVA_SELLER}\n"
            f"Contact : compta@auvray.example — 04 75 71 04 98\n"
            f"Règlement sur le compte {IBAN_SELLER}\n"
            f"Client : Camille Moreau, 15 rue Thiers, 94370 Sucy-en-Brie\n"
            f"Total HT : 1 250,00 EUR — TVA 20% — Total TTC : 1 500,00 EUR\n"
        ),
        persons_expect=frozenset(
            {
                ("private_email", "compta@auvray.example"),
                ("private_phone", "04 75 71 04 98"),
                ("iban", IBAN_SELLER),
                ("private_address", "15 rue Thiers"),
                # City-adjacent postcode (the PCG-account collision case is
                # pinned in bilan_comptable + unit tests).
                ("postal_code", "26300"),
            }
        ),
        # Under the default scope, company material stays readable.
        persons_forbid=frozenset({"AUVRAY", SIREN_SELLER, TVA_SELLER}),
        companies_expect=frozenset(
            {
                ("company", "AUVRAY SAS"),
                ("company", "AUVRAY"),
                ("siren", SIREN_SELLER),
                ("siren", TVA_SELLER),
            }
        ),
        companies_forbid=frozenset({"FACTURE", "Total HT", "Total TTC"}),
    ),
    CorpusCase(
        name="bulletin_de_paie",
        text=(
            f"BULLETIN DE PAIE — période mai 2026\n"
            f"Employeur : SARL DUPONT FRERES, SIREN {SIREN_CLIENT}\n"
            f"Salarié : Marc Lefèvre — NIR {NIR_EMPLOYEE}\n"
            f"Emploi : technicien — Salaire net : 2 134,56 EUR\n"
        ),
        persons_expect=frozenset({("nir", NIR_EMPLOYEE)}),
        persons_forbid=frozenset({"DUPONT FRERES", SIREN_CLIENT, "Salaire net"}),
        companies_expect=frozenset(
            {
                ("company", "SARL DUPONT FRERES"),
                ("company", "DUPONT FRERES"),
                ("siren", SIREN_CLIENT),
            }
        ),
        companies_forbid=frozenset({"BULLETIN DE PAIE", "Salaire net", "technicien"}),
    ),
    CorpusCase(
        name="decision_justice",
        text=(
            "Tribunal de commerce de Lyon — jugement du 12/05/2026\n"
            "Entre : SCI Les Tilleuls, demanderesse,\n"
            "Et : Monsieur Paul Verdier, défendeur,\n"
            "La cour d'appel sera saisie en cas de recours.\n"
        ),
        persons_expect=frozenset({("private_date", "12/05/2026")}),
        persons_forbid=frozenset({"Les Tilleuls", "Tribunal"}),
        companies_expect=frozenset({("company", "SCI Les Tilleuls"), ("company", "Les Tilleuls")}),
        # Institutions must survive even under the companies scope.
        companies_forbid=frozenset({"Tribunal de commerce", "cour d'appel", "jugement"}),
        ner_companies_forbid=frozenset({"Tribunal de commerce", "cour d'appel"}),
    ),
    CorpusCase(
        name="extrait_kbis",
        text=(
            f"Dénomination : Klairvue Technologies SASU\n"
            f"Immatriculation : RCS Romans {SIREN_SELLER}\n"
            f"Capital social : 10 000,00 EUR\n"
            f"Président : Madame Anne Castel\n"
        ),
        persons_forbid=frozenset({"Klairvue", SIREN_SELLER}),
        companies_expect=frozenset(
            {
                ("company", "Klairvue Technologies SASU"),
                ("company", "Klairvue Technologies"),
                ("siren", SIREN_SELLER),
            }
        ),
        companies_forbid=frozenset({"Capital social", "Dénomination", "Immatriculation"}),
    ),
    CorpusCase(
        name="contrat",
        text=(
            "CONTRAT DE PRESTATION\n"
            "Entre la société Olinda SAS, ci-après le Prestataire,\n"
            "et la SARL Bois et Charpentes, ci-après le Client,\n"
            "il est convenu ce qui suit. Signé le 03/02/2026.\n"
        ),
        persons_expect=frozenset({("private_date", "03/02/2026")}),
        persons_forbid=frozenset({"Olinda", "Bois et Charpentes"}),
        companies_expect=frozenset(
            {
                ("company", "Olinda SAS"),
                ("company", "Olinda"),
                ("company", "SARL Bois et Charpentes"),
                ("company", "Bois et Charpentes"),
            }
        ),
        companies_forbid=frozenset({"CONTRAT DE PRESTATION", "Prestataire", "Client"}),
    ),
    CorpusCase(
        # Regression: certificate FNUCI (2026-06-10) — "Marque :"/"Modèle :"
        # labels and product names must stay readable in every scope.
        name="certificat_produit",
        text=(
            "CERTIFICAT D'IDENTIFICATION\n"
            "Marque : LAPIERRE\n"
            "Modèle : CROSSHILL 3.0 - VERT\n"
            "ID du cycle : AV577EE6AH\n"
            "Propriétaire : Camille Moreau, camille@example.fr\n"
        ),
        persons_expect=frozenset({("private_email", "camille@example.fr")}),
        persons_forbid=frozenset({"Modèle", "Marque", "CROSSHILL"}),
        companies_forbid=frozenset({"Modèle", "Marque", "CROSSHILL", "CERTIFICAT"}),
    ),
    CorpusCase(
        # Regression (review 2026-06-11): in all-caps French prose, "SA" is the
        # possessive, not the legal form — it must NOT anchor a company span.
        name="attestation_allcaps",
        text=(
            "ATTESTATION RELATIVE À SA SITUATION CONTRACTUELLE\n"
            "LE SALARIÉ CONSERVE SA COUVERTURE SANTÉ.\n"
            "Employeur : MERIDIO SAS, conformément à sa politique interne.\n"
        ),
        persons_forbid=frozenset({"RELATIVE", "CONSERVE", "SITUATION", "COUVERTURE"}),
        companies_expect=frozenset({("company", "MERIDIO SAS"), ("company", "MERIDIO")}),
        companies_forbid=frozenset(
            {"RELATIVE", "CONSERVE", "SITUATION", "COUVERTURE", "ATTESTATION"}
        ),
    ),
    CorpusCase(
        # Regression (bilan comptable réel, 2026-06-11): dotted SIREN,
        # civility-anchored names (foreign surname, comma-separated middle
        # names), and accounting headings that must stay readable.
        name="bilan_comptable",
        text=(
            f"ATTESTATION DE CONFORMITÉ DES DOCUMENTS COMPTABLES ET POUVOIR\n"
            f"SIREN : {SIREN_SELLER[0:3]}.{SIREN_SELLER[3:6]}.{SIREN_SELLER[6:9]}\n"
            f"Je soussigné Monsieur Aylin DEMIR, agissant pour la société.\n"
            f"Monsieur Antoine, Jean, Marc DUVAL, Président de la Société.\n"
            f"QUATRIÈME DÉCISION : le résultat est affecté en réserve légale.\n"
            f"CERTIFIÉ SINCÈRE — voir Annexe et registre des décisions.\n"
            f"Immobilisations corporelles : 183 730\n"
        ),
        persons_expect=frozenset(
            {
                ("private_person", "Aylin DEMIR"),
                ("private_person", "Antoine, Jean, Marc DUVAL"),
            }
        ),
        persons_forbid=frozenset(
            {
                "ATTESTATION DE CONFORMITÉ",
                "CERTIFIÉ SINCÈRE",
                "Annexe",
                "registre",
                "QUATRIÈME DÉCISION",
                "Président de la Société",
                "Immobilisations corporelles",
            }
        ),
        companies_expect=frozenset(
            {("siren", f"{SIREN_SELLER[0:3]}.{SIREN_SELLER[3:6]}.{SIREN_SELLER[6:9]}")}
        ),
        companies_forbid=frozenset(
            {
                "ATTESTATION DE CONFORMITÉ",
                "CERTIFIÉ SINCÈRE",
                "QUATRIÈME DÉCISION",
                "Président de la Société",
                "réserve légale",
            }
        ),
        ner_companies_forbid=frozenset(
            {"CERTIFIÉ SINCÈRE", "QUATRIÈME DÉCISION", "Président de la Société", "Annexe"}
        ),
    ),
    CorpusCase(
        name="courrier_urssaf",
        text=(
            "URSSAF Rhône-Alpes\n"
            "Objet : appel de cotisations du 2e trimestre\n"
            "Destinataire : Cabinet Durand Expertise SARL\n"
            "Madame Sophie Marchand, gestionnaire de votre dossier,\n"
            "vous prie de régulariser avant le 30/06/2026.\n"
        ),
        persons_expect=frozenset({("private_date", "30/06/2026")}),
        persons_forbid=frozenset({"URSSAF", "Durand"}),
        companies_expect=frozenset(
            {
                ("company", "Cabinet Durand Expertise SARL"),
                ("company", "Cabinet Durand Expertise"),
            }
        ),
        companies_forbid=frozenset({"URSSAF", "cotisations"}),
        ner_companies_forbid=frozenset({"URSSAF"}),
    ),
)
