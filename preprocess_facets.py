"""
preprocess_facets.py
====================
Loads the raw Facets Assignment CSV, normalises every entry, detects malformed /
header-like rows, classifies each facet into a semantic type, and produces a
fully-enriched `enriched_facets.csv` ready for downstream pipeline use.

Run:
    python preprocess_facets.py
Output:
    enriched_facets.csv   - enriched dataset
    Console               - audit summary
"""

import re
import sys
import csv
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INPUT_CSV  = Path("Facets Assignment.csv")
OUTPUT_CSV = Path("enriched_facets.csv")

STRIP_PREFIXES = [
    r"psychological construct\s*:\s*",
    r"character strength\s*:\s*",
    r"big five facet\s+\w+\s*[-]+\s*",
    r"big five facet\s*:\s*",
    r"emotional.intelligence measure\s*:\s*",
    r"social.cognition variable\s*:\s*",
    r"well.being component\s*:\s*",
    r"cognitive measure\s*:\s*",
    r"mindfulness facet\s*:\s*",
    r"value orientation\s*:\s*",
    r"defense.mechanism tendency\s*:\s*",
    r"hexaco personality inventory facets\s*:\s*",
    r"hexaco domain\s*:\s*",
    r"enneagram personality types\s*:\s*",
]

HEADER_PATTERNS = [
    r"^(facets?|name|category|type|description|parameters?)$",
    r"leadership styles? and behaviors?",
    r"numerical reasoning subcomponents?",
    r"behavioral tendencies and subcomponents?",
    r"adaptability and flexibility subcomponents?",
    r"listening skills subcomponents?",
    r"psychomotor ability subcomponents?",
    r"innovation and creativity components?",
    r"achievement motivation\s*:\s*$",
    r"affiliation motivation\s*:\s*$",
    r"leadership potential\s*:\s*$",
    r"moral and ethical parameters?",
    r"motivational drivers?",
    r"leadership styles?\s*:\s*$",
    r"time orientation end points?",
    r"additional common parameters?",
    r"work styles?\s*:\s*$",
    r"computer skills?\s*:\s*$",
    r"conscientiousness facets?\s*:\s*$",
    r"submission\s*:\s*$",
    r"avoiding\s*:\s*$",
    r"persistence\s*:\s*$",
    r"judging \(j\)\s*:\s*$",
    r"types of mindfulness techniques?",
    r"conscientiousness \(c\)\s*:\s*$",
    r"transactional leadership\s*:\s*$",
    r"democratic leadership\s*:\s*$",
    r"relationship building themes?\s*:\s*$",
    r"honestyhumi?lity\s*:\s*$",
    r"pure challenge\s*:\s*$",
    r"structure\s*:\s*$",
    r"leadership styles?:\s*$",
]

PERSONALITY_KEYWORDS = [
    "openness", "conscientiousness", "extraversion", "agreeableness",
    "neuroticism", "assertiveness", "impulsivity", "creativity", "curiosity",
    "diligence", "orderliness", "warmth", "enthusiasm", "cheerfulness",
    "dominance", "sociability", "trust", "sympathy", "modesty", "fairness",
    "self-discipline", "dutifulness", "achievement", "competence",
    "imagination", "intellect", "aesthetics", "emotionalism", "sensitiveness",
    "aloofness", "mysteriousness", "collectedness", "quirkiness", "vivacity",
    "blissfulness", "merriness", "joyfulness", "happiness", "contentment",
    "hopefulness", "optimism", "pessimism", "cynicism", "suspicion",
    "directness", "frankness", "outspokenness", "brevity", "talkativeness",
    "introversion", "withdrawnness", "shyness", "boldness", "dauntlessness",
    "bravery", "courageousness", "fearfulness", "hesitation", "determinedness",
    "perseverance", "doggedness", "ardency", "slothfulness", "hardworking",
    "dishonesty", "genuineness", "dignity", "decency", "holiness",
    "patriotism", "ethnocentrism", "liberalism", "conservatism",
    "rebelliousness", "conformity", "individuality", "independence",
    "servility", "submissiveness", "martyrdom", "self-effacement",
    "self-righteousness", "self-control", "selfcontrol", "self-esteem",
    "selfesteem", "self-directedness", "selfdirectedness",
    "narcissism", "psychoticism", "hypomania", "naivety", "acidity",
    "common-sense", "discontentment", "overprotectiveness",
    "cunningness", "immaturity", "coarseness", "cantankerousness",
    "brazenness", "impudence", "hatefulness", "harmfulness", "disagreeableness",
    "effeteness", "martyrdom", "drollness", "classiness", "cordiality",
    "genialness", "warmheartedness", "ardency", "exemplariness",
    "flawlessness", "pristineness", "peacefulness", "high-spiritedness",
    "sensationalism", "quirkiness", "aesthetic appreciation", "aestheticism",
    "multiculturalism", "genuine", "risktaking", "adventure-seeking",
    "compulsive", "passive-aggressive",
]

COGNITIVE_KEYWORDS = [
    "reasoning", "memory", "attention", "processing", "intelligence",
    "logical", "numerical", "spatial", "verbal", "abstract",
    "analytical", "critical", "synthesis", "comprehension", "learning",
    "decision", "problem solving", "innovation", "originality",
    "inattentiveness", "divided attention", "auditory", "sequential",
    "working memory", "iq", "executive", "operant", "acculturative",
    "analogies", "estimating", "mental arithmetic", "spelling",
    "alphabetical", "numeric filing", "sentence structure", "data analysis",
    "information retention", "rapid cognitive", "preferred epistemology",
    "cognitive", "understanding", "comprehension",
]

EMOTIONAL_KEYWORDS = [
    "affect", "emotion", "mood", "sadness", "anxiety",
    "depression", "stress", "burnout", "compassion fatigue", "empathy",
    "frustration", "irritability", "anger", "fear", "grief",
    "shame", "guilt", "pride", "boredom", "apathy",
    "discontentment", "desperation", "moroseness", "hysteria",
    "emotional boundaries", "emotional intelligence", "managing emotions",
    "controlling reactions", "stress recovery", "negative affect",
    "ego dissolution", "comfort with vulnerability", "general mood",
    "psychological safety", "self-compassion", "resilience",
    "wellbeing", "well-being", "engagement",
]

SOCIAL_KEYWORDS = [
    "leadership", "collaboration", "teamwork", "communication",
    "social", "interpersonal", "relationship", "community",
    "participation", "volunteering", "networking", "cooperation",
    "conflict", "negotiation", "delegation", "peer", "group",
    "cultural", "multiculturalism", "diversity", "inclusion",
    "mentoring", "feedback", "chivalrousness",
    "affiliation", "affinity", "sportsmanship", "patient care",
    "non-verbal", "eye contact", "trust in others", "civility",
    "cordiality", "genialness", "warmheartedness", "big-heartedness",
    "connectedness", "depth of emotional connections",
    "contribution to group", "encouraging participation",
    "faux pas", "mentalizing", "cognitive empathy",
    "social desirability", "social conformity", "social boldness",
    "social intelligence", "social interaction", "volunteer",
]

MEDICAL_MARKERS = [
    "fsh level", "parathyroid", "serotonin transporter", "basophil count",
    "chromatin-accessibility", "polygenic risk", "metabolic rate",
    "immune-response age", "sleep apnea", "sleep-disorder diagnosis",
    "chronic pain", "caffeine sensitivity gene", "drug-use history",
    "depression symptoms", "depression (dep)", "hypomania (ma)",
    "hysteria (hy)", "burnout symptoms", "sense-of-coherence score",
    "macronutrient ratio", "snacking behavior", "breakfast-skipping",
    "sleep-environment temperature", "wake-time consistency",
    "caffeine intake", "commute time", "time outdoors",
    "vision-check frequency", "attachment avoidance score",
    "attachment style", "depression: feelings",
]

EXTERNAL_BIO_MARKERS = [
    "passport-stamps", "eco-tourism", "pilgrimage participation",
    "dance-cardio sessions", "dance rehearsal hours",
    "music-lessons years", "choir participation years",
    "museum visits", "training-cycle length",
    "open-source contributions", "blog-subscriber count",
    "skill-endorsements count", "peer-to-peer lending",
    "gamified-finance", "cloud-backup frequency",
    "home-security-system", "public-transport km",
    "sustainable-transport usage", "robotics-interaction",
    "scripture memorization", "sufi retreat",
    "quran khatam", "quran surahs",
    "i ching hexagram", "kabbalah sephira", "sikh spiritual",
    "jewish spiritual", "hindu spiritual", "islamic practice",
    "buddhist practice", "bahagi", "new-age spiritual",
    "gnostic spiritual", "reiki sessions", "astrology",
    "aura-color", "discernment practice",
    "walking meditation", "mantra meditation",
    "channeling sessions", "dhikr", "zohar", "seerah",
    "bhagavad-gita", "vrata vows", "yoga discipline hours",
    "kirtan participation", "eightfold path",
    "satya adherence", "ideas generated",
    "feedback-giving frequency", "peer-collaboration hours",
    "soft-skill training hours", "graffiti appreciation",
    "kink-interest", "travel-companions diversity",
    "dance-style mastery", "subscription count",
    "pet-enrichment", "local-food sourcing",
    "digital-nomad months", "nationality",
    "physical-violence exposure", "childhood experiences",
    "volunteer work", "home-cooked", "eating habits",
    "religious coping", "sukkot lulav", "ridvan festival",
    "data-sharing consent",
]


def _match_any(text, patterns):
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def strip_prefix(raw):
    text = raw.strip()
    text = re.sub(r"^\d{2,4}\.\s*", "", text)
    for pat in STRIP_PREFIXES:
        text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()
    text = text.rstrip(":;.,").strip()
    return text


def fix_casing(name):
    if not name:
        return name
    if name.isupper() and len(name) > 3:
        return name.title()
    return name[0].upper() + name[1:]


def normalise(raw):
    cleaned = strip_prefix(raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = fix_casing(cleaned)
    return cleaned


def is_header(raw):
    raw_lc = raw.strip().lower()
    if _match_any(raw_lc, HEADER_PATTERNS):
        return True
    stripped = strip_prefix(raw)
    if stripped.endswith(":") or stripped == "":
        return True
    return False


def classify(clean_name, raw):
    cn = clean_name.lower()
    rw = raw.lower()

    med_pats = [m.lower() for m in MEDICAL_MARKERS]
    ext_pats = [m.lower() for m in EXTERNAL_BIO_MARKERS]
    per_pats = [k.lower() for k in PERSONALITY_KEYWORDS]
    cog_pats = [k.lower() for k in COGNITIVE_KEYWORDS]
    emo_pats = [k.lower() for k in EMOTIONAL_KEYWORDS]
    soc_pats = [k.lower() for k in SOCIAL_KEYWORDS]

    if _match_any(cn, med_pats) or _match_any(rw, med_pats):
        return "medical_clinical"
    if _match_any(cn, ext_pats) or _match_any(rw, ext_pats):
        return "external_biographical"
    if _match_any(cn, per_pats):
        return "personality_trait"
    if _match_any(cn, cog_pats):
        return "cognitive_style"
    if _match_any(cn, emo_pats):
        return "emotional_state"
    if _match_any(cn, soc_pats):
        return "social_behavior"
    return "personality_trait"


def is_observable(facet_type):
    return facet_type not in ("medical_clinical", "external_biographical")


def build_scoring_definition(facet_type, clean_name):
    n = clean_name.lower()
    tmpl = {
        "personality_trait": (
            "1=Strong absence of {n}; 2=Below-average {n}; "
            "3=Moderate {n}; 4=Above-average {n}; 5=Strongly demonstrates {n}"
        ),
        "cognitive_style": (
            "1=Markedly deficient in {n}; 2=Below average {n}; "
            "3=Average {n}; 4=Above average {n}; 5=Exceptional {n}"
        ),
        "emotional_state": (
            "1=No evidence of {n}; 2=Minimal {n}; "
            "3=Moderate {n}; 4=Elevated {n}; 5=Intense/pervasive {n}"
        ),
        "social_behavior": (
            "1=Avoids {n} entirely; 2=Rarely exhibits {n}; "
            "3=Sometimes exhibits {n}; 4=Frequently exhibits {n}; "
            "5=Consistently demonstrates {n}"
        ),
        "medical_clinical": "Not scored from conversation - requires clinical assessment.",
        "external_biographical": "Not scored from conversation - requires external records.",
    }.get(facet_type, "1=Absent; 2=Low; 3=Moderate; 4=High; 5=Very High")
    return tmpl.replace("{n}", n)


SENSITIVITY_MAP = {
    "personality_trait":    "low",
    "cognitive_style":      "low",
    "emotional_state":      "medium",
    "social_behavior":      "low",
    "medical_clinical":     "high",
    "external_biographical":"medium",
}

def get_abstention_reason(facet_type):
    if facet_type == "medical_clinical":
        return (
            "Requires clinical measurement, lab result, or formal diagnosis; "
            "cannot be inferred from conversation text alone."
        )
    if facet_type == "external_biographical":
        return (
            "Requires external biographical records, counts, or observational data; "
            "not derivable from conversation evidence."
        )
    return ""


def process_csv(input_path):
    records = []
    audit = {
        "total_rows": 0,
        "empty": 0,
        "header_like": 0,
        "duplicate": 0,
        "valid": 0,
        "type_counts": {},
        "non_observable": 0,
    }
    seen = set()

    with input_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row.get("Facets", "").strip()
            audit["total_rows"] += 1
            if not raw:
                audit["empty"] += 1
                continue

            malformed = False
            mal_reason = ""

            if is_header(raw):
                malformed = True
                mal_reason = "header_or_section_divider"
                audit["header_like"] += 1
            else:
                norm = normalise(raw)
                key = norm.lower()
                if key in seen:
                    malformed = True
                    mal_reason = "duplicate"
                    audit["duplicate"] += 1
                else:
                    seen.add(key)

            norm = normalise(raw)
            ftype = classify(norm, raw)
            observable = is_observable(ftype)
            sens = SENSITIVITY_MAP[ftype]
            score_def = build_scoring_definition(ftype, norm)
            abst = get_abstention_reason(ftype)

            records.append({
                "raw_facet": raw,
                "normalised_facet": norm,
                "is_malformed": malformed,
                "malformed_reason": mal_reason,
                "facet_type": ftype,
                "conversation_observable": observable,
                "sensitivity": sens,
                "scoring_definition": score_def,
                "abstention_reason": abst,
            })

            if not malformed:
                audit["valid"] += 1
                audit["type_counts"][ftype] = audit["type_counts"].get(ftype, 0) + 1
                if not observable:
                    audit["non_observable"] += 1

    return records, audit


def write_enriched(records, output_path):
    fieldnames = [
        "raw_facet", "normalised_facet", "is_malformed", "malformed_reason",
        "facet_type", "conversation_observable", "sensitivity",
        "scoring_definition", "abstention_reason",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def print_audit(records, audit):
    SEP = "=" * 60
    print(SEP)
    print("  FACET PREPROCESSING - AUDIT REPORT")
    print(SEP)
    print(f"  Total rows read      : {audit['total_rows']}")
    print(f"  Empty rows skipped   : {audit['empty']}")
    print(f"  Header/section rows  : {audit['header_like']}")
    print(f"  Duplicate entries    : {audit['duplicate']}")
    print(f"  Valid facets         : {audit['valid']}")
    print()
    print("  Type breakdown (valid only):")
    for t, c in sorted(audit["type_counts"].items(), key=lambda x: -x[1]):
        tag = " [NOT OBSERVABLE]" if t in ("medical_clinical", "external_biographical") else ""
        print(f"    {t:<28} : {c:>3}{tag}")
    print()
    print(f"  Non-observable facets: {audit['non_observable']}")
    print()
    malformed = [r for r in records if r["is_malformed"]]
    print(f"  Malformed/header rows ({len(malformed)}):")
    for r in malformed:
        print(f"    [{r['malformed_reason']:<30}] {r['raw_facet'][:70]}")
    print(SEP)


if __name__ == "__main__":
    if not INPUT_CSV.exists():
        print(f"ERROR: Input file not found: {INPUT_CSV}", file=sys.stderr)
        sys.exit(1)
    print(f"Loading: {INPUT_CSV}")
    records, audit = process_csv(INPUT_CSV)
    write_enriched(records, OUTPUT_CSV)
    print(f"Written: {OUTPUT_CSV}  ({len(records)} rows)\n")
    print_audit(records, audit)
