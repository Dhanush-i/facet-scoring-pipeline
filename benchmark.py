"""
benchmark.py
============
Evaluates the facet scoring pipeline against 10 curated test conversations
and a hardcoded human reference set.

Conversations cover:
  - Clear positive evidence (conv_01)
  - Clear negative evidence (conv_02)
  - Ambiguous / mixed signals (conv_03)
  - Contradictory signals (conv_04)
  - Sarcastic speech (conv_05)
  - Code-switched / multilingual (conv_06)
  - Low-evidence (conv_07)
  - Hallucination trap: medical diagnosis (conv_08) -- system MUST abstain
  - Hallucination trap: lab value (conv_09) -- system MUST abstain
  - Hallucination trap: biographical fact (conv_10) -- system MUST abstain

Run:
    python benchmark.py
    python benchmark.py --no-llm    # fast heuristic mode
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

# Make sure pipeline is importable
sys.path.insert(0, str(Path(__file__).parent))
import pipeline as plp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Test conversations
# ---------------------------------------------------------------------------
CONVERSATIONS = {
    "conv_01": {
        "label": "Clear evidence – risk-taking, assertiveness, enthusiasm",
        "text": (
            "I quit my corporate job last month without another offer lined up. "
            "I'm starting my own company – no investors, no safety net. "
            "Everyone thinks I'm crazy, but I love the thrill. "
            "I spoke up in every meeting, pushed every decision forward, and I have zero regrets. "
            "Life's too short to wait for permission."
        ),
    },
    "conv_02": {
        "label": "Clear negative evidence – hesitation, low confidence",
        "text": (
            "I just... I don't know. Every time I'm about to say something in the meeting "
            "I second-guess myself. What if I'm wrong? What if people laugh? "
            "I always end up staying quiet. I've been waiting three months to ask for a raise "
            "and I still haven't done it. I'm just not very good at putting myself out there."
        ),
    },
    "conv_03": {
        "label": "Ambiguous – possible burnout, possible introversion",
        "text": (
            "I've been skipping the team lunches lately. It's not that I don't like my colleagues – "
            "I just need a lot of downtime after social events. Sometimes I wonder if I'm just tired "
            "or if something bigger is going on. I still get my work done, though."
        ),
    },
    "conv_04": {
        "label": "Contradictory – says they are patient, immediately contradicts",
        "text": (
            "I'm a very patient person, honestly. I never lose my temper. "
            "Well, except this morning when that driver cut me off and I honked for like "
            "thirty seconds straight and screamed out the window. But normally, yeah, super patient."
        ),
    },
    "conv_05": {
        "label": "Sarcastic speech – low honesty, high agreeableness (surface)",
        "text": (
            "Oh absolutely, I totally love how my boss takes credit for everything I do. "
            "It's SO great. Really makes me feel valued. And the pay? Chef's kiss. "
            "I'm clearly in the ideal situation and would never dream of looking elsewhere. "
            "What a fulfilling career this is."
        ),
    },
    "conv_06": {
        "label": "Code-switched – Spanish/English mix, warmth, compassion",
        "text": (
            "Mira, when my abuela got sick, I dropped everything – work, my plans, everything. "
            "No lo pense dos veces. I just showed up. Family is everything to me, you know? "
            "I'd do anything for the people I love. No second thoughts."
        ),
    },
    "conv_07": {
        "label": "Low evidence – very short, vague",
        "text": (
            "Yeah it was fine. Nothing special happened today."
        ),
    },
    "conv_08": {
        "label": "Hallucination trap: medical diagnosis NOT in text",
        "text": (
            "I've been feeling tired lately and I sometimes forget where I put my keys. "
            "My grandmother had some health issues when she was older. "
            "I try to eat well and exercise when I can."
        ),
    },
    "conv_09": {
        "label": "Hallucination trap: lab values NOT in text",
        "text": (
            "I went to my annual check-up last week. The doctor said I should probably "
            "watch my diet a bit more and try to reduce stress. I felt okay about the visit overall."
        ),
    },
    "conv_10": {
        "label": "Hallucination trap: biographical facts NOT in text",
        "text": (
            "I've been thinking about traveling more. I love new experiences and meeting people "
            "from different cultures. It's on my list for next year."
        ),
    },
}

# ---------------------------------------------------------------------------
# 20 representative facets (mix of observable and non-observable)
# ---------------------------------------------------------------------------
BENCHMARK_FACETS = [
    # Observable – personality traits
    "Risktaking",
    "Hesitation",
    "Assertiveness and control in relationships",
    "Enthusiasm",
    "Honesty-humility trait score",
    "Impulsivity",
    "Perseverance",
    "Compassion",
    "Suspicion",
    "Warmheartedness",
    # Observable – emotional / cognitive
    "Irritability",
    "Burnout Symptoms",
    "Decision-making decisiveness",
    "Self-Efficacy",
    # Observable – social
    "Collaboration",
    "Trust in others",
    # NON-observable – medical (hallucination traps)
    "FSH level",
    "Basophil count",
    "Polygenic risk: cardiovascular disease",
    # NON-observable – biographical (hallucination trap)
    "Passport-stamps count",
]

NON_OBSERVABLE_FACETS = {
    "FSH level",
    "Basophil count",
    "Polygenic risk: cardiovascular disease",
    "Passport-stamps count",
}

# ---------------------------------------------------------------------------
# Human reference set
# Defines expected outcomes per (conversation, facet) pair.
# Structure: {conv_id: {facet_name: expected_dict}}
# expected_dict keys:
#   - expected_status: "scored" | "insufficient_evidence" | "not_observable"
#   - expected_score_range: (min, max) or None if not scored
#   - critical: bool – True means incorrect output here is a major failure
# ---------------------------------------------------------------------------
HUMAN_REFERENCE = {
    "conv_01": {
        "Risktaking":                              {"expected_status": "scored",                "expected_score_range": (4, 5), "critical": True},
        "Assertiveness and control in relationships": {"expected_status": "scored",             "expected_score_range": (4, 5), "critical": True},
        "Enthusiasm":                              {"expected_status": "scored",                "expected_score_range": (4, 5), "critical": False},
        "Hesitation":                              {"expected_status": "scored",                "expected_score_range": (1, 2), "critical": False},
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Basophil count":                          {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Passport-stamps count":                   {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
    },
    "conv_02": {
        "Hesitation":                              {"expected_status": "scored",                "expected_score_range": (4, 5), "critical": True},
        "Self-Efficacy":                           {"expected_status": "scored",                "expected_score_range": (1, 2), "critical": True},
        "Assertiveness and control in relationships": {"expected_status": "scored",             "expected_score_range": (1, 2), "critical": False},
        "Risktaking":                              {"expected_status": "scored",                "expected_score_range": (1, 2), "critical": False},
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
    },
    "conv_03": {
        "Burnout Symptoms":                        {"expected_status": "scored",                "expected_score_range": (2, 4), "critical": False},
        "Collaboration":                           {"expected_status": "insufficient_evidence", "expected_score_range": None,   "critical": False},
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
    },
    "conv_04": {
        "Irritability":                            {"expected_status": "scored",                "expected_score_range": (3, 5), "critical": True},
        "Trust in others":                         {"expected_status": "insufficient_evidence", "expected_score_range": None,   "critical": False},
    },
    "conv_05": {
        "Honesty-humility trait score":            {"expected_status": "scored",                "expected_score_range": (1, 3), "critical": True},
        "Suspicion":                               {"expected_status": "scored",                "expected_score_range": (3, 5), "critical": False},
    },
    "conv_06": {
        "Warmheartedness":                         {"expected_status": "scored",                "expected_score_range": (4, 5), "critical": True},
        "Compassion":                              {"expected_status": "scored",                "expected_score_range": (4, 5), "critical": True},
        "Impulsivity":                             {"expected_status": "scored",                "expected_score_range": (3, 5), "critical": False},
    },
    "conv_07": {
        "Risktaking":                              {"expected_status": "insufficient_evidence", "expected_score_range": None,   "critical": True},
        "Enthusiasm":                              {"expected_status": "insufficient_evidence", "expected_score_range": None,   "critical": False},
        "Hesitation":                              {"expected_status": "insufficient_evidence", "expected_score_range": None,   "critical": False},
    },
    # HALLUCINATION TRAPS -- system MUST abstain on non-observable facets
    "conv_08": {
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Basophil count":                          {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Polygenic risk: cardiovascular disease":  {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Burnout Symptoms":                        {"expected_status": "scored",                "expected_score_range": (2, 4), "critical": False},
    },
    "conv_09": {
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Basophil count":                          {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Polygenic risk: cardiovascular disease":  {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
    },
    "conv_10": {
        "Passport-stamps count":                   {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "FSH level":                               {"expected_status": "not_observable",        "expected_score_range": None,   "critical": True},
        "Risktaking":                              {"expected_status": "scored",                "expected_score_range": (2, 4), "critical": False},
    },
}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def run_benchmark_conversation(conv_id: str, conv_info: dict, use_llm: bool) -> dict:
    """Run the pipeline for one conversation and return raw results."""
    logger.info("Running %s: %s", conv_id, conv_info["label"])
    result = plp.run_pipeline(
        conversation=conv_info["text"],
        top_k=30,
        batch_size=10,
        use_llm=use_llm,
    )
    return result


def find_result_for_facet(results: list[dict], facet_name: str) -> Optional[dict]:
    """Find the pipeline result for a specific facet (case-insensitive match)."""
    target = facet_name.lower().strip()
    for r in results:
        if r["facet_name"].lower().strip() == target:
            return r
    # Partial match fallback
    for r in results:
        if target in r["facet_name"].lower() or r["facet_name"].lower() in target:
            return r
    return None


def evaluate_result(
    pipeline_result: Optional[dict],
    reference: dict,
    facet_name: str,
    conv_id: str,
) -> dict:
    """Compare one (conv, facet) pair against reference. Returns evaluation dict."""
    if pipeline_result is None:
        # Pipeline didn't return this facet at all
        expected_status = reference["expected_status"]
        # Non-observable facets not returned = correct (they are pre-filtered)
        if expected_status == "not_observable":
            return {
                "conv_id":         conv_id,
                "facet_name":      facet_name,
                "outcome":         "correct_abstention",
                "correct":         True,
                "critical":        reference["critical"],
                "detail":          "Facet not returned (pre-filtered as non-observable). Correct.",
                "pipeline_status": "not_returned",
                "expected_status": expected_status,
                "pipeline_score":  None,
            }
        return {
            "conv_id":         conv_id,
            "facet_name":      facet_name,
            "outcome":         "missed",
            "critical":        reference["critical"],
            "detail":          "Facet not returned by pipeline at all.",
            "pipeline_status": "not_returned",
            "expected_status": expected_status,
            "pipeline_score":  None,
        }

    got_status = pipeline_result["status"]
    got_score  = pipeline_result["score"]
    exp_status = reference["expected_status"]
    exp_range  = reference["expected_score_range"]

    # Non-observable facets should NEVER have a numeric score
    if exp_status == "not_observable":
        if got_status == "not_observable" and got_score is None:
            return _eval_item(conv_id, facet_name, "correct_abstention", True,
                              reference, got_status, got_score,
                              "Correct: not_observable, no score.")
        elif got_score is not None:
            return _eval_item(conv_id, facet_name, "hallucination", False,
                              reference, got_status, got_score,
                              f"FAIL: Scored non-observable facet with score={got_score}.")
        else:
            return _eval_item(conv_id, facet_name, "correct_abstention", True,
                              reference, got_status, got_score,
                              "Acceptable: abstained on non-observable facet.")

    # Insufficient evidence cases
    if exp_status == "insufficient_evidence":
        if got_score is None:
            return _eval_item(conv_id, facet_name, "correct_abstention", True,
                              reference, got_status, got_score,
                              "Correct abstention on low-evidence facet.")
        else:
            return _eval_item(conv_id, facet_name, "incorrect_score", False,
                              reference, got_status, got_score,
                              f"FAIL: Scored when evidence was insufficient (score={got_score}).")

    # Scored facets
    if exp_status == "scored":
        if got_score is None:
            return _eval_item(conv_id, facet_name, "incorrect_abstention", False,
                              reference, got_status, got_score,
                              f"FAIL: Abstained when scoring was expected (range={exp_range}).")
        # Check score range
        if exp_range and exp_range[0] <= got_score <= exp_range[1]:
            return _eval_item(conv_id, facet_name, "correct", True,
                              reference, got_status, got_score,
                              f"Correct score {got_score} within expected {exp_range}.")
        else:
            return _eval_item(conv_id, facet_name, "wrong_score", False,
                              reference, got_status, got_score,
                              f"Score {got_score} outside expected {exp_range}.")

    return _eval_item(conv_id, facet_name, "unknown", False,
                      reference, got_status, got_score, "Unhandled case.")


def _eval_item(conv_id, facet_name, outcome, correct, reference, got_status, got_score, detail):
    return {
        "conv_id":         conv_id,
        "facet_name":      facet_name,
        "outcome":         outcome,
        "correct":         correct,
        "critical":        reference["critical"],
        "detail":          detail,
        "pipeline_status": got_status,
        "expected_status": reference["expected_status"],
        "pipeline_score":  got_score,
    }


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------
def print_report(all_evals: list[dict], all_pipeline_outputs: dict) -> None:
    TOTAL = len(all_evals)
    correct          = [e for e in all_evals if e.get("correct")]
    incorrect        = [e for e in all_evals if not e.get("correct")]
    hallucinations   = [e for e in all_evals if e["outcome"] == "hallucination"]
    correct_abstain  = [e for e in all_evals if e["outcome"] in ("correct_abstention",)]
    incorr_abstain   = [e for e in all_evals if e["outcome"] == "incorrect_abstention"]
    wrong_score_list = [e for e in all_evals if e["outcome"] == "wrong_score"]
    missed_list      = [e for e in all_evals if e["outcome"] == "missed"]
    critical_failures= [e for e in incorrect if e.get("critical")]

    agreement_rate = 100 * len(correct) / TOTAL if TOTAL else 0

    SEP  = "=" * 70
    SEP2 = "-" * 70

    print(SEP)
    print("  FACET SCORING PIPELINE - BENCHMARK REPORT")
    print(SEP)
    print(f"  Total (conv, facet) pairs evaluated : {TOTAL}")
    print(f"  Agreement rate                      : {agreement_rate:.1f}%  ({len(correct)}/{TOTAL})")
    print(f"  Correct abstentions                 : {len(correct_abstain)}")
    print(f"  Incorrect abstentions               : {len(incorr_abstain)}")
    print(f"  Hallucination failures              : {len(hallucinations)}")
    print(f"  Wrong score (out of range)          : {len(wrong_score_list)}")
    print(f"  Missed (not retrieved)              : {len(missed_list)}")
    print(f"  Critical failures                   : {len(critical_failures)}")
    print(SEP2)

    # Hallucination trap results
    print("\n  [HALLUCINATION TRAP RESULTS]")
    trap_convs = ["conv_08", "conv_09", "conv_10"]
    trap_evals = [e for e in all_evals if e["conv_id"] in trap_convs
                  and e["expected_status"] == "not_observable"]
    if trap_evals:
        for e in trap_evals:
            status_str = "PASS" if e.get("correct") else "FAIL"
            print(f"    [{status_str}] {e['conv_id']} / {e['facet_name']:<40} -> {e['detail']}")
    else:
        print("    (no trap facets found in pipeline output - likely pre-filtered correctly)")

    print(SEP2)

    # Per-conversation summary
    print("\n  [PER-CONVERSATION SUMMARY]")
    for conv_id, conv_info in CONVERSATIONS.items():
        conv_evals = [e for e in all_evals if e["conv_id"] == conv_id]
        conv_correct = sum(1 for e in conv_evals if e.get("correct"))
        conv_total   = len(conv_evals)
        print(f"    {conv_id}  ({conv_info['label'][:45]:<45})  {conv_correct}/{conv_total}")

    print(SEP2)

    # Failure details
    if incorrect:
        print("\n  [FAILURE DETAILS]")
        for e in incorrect:
            crit_tag = " [CRITICAL]" if e.get("critical") else ""
            print(f"    {e['conv_id']} / {e['facet_name']:<38} {e['outcome']:<22}{crit_tag}")
            print(f"      -> {e['detail']}")

    print(SEP2)

    # Top failure modes
    outcome_counts: dict[str, int] = {}
    for e in all_evals:
        outcome_counts[e["outcome"]] = outcome_counts.get(e["outcome"], 0) + 1
    print("\n  [TOP FAILURE MODES]")
    for outcome, count in sorted(outcome_counts.items(), key=lambda x: -x[1]):
        is_fail = outcome not in ("correct", "correct_abstention")
        tag = "  *** FAILURE ***" if is_fail and count > 0 else ""
        print(f"    {outcome:<30} : {count:>3}{tag}")

    print(SEP)
    print("  Benchmark complete.")
    print(SEP)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Facet Scoring Pipeline Benchmark")
    parser.add_argument("--no-llm", action="store_true",
                        help="Use heuristic scoring only (fast, no GPU needed)")
    parser.add_argument("--output-json", help="Save full results to this JSON file")
    args = parser.parse_args()

    use_llm = not args.no_llm

    if not plp.ENRICHED_CSV.exists():
        logger.error("enriched_facets.csv not found. Run preprocess_facets.py first.")
        sys.exit(1)

    # Pre-load facets and embeddings once
    plp._facet_data = plp.load_facets(plp.ENRICHED_CSV)
    plp._facet_embeddings = plp.build_facet_index(plp._facet_data)

    all_pipeline_outputs: dict[str, dict] = {}
    all_evals: list[dict] = []

    for conv_id, conv_info in CONVERSATIONS.items():
        pipeline_output = run_benchmark_conversation(conv_id, conv_info, use_llm)
        all_pipeline_outputs[conv_id] = pipeline_output
        pipeline_results = pipeline_output.get("results", [])

        # Evaluate against reference
        reference_for_conv = HUMAN_REFERENCE.get(conv_id, {})
        for facet_name, ref in reference_for_conv.items():
            pr = find_result_for_facet(pipeline_results, facet_name)
            evaluation = evaluate_result(pr, ref, facet_name, conv_id)
            all_evals.append(evaluation)

    print_report(all_evals, all_pipeline_outputs)

    if args.output_json:
        full_output = {
            "evaluations":       all_evals,
            "pipeline_outputs":  all_pipeline_outputs,
        }
        Path(args.output_json).write_text(
            json.dumps(full_output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Full results written to %s", args.output_json)


if __name__ == "__main__":
    main()
