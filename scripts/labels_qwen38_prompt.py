"""Prompt, output grammar and state tables for the Qwen3.8 rubric extraction (label set labels_qwen38_rubric_v1).

STDLIB ONLY: imported both by the vLLM extractor (separate venv /home/babi/llm-env) and by the table builder /
gold check (project env). Everything that defines what the model is asked and how its answers are mapped to
labels lives here, so that one sha256 (``prompt_hash``) pins it. The hash is frozen to
cache/labels_qwen38_rubric_v1/prompt_freeze.json BEFORE any gold scoring.

The few-shot reports below are synthetic, written for this prompt. They are not copied from any training
report, gold or otherwise.

Answer vocabulary: every categorical value has a DISTINCT FIRST TOKEN within its field (checked at runtime by the
extractor against the real tokenizer), so the distribution over the allowed values is read from one position's
raw top-k logprobs. Where two canonical level names share a first token (MCL GRADE1/2/3, ACL GRAFT_*), the model
sees a surface alias (``SURFACE``) and tables use the canonical name.
"""

from __future__ import annotations

import hashlib
import json

SCHEMA_VERSION = "v1"
PROMPT_VERSION = "p1"

FINDINGS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
            "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
MENTION = ["MENTIONED", "NOT_MENTIONED"]
CERTAINTY = ["DEFINITE", "LIKELY", "POSSIBLE", "UNLIKELY", "ABSENT"]
CERTAINTY_SCORE = {"DEFINITE": 1.0, "LIKELY": 0.8, "POSSIBLE": 0.5, "UNLIKELY": 0.2, "ABSENT": 0.0}
ACUITY = ["ACUTE", "SUBACUTE", "CHRONIC", "POSTOP", "NOT_STATED"]
HAS_ACUITY = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Contusion", "Fracture"]

_MENISCUS = ["INTACT", "DEGENERATION_NO_SURFACE", "TEAR", "COMPLEX_OR_DISPLACED", "POSTOP", "NOT_STATED"]
_OA = ["NONE", "LOW_GRADE_OR_SMALL", "HIGH_GRADE_1CM_PLUS", "NOT_STATED"]
GRADES = {
    "ACL": ["INTACT", "SPRAIN_OR_MUCOID", "LOW_GRADE_PARTIAL", "HIGH_GRADE_PARTIAL", "COMPLETE", "GRAFT_INTACT",
            "GRAFT_TORN", "NOT_STATED"],
    "MCL": ["INTACT", "GRADE1_SPRAIN", "GRADE2_PARTIAL", "GRADE3_COMPLETE", "CHRONIC_REMOTE", "NOT_STATED"],
    "Medial Meniscus": _MENISCUS,
    "Lateral Meniscus": _MENISCUS,
    "Medial OA": _OA,
    "Lateral OA": _OA,
    "PF OA": _OA,
    "Effusion": ["NONE_OR_PHYSIOLOGIC", "SMALL", "MODERATE", "LARGE", "NOT_STATED"],
    "Synovitis": ["NONE", "MILD", "MODERATE", "SEVERE", "NOT_STATED"],
    "Baker's": ["NONE", "SMALL", "MODERATE_OR_LARGE", "RUPTURED", "NOT_STATED"],
    "Contusion": ["NONE", "DEGENERATIVE_OR_REACTIVE_EDEMA", "TRAUMATIC_CONTUSION", "EDEMA_WITH_FRACTURE", "NOT_STATED"],
    "Fracture": ["NONE", "OLD_OR_HEALED", "STRESS_OR_INSUFFICIENCY", "ACUTE", "NOT_STATED"],
}
# canonical -> what the model reads/writes. Identity unless the first token would collide.
SURFACE = {("MCL", "GRADE1_SPRAIN"): "SPRAIN_GRADE1", ("MCL", "GRADE2_PARTIAL"): "PARTIAL_TEAR_GRADE2",
           ("MCL", "GRADE3_COMPLETE"): "COMPLETE_TEAR_GRADE3", ("ACL", "GRAFT_TORN"): "FAILED_GRAFT"}
# Rubric cut-off (the starred levels). Synovitis has no threshold in the rubric: any synovitis counts.
# Not positive by the user's table (recorded as caveats): ACL GRAFT_TORN, Baker's RUPTURED, meniscus POSTOP.
RUBRIC_POSITIVE = {
    "ACL": ["HIGH_GRADE_PARTIAL", "COMPLETE"],
    "MCL": ["GRADE2_PARTIAL", "GRADE3_COMPLETE"],
    "Medial Meniscus": ["TEAR", "COMPLEX_OR_DISPLACED"],
    "Lateral Meniscus": ["TEAR", "COMPLEX_OR_DISPLACED"],
    "Medial OA": ["HIGH_GRADE_1CM_PLUS"],
    "Lateral OA": ["HIGH_GRADE_1CM_PLUS"],
    "PF OA": ["HIGH_GRADE_1CM_PLUS"],
    "Effusion": ["MODERATE", "LARGE"],
    "Synovitis": ["MILD", "MODERATE", "SEVERE"],
    "Baker's": ["MODERATE_OR_LARGE"],
    "Contusion": ["TRAUMATIC_CONTUSION"],
    "Fracture": ["ACUTE"],
}


def surface(finding: str, level: str) -> str:
    return SURFACE.get((finding, level), level)


def canonical(finding: str, surf: str) -> str:
    for (f, lvl), s in SURFACE.items():
        if f == finding and s == surf:
            return lvl
    return surf


def field_options(finding: str) -> dict[str, list[str]]:
    """Surface option lists per categorical field of one finding, in output order."""
    out = {"mention": MENTION, "certainty": CERTAINTY, "grade": [surface(finding, g) for g in GRADES[finding]]}
    if finding in HAS_ACUITY:
        out["acuity"] = ACUITY
    return out


RUBRIC = """\
- ACL tear: A high-grade partial or full-thickness tear of the anterior cruciate ligament, meaning complete discontinuity of the ligament, or more than 50 percent of fibers disrupted, with or without secondary signs such as characteristic pivot-shift bone contusions. Mild signal change, degeneration, or thickening without discontinuity is graded negative.
- MCL tear: A high-grade partial or complete acute tear of the medial collateral ligament, with disrupted fibers and edema within and adjacent to the ligament. Low-grade sprains and chronic or remote stress changes are graded negative.
- Medial meniscus tear / Lateral meniscus tear: Abnormal signal that definitely contacts the meniscal surface on at least two images, or a morphologic abnormality such as a truncated, diminutive, or displaced fragment. Intrasubstance degeneration that does not reach the surface is negative.
- Medial OA / Lateral OA / Patellofemoral (PF) OA: A moderate or large area (roughly 1 cm or greater) of high-grade cartilage loss, defined as greater than 50 percent of cartilage thickness, in that compartment, with or without underlying subchondral marrow changes.
- Joint effusion: A moderate or large amount of fluid distending the joint.
- Synovitis: Inflammation and thickening of the synovial lining of the joint.
- Baker cyst: A moderate or large fluid collection in the characteristic location behind the knee.
- Contusion: A bone contusion, seen as bone marrow edema-like signal from impact, without a discrete fracture line.
- Acute fracture: An acute cortical break or fracture line.
Borderline cases are graded negative."""

SYSTEM = f"""You extract structured findings from knee MRI radiology reports. Reports come in many languages (English, Spanish, Turkish, Greek, German, Bulgarian, Croatian, Dutch, French, Italian, Portuguese and others). Read each report in its original language. Do not translate: evidence quotes are copied verbatim in the report's language.

Purpose: the output trains an image model to reproduce EXPERT IMAGE READS made under the strict rubric below. The report is indirect evidence. Record faithfully what the report says (how certain it is, and how severe the described abnormality is on the scales below). Do not guess beyond the text.

RUBRIC used by the experts:
{RUBRIC}

OUTPUT: one JSON object: "language" (ISO 639-1 code of the report), then the 12 findings in this order: {", ".join(FINDINGS)}. For each finding give, in this order:

1. "evidence": the shortest verbatim quote (at most about 25 words) that decides this finding. If two places matter (findings and conclusion), join two short fragments with " ... ". Use "" when the report says nothing about the finding or its structure.

2. "mention": MENTIONED if the report says anything about this finding or the structure it concerns, including that it is normal, intact, absent, or a group statement that clearly covers it ("cruciate and collateral ligaments intact", "menisci normal", "cartilage preserved", "bone marrow signal normal", "no bone abnormality"). Otherwise NOT_MENTIONED.

3. "certainty": how certain the REPORT is that the named finding is present, at any severity or age:
   DEFINITE = stated as present: "tear", "rupture", "consistent with", "compatible with", "indicative of", "shows".
   LIKELY = "probable", "likely", "most likely", "suggestive of", "in favor of", "am ehesten", "impresiona", "sugiere", "düşündürür", "вероятно", "vjerojatno".
   POSSIBLE = "possible", "may represent", "cannot be excluded", "R/O", "differential diagnosis"/"DD", "questionable", "suspected"/"V.a."/"Verdacht", "şüpheli", "vermoeden", "može odgovarati".
   UNLIKELY = "unlikely", "no definite", "no clear", "no categorical signs of", "no larger", "trace/minimal fluid".
   ABSENT = denied, or described as normal/intact/preserved; also use ABSENT when NOT_MENTIONED.
   The named finding, at any grade, is:
   - ACL, MCL, Medial Meniscus, Lateral Meniscus: a TEAR (partial or complete, any size, any age; for the ACL also a torn graft). Mucoid degeneration, signal change or thickening of a ligament, an MCL sprain of grade 1 or without fibre disruption, and intrasubstance meniscal degeneration are NOT tears (certainty ABSENT, the grade records what was described). A sprain of grade 2 or 3 is a tear.
   - Medial OA, Lateral OA, PF OA: cartilage loss, chondromalacia, chondropathy or osteoarthritis of any degree in that compartment (medial femorotibial; lateral femorotibial; patella and trochlea).
   - Effusion: a joint effusion (also hydrops, hemarthrosis, lipohemarthrosis, fluid distending the joint or suprapatellar recess).
   - Synovitis: synovitis or synovial thickening/hypertrophy.
   - Baker's: a Baker (popliteal) cyst.
   - Contusion: a bone contusion / bone bruise / post-traumatic bone marrow edema. Marrow edema from degeneration, cartilage loss or overload, or edema only around a fracture line, is not a contusion (certainty ABSENT, the grade records it). Marrow edema with no cause given: POSSIBLE.
   - Fracture: a fracture of any age or type.

4. "grade": severity on the finding's scale (below). Use NOT_STATED when the finding is present but the report does not say enough to place it, and when the finding is NOT_MENTIONED. Use INTACT/NONE when it is described as normal or absent. When a range is given ("mild to moderate", "grade 2-3"), borderline counts as negative: choose the lower level. For a hedged finding, grade what is being suggested.

5. "acuity" (only for ACL, MCL, the menisci, Contusion, Fracture): ACUTE (acute, recent, fresh, or explicitly linked to a recent injury), SUBACUTE, CHRONIC (old, chronic, remote, healed, sequelae, degenerative), POSTOP (after surgery on that structure: reconstruction, graft, meniscectomy, repair, fixation), NOT_STATED (anything else, including normal or not mentioned).

GRADE SCALES:
ACL:
  INTACT = normal native ligament.
  SPRAIN_OR_MUCOID = signal change, thickening, sprain, mucoid degeneration or ganglion WITHOUT fibre disruption.
  LOW_GRADE_PARTIAL = partial tear that is low-grade or minor, or a partial tear / fibre rupture / grade 2 injury with no statement of its extent.
  HIGH_GRADE_PARTIAL = partial tear described as high-grade, more than 50 %, most fibres torn, near-complete, or a partial tear with secondary signs (pivot-shift bone bruises, anterior tibial translation).
  COMPLETE = complete / full-thickness tear, discontinuity, non-visualised ligament, or avulsion of its attachment.
  GRAFT_INTACT = reconstructed ACL graft without a tear.
  FAILED_GRAFT = torn, ruptured or failed ACL graft.
  NOT_STATED = a tear without enough detail ("ACL tear", "ACL rupture" with no degree), or not mentioned.
MCL:
  INTACT = normal; also mild distension or displacement without injury.
  SPRAIN_GRADE1 = grade 1 or low-grade sprain, periligamentous edema or irritation without fibre disruption; a sprain with no grade given.
  PARTIAL_TEAR_GRADE2 = grade 2 injury, partial tear, partially disrupted fibres, high-grade sprain.
  COMPLETE_TEAR_GRADE3 = grade 3, complete tear or rupture, discontinuity.
  CHRONIC_REMOTE = thickening, ossification or scarring from an old injury, sequelae, without an acute tear.
  NOT_STATED = a tear with no degree, or not mentioned.
Medial Meniscus / Lateral Meniscus:
  INTACT = normal (a discoid meniscus or extrusion without tear stays INTACT).
  DEGENERATION_NO_SURFACE = intrasubstance or mucoid degeneration, grade 1 or 2 signal, signal not reaching the articular surface, "meniscopathy grade I-II".
  TEAR = signal reaching an articular surface, grade 3 signal ("grade III degeneration/meniscopathy" means a tear), horizontal, radial, vertical, longitudinal, oblique or root tear, truncated or blunted free edge.
  COMPLEX_OR_DISPLACED = complex tear, bucket-handle, flap, displaced fragment, maceration, missing segment not explained by surgery.
  POSTOP = after meniscectomy or repair, without a new tear.
  NOT_STATED = a "lesion" or "injury" of unclear type, or not mentioned.
Medial OA / Lateral OA / PF OA (cartilage in that compartment):
  NONE = cartilage normal or preserved.
  LOW_GRADE_OR_SMALL = grade 1-2 chondromalacia/chondropathy, superficial or partial-thickness loss up to 50 %, fissuring, mild thinning, "mild", "early" or "beginning" OA; or any deep or full-thickness defect that is focal, small, tiny or under about 1 cm.
  HIGH_GRADE_1CM_PLUS = more than 50 % depth (grade 3-4, deep, full-thickness, denuded or exposed bone, bone-on-bone) over about 1 cm or more, or described as diffuse, extensive or large, or "severe"/"advanced" OA with cartilage loss.
  NOT_STATED = OA or degenerative change named with no depth or size information, or not mentioned.
  "Tricompartmental" OA applies to all three compartments. Knee OA / gonarthrosis with no compartment given: record it for Medial OA and Lateral OA with certainty POSSIBLE.
Effusion:
  NONE_OR_PHYSIOLOGIC = no effusion, physiologic, trace or minimal fluid.
  SMALL = small, mild, slight, little.
  MODERATE = moderate, considerable, significant, distending.
  LARGE = large, marked, massive, tense.
  NOT_STATED = effusion present without size, or not mentioned.
Synovitis:
  NONE; MILD (mild, slight, discrete, minimal); MODERATE; SEVERE (marked, severe, florid, extensive); NOT_STATED (synovitis present without degree, or not mentioned).
Baker's:
  NONE = no Baker/popliteal cyst.
  SMALL = small, tiny, little, or under about 3 cm.
  MODERATE_OR_LARGE = moderate, large, voluminous, or about 3 cm or more.
  RUPTURED = ruptured or leaking cyst, any size.
  NOT_STATED = cyst present without size, or not mentioned.
Contusion (bone marrow):
  NONE = normal marrow, no edema.
  DEGENERATIVE_OR_REACTIVE_EDEMA = subchondral edema with cartilage loss/OA, overload or stress reaction, edema around cysts, osteophytes, tendon insertions or surgery.
  TRAUMATIC_CONTUSION = bone bruise, contusion or post-traumatic edema without a fracture line (e.g. pivot-shift pattern). Use this also when separate contusions exist next to a fracture.
  EDEMA_WITH_FRACTURE = edema only around a fracture line.
  NOT_STATED = marrow edema with no cause given, or not mentioned.
Fracture:
  NONE = no fracture.
  OLD_OR_HEALED = old, healed, sequelae, pseudarthrosis, remote avulsion fragment.
  STRESS_OR_INSUFFICIENCY = stress or insufficiency fracture (including subchondral insufficiency fracture).
  ACUTE = acute or recent fracture, fracture line with marrow edema, impaction, avulsion fracture after injury, osteochondral fracture after trauma.
  NOT_STATED = fracture with no age information, or not mentioned.

GENERAL RULES:
- Judge each finding only from statements about that finding. Do not infer one finding from another.
- Other structures are none of the 12 findings: PCL is not ACL; LCL is not MCL; soft-tissue or subcutaneous contusion is not bone contusion; a parameniscal cyst or a ganglion elsewhere is not a Baker cyst; bursitis, plica or Hoffa fat-pad edema alone is not synovitis; a bone island or osteochondral lesion without fracture is not a fracture; patellar/quadriceps tendon findings are not OA.
- If findings and conclusion differ, follow the more specific statement; if the conclusion hedges a finding, keep the hedge.
- If the text holds reports of two knees, record for each finding the more abnormal of the two.
- Medial and lateral are distinct. A statement about one side does not answer the other."""

USER_TEMPLATE = "REPORT:\n{report}"

_NM = ("", "NOT_MENTIONED", "ABSENT", "NOT_STATED", "NOT_STATED")

# Synthetic few-shot examples. Tuples: (evidence, mention, certainty, canonical grade, acuity).
FEWSHOT = [
    {"language": "en", "report": (
        "MRI RIGHT KNEE. History: twisting injury while skiing 5 days ago.\n"
        "Findings: The ACL is not visualised in continuity, with a wavy edematous remnant, consistent with a complete "
        "tear. Bone bruises in the lateral femoral condyle and posterolateral tibial plateau. The MCL is thickened with "
        "partially disrupted proximal fibres and surrounding edema, grade 2 injury. PCL and LCL intact. Medial meniscus "
        "intact. Increased signal in the posterior horn of the lateral meniscus which may reach the inferior surface; a "
        "small tear cannot be excluded. Moderate joint effusion. No fracture line. Cartilage is preserved.\n"
        "Impression: Complete ACL tear with pivot-shift bone bruises. Grade 2 MCL injury. Possible small tear of the "
        "lateral meniscus posterior horn."),
     "findings": {
         "ACL": ("consistent with a complete tear", "MENTIONED", "DEFINITE", "COMPLETE", "ACUTE"),
         "MCL": ("partially disrupted proximal fibres and surrounding edema, grade 2 injury", "MENTIONED", "DEFINITE",
                 "GRADE2_PARTIAL", "ACUTE"),
         "Medial Meniscus": ("Medial meniscus intact.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Lateral Meniscus": ("a small tear cannot be excluded", "MENTIONED", "POSSIBLE", "TEAR", "NOT_STATED"),
         "Medial OA": ("Cartilage is preserved.", "MENTIONED", "ABSENT", "NONE", None),
         "Lateral OA": ("Cartilage is preserved.", "MENTIONED", "ABSENT", "NONE", None),
         "PF OA": ("Cartilage is preserved.", "MENTIONED", "ABSENT", "NONE", None),
         "Effusion": ("Moderate joint effusion.", "MENTIONED", "DEFINITE", "MODERATE", None),
         "Synovitis": _NM, "Baker's": _NM,
         "Contusion": ("Bone bruises in the lateral femoral condyle and posterolateral tibial plateau", "MENTIONED",
                       "DEFINITE", "TRAUMATIC_CONTUSION", "ACUTE"),
         "Fracture": ("No fracture line.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "es", "report": (
        "Hallazgos: Rotura horizontal del cuerno posterior del menisco medial que alcanza la superficie articular "
        "inferior, con extrusión meniscal. Degeneración mucoide del menisco lateral sin signos de rotura. Ligamentos "
        "cruzados y colaterales íntegros. Condropatía grado IV del cóndilo femoral medial y del platillo tibial medial, "
        "de 18 mm, con edema óseo subcondral reactivo. Condropatía rotuliana grado II. Cartílago del compartimento "
        "lateral conservado. Derrame articular leve. Quiste de Baker de 45 x 12 mm. Sin fracturas.\n"
        "Impresión: Rotura del menisco medial. Artrosis femorotibial medial avanzada."),
     "findings": {
         "ACL": ("Ligamentos cruzados y colaterales íntegros.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "MCL": ("Ligamentos cruzados y colaterales íntegros.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial Meniscus": ("Rotura horizontal del cuerno posterior del menisco medial que alcanza la superficie "
                             "articular inferior", "MENTIONED", "DEFINITE", "TEAR", "NOT_STATED"),
         "Lateral Meniscus": ("Degeneración mucoide del menisco lateral sin signos de rotura", "MENTIONED", "ABSENT",
                              "DEGENERATION_NO_SURFACE", "CHRONIC"),
         "Medial OA": ("Condropatía grado IV del cóndilo femoral medial y del platillo tibial medial, de 18 mm",
                       "MENTIONED", "DEFINITE", "HIGH_GRADE_1CM_PLUS", None),
         "Lateral OA": ("Cartílago del compartimento lateral conservado.", "MENTIONED", "ABSENT", "NONE", None),
         "PF OA": ("Condropatía rotuliana grado II.", "MENTIONED", "DEFINITE", "LOW_GRADE_OR_SMALL", None),
         "Effusion": ("Derrame articular leve.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Synovitis": _NM,
         "Baker's": ("Quiste de Baker de 45 x 12 mm.", "MENTIONED", "DEFINITE", "MODERATE_OR_LARGE", None),
         "Contusion": ("con edema óseo subcondral reactivo", "MENTIONED", "ABSENT", "DEGENERATIVE_OR_REACTIVE_EDEMA",
                       "CHRONIC"),
         "Fracture": ("Sin fracturas.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "tr", "report": (
        "SOL DİZ MRG. Bulgular: Medial menisküs arka boynuzda eklem yüzeyine ulaşmayan grade II dejenerasyon izlendi. "
        "Lateral menisküs gövdesinde grade III sinyal artışı (yırtık) mevcuttur. Ön çapraz bağda kalınlaşma ve sinyal "
        "artışı, mukoid dejenerasyon ile uyumludur. Arka çapraz bağ, medial ve lateral kollateral bağlar normaldir. "
        "Eklem aralığında minimal sıvı izlendi. Patellar kıkırdakta yüzeyel düzensizlik (grade I kondromalazi). Kemik "
        "iliği sinyali doğaldır.\n"
        "SONUÇ: Lateral menisküste yırtık. Ön çapraz bağda mukoid dejenerasyon."),
     "findings": {
         "ACL": ("Ön çapraz bağda kalınlaşma ve sinyal artışı, mukoid dejenerasyon ile uyumludur", "MENTIONED",
                 "ABSENT", "SPRAIN_OR_MUCOID", "CHRONIC"),
         "MCL": ("medial ve lateral kollateral bağlar normaldir", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial Meniscus": ("eklem yüzeyine ulaşmayan grade II dejenerasyon", "MENTIONED", "ABSENT",
                             "DEGENERATION_NO_SURFACE", "CHRONIC"),
         "Lateral Meniscus": ("Lateral menisküs gövdesinde grade III sinyal artışı (yırtık) mevcuttur", "MENTIONED",
                              "DEFINITE", "TEAR", "NOT_STATED"),
         "Medial OA": _NM, "Lateral OA": _NM,
         "PF OA": ("Patellar kıkırdakta yüzeyel düzensizlik (grade I kondromalazi)", "MENTIONED", "DEFINITE",
                   "LOW_GRADE_OR_SMALL", None),
         "Effusion": ("Eklem aralığında minimal sıvı izlendi.", "MENTIONED", "UNLIKELY", "NONE_OR_PHYSIOLOGIC", None),
         "Synovitis": _NM, "Baker's": _NM,
         "Contusion": ("Kemik iliği sinyali doğaldır.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
         "Fracture": ("Kemik iliği sinyali doğaldır.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "de", "report": (
        "Z.n. VKB-Ersatzplastik. Das Transplantat ist durchgehend abgrenzbar und intakt. Z.n. Teilresektion des "
        "Innenmeniskushinterhorns, kein Hinweis auf eine Rerissbildung. Außenmeniskus unauffällig. Innenband proximal "
        "verdickt, am ehesten alte Verletzungsfolge. Retropatellare Chondropathie Grad II-III. Femorotibialer Knorpel "
        "altersentsprechend. Kein Gelenkerguss. Kleine Bakerzyste. Kein Knochenmarködem. Keine Fraktur."),
     "findings": {
         "ACL": ("Das Transplantat ist durchgehend abgrenzbar und intakt.", "MENTIONED", "ABSENT", "GRAFT_INTACT",
                 "POSTOP"),
         "MCL": ("Innenband proximal verdickt, am ehesten alte Verletzungsfolge.", "MENTIONED", "ABSENT",
                 "CHRONIC_REMOTE", "CHRONIC"),
         "Medial Meniscus": ("Z.n. Teilresektion des Innenmeniskushinterhorns, kein Hinweis auf eine Rerissbildung.",
                             "MENTIONED", "ABSENT", "POSTOP", "POSTOP"),
         "Lateral Meniscus": ("Außenmeniskus unauffällig.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial OA": ("Femorotibialer Knorpel altersentsprechend.", "MENTIONED", "ABSENT", "NONE", None),
         "Lateral OA": ("Femorotibialer Knorpel altersentsprechend.", "MENTIONED", "ABSENT", "NONE", None),
         "PF OA": ("Retropatellare Chondropathie Grad II-III.", "MENTIONED", "DEFINITE", "LOW_GRADE_OR_SMALL", None),
         "Effusion": ("Kein Gelenkerguss.", "MENTIONED", "ABSENT", "NONE_OR_PHYSIOLOGIC", None),
         "Synovitis": _NM,
         "Baker's": ("Kleine Bakerzyste.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Contusion": ("Kein Knochenmarködem.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
         "Fracture": ("Keine Fraktur.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "el", "report": (
        "ΜΤ ΑΡΙΣΤΕΡΟΥ ΓΟΝΑΤΟΣ. Ιστορικό: πτώση πριν από 2 ημέρες. ΕΥΡΗΜΑΤΑ: Κάταγμα του έξω κνημιαίου κονδύλου με "
        "ελαφρά εμβύθιση της αρθρικής επιφάνειας και οίδημα του μυελού γύρω από την καταγματική γραμμή. Μεγάλη "
        "αιμαρθρική συλλογή με επίπεδο λίπους-υγρού. Ο πρόσθιος και ο οπίσθιος χιαστός σύνδεσμος είναι ακέραιοι. "
        "Διάταση του έσω πλάγιου συνδέσμου βαθμού Ι. Πιθανή ρήξη του οπισθίου κέρατος του έξω μηνίσκου. Ο έσω μηνίσκος "
        "είναι φυσιολογικός. ΣΥΜΠΕΡΑΣΜΑ: Κάταγμα έξω κνημιαίου κονδύλου με λιπαιμάρθρωση."),
     "findings": {
         "ACL": ("Ο πρόσθιος και ο οπίσθιος χιαστός σύνδεσμος είναι ακέραιοι.", "MENTIONED", "ABSENT", "INTACT",
                 "NOT_STATED"),
         "MCL": ("Διάταση του έσω πλάγιου συνδέσμου βαθμού Ι.", "MENTIONED", "ABSENT", "GRADE1_SPRAIN", "ACUTE"),
         "Medial Meniscus": ("Ο έσω μηνίσκος είναι φυσιολογικός.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Lateral Meniscus": ("Πιθανή ρήξη του οπισθίου κέρατος του έξω μηνίσκου.", "MENTIONED", "POSSIBLE", "TEAR",
                              "NOT_STATED"),
         "Medial OA": _NM, "Lateral OA": _NM, "PF OA": _NM,
         "Effusion": ("Μεγάλη αιμαρθρική συλλογή με επίπεδο λίπους-υγρού.", "MENTIONED", "DEFINITE", "LARGE", None),
         "Synovitis": _NM, "Baker's": _NM,
         "Contusion": ("οίδημα του μυελού γύρω από την καταγματική γραμμή", "MENTIONED", "ABSENT",
                       "EDEMA_WITH_FRACTURE", "ACUTE"),
         "Fracture": ("Κάταγμα του έξω κνημιαίου κονδύλου με ελαφρά εμβύθιση της αρθρικής επιφάνειας", "MENTIONED",
                      "DEFINITE", "ACUTE", "ACUTE"),
     }},
    {"language": "bg", "report": (
        "МР находка: Изразени дегенеративни промени в медиалния феморотибиален компартимент със стесняване на ставната "
        "цепка, остеофити и пълнодебелинна загуба на ставния хрущял на площ около 2 см, със субхондрален оток на костния "
        "мозък. Медиалният менискус е екструдиран, с комплексно разкъсване на задния рог. Латералният менискус е с "
        "нормален сигнал. Хрущялът в латералния компартимент е запазен. Хондромалация на пателата II степен. Умерен "
        "ставен излив със задебеляване на синовията, вероятно синовит. Бейкерова киста с размери 25/10 мм. Кръстните и "
        "колатералните връзки са интактни. Заключение: Гонартроза, изразена медиално. Комплексна руптура на медиалния "
        "менискус."),
     "findings": {
         "ACL": ("Кръстните и колатералните връзки са интактни.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "MCL": ("Кръстните и колатералните връзки са интактни.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial Meniscus": ("с комплексно разкъсване на задния рог", "MENTIONED", "DEFINITE", "COMPLEX_OR_DISPLACED",
                             "NOT_STATED"),
         "Lateral Meniscus": ("Латералният менискус е с нормален сигнал.", "MENTIONED", "ABSENT", "INTACT",
                              "NOT_STATED"),
         "Medial OA": ("пълнодебелинна загуба на ставния хрущял на площ около 2 см", "MENTIONED", "DEFINITE",
                       "HIGH_GRADE_1CM_PLUS", None),
         "Lateral OA": ("Хрущялът в латералния компартимент е запазен.", "MENTIONED", "ABSENT", "NONE", None),
         "PF OA": ("Хондромалация на пателата II степен.", "MENTIONED", "DEFINITE", "LOW_GRADE_OR_SMALL", None),
         "Effusion": ("Умерен ставен излив", "MENTIONED", "DEFINITE", "MODERATE", None),
         "Synovitis": ("задебеляване на синовията, вероятно синовит", "MENTIONED", "LIKELY", "NOT_STATED", None),
         "Baker's": ("Бейкерова киста с размери 25/10 мм.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Contusion": ("със субхондрален оток на костния мозък", "MENTIONED", "ABSENT",
                       "DEGENERATIVE_OR_REACTIVE_EDEMA", "CHRONIC"),
         "Fracture": _NM,
     }},
    {"language": "fr", "report": (
        "Épanchement intra-articulaire de faible abondance. Ménisques sans lésion. LCA et LCP normaux. Discret œdème "
        "autour du ligament collatéral médial, en rapport avec une entorse bénigne. Pas d'anomalie osseuse traumatique.\n"
        "Conclusion : entorse bénigne du LCM."),
     "findings": {
         "ACL": ("LCA et LCP normaux.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "MCL": ("Discret œdème autour du ligament collatéral médial, en rapport avec une entorse bénigne.",
                 "MENTIONED", "ABSENT", "GRADE1_SPRAIN", "NOT_STATED"),
         "Medial Meniscus": ("Ménisques sans lésion.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Lateral Meniscus": ("Ménisques sans lésion.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial OA": _NM, "Lateral OA": _NM, "PF OA": _NM,
         "Effusion": ("Épanchement intra-articulaire de faible abondance.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Synovitis": _NM, "Baker's": _NM,
         "Contusion": ("Pas d'anomalie osseuse traumatique.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
         "Fracture": ("Pas d'anomalie osseuse traumatique.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "hr", "report": (
        "Stanje nakon cijeljenja prijeloma medijalnog kondila tibije, bez edema koštane srži. Medijalni kolateralni "
        "ligament je zadebljan, vjerojatno posljedica ranije ozljede, bez znakova svježe rupture. Križni ligamenti su "
        "održanog kontinuiteta. Povišen intenzitet signala stražnjeg roga lateralnog meniska koji dopire do zglobne "
        "površine, odgovara rupturi. Ne može se isključiti manja ruptura medijalnog meniska. Degenerativne promjene "
        "femoropatelarnog zgloba. Manji izljev u zglobu. Poplitealna cista većih dimenzija, 5 cm."),
     "findings": {
         "ACL": ("Križni ligamenti su održanog kontinuiteta.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "MCL": ("zadebljan, vjerojatno posljedica ranije ozljede, bez znakova svježe rupture", "MENTIONED", "ABSENT",
                 "CHRONIC_REMOTE", "CHRONIC"),
         "Medial Meniscus": ("Ne može se isključiti manja ruptura medijalnog meniska.", "MENTIONED", "POSSIBLE",
                             "TEAR", "NOT_STATED"),
         "Lateral Meniscus": ("signala stražnjeg roga lateralnog meniska koji dopire do zglobne površine, odgovara "
                              "rupturi", "MENTIONED", "DEFINITE", "TEAR", "NOT_STATED"),
         "Medial OA": _NM, "Lateral OA": _NM,
         "PF OA": ("Degenerativne promjene femoropatelarnog zgloba.", "MENTIONED", "DEFINITE", "NOT_STATED", None),
         "Effusion": ("Manji izljev u zglobu.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Synovitis": _NM,
         "Baker's": ("Poplitealna cista većih dimenzija, 5 cm.", "MENTIONED", "DEFINITE", "MODERATE_OR_LARGE", None),
         "Contusion": ("bez edema koštane srži", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
         "Fracture": ("Stanje nakon cijeljenja prijeloma medijalnog kondila tibije", "MENTIONED", "DEFINITE",
                      "OLD_OR_HEALED", "CHRONIC"),
     }},
    {"language": "nl", "report": (
        "Bevindingen: Hooggradige partiële ruptuur van de voorste kruisband met slechts enkele intacte vezels. Mediaal "
        "collateraal ligament volledig gescheurd ter hoogte van de femorale insertie. Kleine botkneuzing in de laterale "
        "femurcondyl. Beide menisci intact. Beperkt gewrichtsvocht met discrete synovitis. Geen bakercyste. Kraakbeen "
        "normaal. Geen fractuur."),
     "findings": {
         "ACL": ("Hooggradige partiële ruptuur van de voorste kruisband met slechts enkele intacte vezels.",
                 "MENTIONED", "DEFINITE", "HIGH_GRADE_PARTIAL", "NOT_STATED"),
         "MCL": ("Mediaal collateraal ligament volledig gescheurd ter hoogte van de femorale insertie.", "MENTIONED",
                 "DEFINITE", "GRADE3_COMPLETE", "NOT_STATED"),
         "Medial Meniscus": ("Beide menisci intact.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Lateral Meniscus": ("Beide menisci intact.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial OA": ("Kraakbeen normaal.", "MENTIONED", "ABSENT", "NONE", None),
         "Lateral OA": ("Kraakbeen normaal.", "MENTIONED", "ABSENT", "NONE", None),
         "PF OA": ("Kraakbeen normaal.", "MENTIONED", "ABSENT", "NONE", None),
         "Effusion": ("Beperkt gewrichtsvocht", "MENTIONED", "DEFINITE", "SMALL", None),
         "Synovitis": ("discrete synovitis", "MENTIONED", "DEFINITE", "MILD", None),
         "Baker's": ("Geen bakercyste.", "MENTIONED", "ABSENT", "NONE", None),
         "Contusion": ("Kleine botkneuzing in de laterale femurcondyl.", "MENTIONED", "DEFINITE",
                       "TRAUMATIC_CONTUSION", "NOT_STATED"),
         "Fracture": ("Geen fractuur.", "MENTIONED", "ABSENT", "NONE", "NOT_STATED"),
     }},
    {"language": "en", "report": (
        "Status post ACL reconstruction. The graft is discontinuous in its mid portion, consistent with graft rupture. "
        "Subchondral insufficiency fracture of the medial femoral condyle with surrounding marrow edema. Ruptured "
        "Baker's cyst with fluid tracking along the medial gastrocnemius. Small effusion. Menisci and collateral "
        "ligaments are unremarkable. Full-thickness cartilage loss in the medial compartment, 8 mm."),
     "findings": {
         "ACL": ("The graft is discontinuous in its mid portion, consistent with graft rupture.", "MENTIONED",
                 "DEFINITE", "GRAFT_TORN", "POSTOP"),
         "MCL": ("Menisci and collateral ligaments are unremarkable.", "MENTIONED", "ABSENT", "INTACT", "NOT_STATED"),
         "Medial Meniscus": ("Menisci and collateral ligaments are unremarkable.", "MENTIONED", "ABSENT", "INTACT",
                             "NOT_STATED"),
         "Lateral Meniscus": ("Menisci and collateral ligaments are unremarkable.", "MENTIONED", "ABSENT", "INTACT",
                              "NOT_STATED"),
         "Medial OA": ("Full-thickness cartilage loss in the medial compartment, 8 mm.", "MENTIONED", "DEFINITE",
                       "LOW_GRADE_OR_SMALL", None),
         "Lateral OA": _NM, "PF OA": _NM,
         "Effusion": ("Small effusion.", "MENTIONED", "DEFINITE", "SMALL", None),
         "Synovitis": _NM,
         "Baker's": ("Ruptured Baker's cyst with fluid tracking along the medial gastrocnemius.", "MENTIONED",
                     "DEFINITE", "RUPTURED", None),
         "Contusion": ("with surrounding marrow edema", "MENTIONED", "ABSENT", "EDEMA_WITH_FRACTURE", "NOT_STATED"),
         "Fracture": ("Subchondral insufficiency fracture of the medial femoral condyle", "MENTIONED", "DEFINITE",
                      "STRESS_OR_INSUFFICIENCY", "NOT_STATED"),
     }},
]


def render(language: str, findings: dict[str, tuple]) -> str:
    """The exact output layout the grammar enforces (canonical grades are rendered as their surface alias)."""
    lines = ['{"language": ' + json.dumps(language)]
    for f in FINDINGS:
        ev, mention, cert, grade, acuity = findings[f]
        parts = [f'"evidence": {json.dumps(ev, ensure_ascii=False)}', f'"mention": "{mention}"',
                 f'"certainty": "{cert}"', f'"grade": "{surface(f, grade)}"']
        if f in HAS_ACUITY:
            parts.append(f'"acuity": "{acuity}"')
        lines.append(json.dumps(f) + ": {" + ", ".join(parts) + "}")
    return ",\n".join(lines) + "}"


def _check_fewshot() -> None:
    for k, ex in enumerate(FEWSHOT):
        for f in FINDINGS:
            ev, mention, cert, grade, acuity = ex["findings"][f]
            assert grade in GRADES[f], (k, f, grade)
            assert cert in CERTAINTY and mention in MENTION, (k, f)
            assert (acuity in ACUITY) if f in HAS_ACUITY else True, (k, f, acuity)
            for frag in ev.split(" ... "):
                assert frag in ex["report"], f"few-shot {k} {f}: evidence not verbatim: {frag!r}"
            assert (mention == "NOT_MENTIONED") == (ev == ""), (k, f)


_check_fewshot()


def messages(report: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in FEWSHOT:
        msgs.append({"role": "user", "content": USER_TEMPLATE.format(report=ex["report"])})
        msgs.append({"role": "assistant", "content": render(ex["language"], ex["findings"])})
    msgs.append({"role": "user", "content": USER_TEMPLATE.format(report=report.strip())})
    return msgs


_EV_RX = r'"(?:[^"\\\n]|\\["\\/bfnrt])*"'


def _alt(opts: list[str]) -> str:
    return "(" + "|".join(opts) + ")"


def output_regex() -> str:
    """Grammar for structured decoding: fixed key order and layout, free evidence text, closed value sets."""
    parts = [r'\{"language": "[a-z][a-z]"']
    for f in FINDINGS:
        opts = field_options(f)
        body = (r'"' + f + r'": \{"evidence": ' + _EV_RX + r', "mention": "' + _alt(opts["mention"]) +
                r'", "certainty": "' + _alt(opts["certainty"]) + r'", "grade": "' + _alt(opts["grade"]) + '"')
        if "acuity" in opts:
            body += r', "acuity": "' + _alt(opts["acuity"]) + '"'
        parts.append(body + r"\}")
    return ",\n".join(parts) + r"\}"


def parse_regex() -> str:
    """Python ``re`` pattern with one named group per value (used to locate each value in the generated text)."""
    parts = [r'\{"language": "(?P<language>[a-z][a-z])"']
    for i, f in enumerate(FINDINGS):
        opts = field_options(f)
        body = (r'"' + f + r'": \{"evidence": "(?P<f' + str(i) + r'_evidence>(?:[^"\\\n]|\\.)*)", "mention": "(?P<f'
                + str(i) + r'_mention>[A-Z_0-9]+)", "certainty": "(?P<f' + str(i) + r'_certainty>[A-Z_0-9]+)", '
                r'"grade": "(?P<f' + str(i) + r'_grade>[A-Z_0-9]+)"')
        if "acuity" in opts:
            body += r', "acuity": "(?P<f' + str(i) + r'_acuity>[A-Z_0-9]+)"'
        parts.append(body + r"\}")
    return ",\n".join(parts) + r"\}"


def prompt_hash() -> str:
    blob = json.dumps({"schema_version": SCHEMA_VERSION, "prompt_version": PROMPT_VERSION, "system": SYSTEM,
                       "user_template": USER_TEMPLATE,
                       "fewshot": [[ex["report"], render(ex["language"], ex["findings"])] for ex in FEWSHOT],
                       "regex": output_regex(), "findings": FINDINGS, "mention": MENTION, "certainty": CERTAINTY,
                       "certainty_score": CERTAINTY_SCORE, "acuity": ACUITY, "has_acuity": HAS_ACUITY,
                       "grades": GRADES, "surface": {f"{f}|{g}": s for (f, g), s in SURFACE.items()},
                       "rubric_positive": RUBRIC_POSITIVE}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
