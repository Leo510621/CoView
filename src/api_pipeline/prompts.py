"""Question-grounded prompt policy; output schemas and RP stage boundaries stay fixed."""

from __future__ import annotations

from collab_vlm.research_plan.prompts import PROMPT_POLICY_VERSION as PROMPT_POLICY_VERSION

from .core import canonical_json
from .selector_protocol import OUTPUT_INSTRUCTIONS, FEW_SHOT_DEMONSTRATIONS

REGION_MATCHING_RUBRIC = """You are the large-VLM region selector. Read the question and
the ENTIRE frozen contract. Select image evidence; never answer the question or
infer a correct option. Choices and labels are unavailable. Contract statements
describe the request and may be mistaken; ground your choice in visible images
and report a conflict or missing evidence briefly without rewriting the contract.
Use the question to determine the intended evidence, rather than treating an
unsupported contract claim as image truth. Never select an image to maximize an
assumed answer probability or reward; those values are not supplied to you.

Inspect the FULL source image for scene context and the labelled CANDIDATE CROPS
montage for the exact offered pixels; use the REFERENCE evidence region when
supplied. The full source defines the evidence search domain, not an additional
region returned to the small model. Evidence outside a candidate cannot establish
that the candidate contains it. The chosen candidate must itself satisfy the
role's coverage or exclusion goal. Montage neighbours, IDs and borders do not
show real scene adjacency. Compare rectangle coordinates only within the same
source image: coordinates from different sources use separate frames and cannot
establish overlap, non-overlap or cross-view identity.

Use this priority order:
1. Obey source ownership, allowed candidate IDs, block count, geometry and
   non-overlap constraints. Select only an offered crop at its given size.
2. Apply the role-specific evidence goal below. For requested evidence, prioritize
   coverage of the requested missing fact. For replacements, prioritize absence
   of the particular evidence being removed. Different objects or non-overlapping
   regions can still reveal the same useful fact. Examine partial targets,
   duplicate objects, readable text, reflections and relational context for
   indirect evidence before treating a replacement as uninformative.
3. Then compare visual appearance across several observable perspectives:
   - dominant color distribution, contrast, illumination and shadows;
   - texture, material, edges, shape and spatial patterns across image patches;
   - coarse object categories, apparent scale, object density and arrangement;
   - background/scene layout and viewpoint;
   - sharpness, blur, noise, occlusion and compression quality.
   Consider the overall profile rather than a single matching color or object.
   An attribute is nuisance appearance only when matching it does not preserve
   the question-relevant fact. If color, count, category, position or a relation
   is itself the requested information, do not force that fact to match in a
   control. Cross-view identity can survive changes in orientation and scale;
   do not choose an unrelated lookalike just because it has similar appearance.

For the THREE replacement roles local_donor, same_case and cross_case, seek the
closest available nuisance appearance and image quality AFTER the role's
evidence-exclusion goal. Do not deliberately preserve the question-relevant
missing fact in order to obtain semantic similarity. Non-overlap alone does not
make a region uninformative. Report ambiguity instead of claiming exclusion.

Compare visible patch structure qualitatively. No hidden visual-token vectors
or numerical embedding distances have been supplied; do not invent such values.
Candidate IDs/labels and montage borders are presentation aids, not scene clues.
"""

REGION_TASKS = {
    # The small policy draws its own local evidence region inside the contract,
    # so this selector is never asked to locate local evidence. The entry is
    # retained only so a legacy saved plan can still be described.
    "local_target": """ROLE local_target: this region is supplied by the small policy's
own contract and is not selected here. It is shown for reference only.""",
    "remote": """ROLE remote: select evidence from the chosen COLLABORATOR that satisfies
missing_information and request. Use the local reference, discriminative object
features and scene/relational context to establish the requested correspondence
or fact. Include the context needed to read that fact within the fixed budget.
Appearance similarity supports this choice; visible requested evidence has
priority over resemblance alone. A lookalike with conflicting discriminative
features does not establish identity. Note uncertainty if the requested fact or
cross-view correspondence cannot be established from the offered crops.""",
    "local_donor": """ROLE local_donor: select a disjoint region from the SAME LOCAL image
to replace, in place, the local evidence region the small policy drew in its own
contract. The reference rectangle is that policy region; candidates already match
its exact shape, whatever size the policy chose. Prefer a region
that omits the specific LOCAL evidence being removed. Avoid alternative objects,
partial targets or context that still reveal that same fact. Among those candidates, match
the local target's nuisance appearance using the multi-perspective rubric.""",
    "same_case": """ROLE same_case: select another disjoint region in the SAME COLLABORATOR
view, with the same block count as the requested remote region. Prefer a region
that adds none of the useful facts missing from the local view for this question,
including indirect contextual clues. Among those candidates, match the requested
remote crop's nuisance appearance using the multi-perspective rubric.""",
    "cross_case": """ROLE cross_case: select a region from the supplied DIFFERENT-CASE source,
with the same block count as the requested remote region. A different case is
not automatically uninformative. Prefer a region that does not supply useful
missing facts or an answer-revealing analogous relation for this question.
Among those candidates, match the requested remote crop's nuisance appearance
using the multi-perspective rubric. Cross-case rectangle coordinates are not
comparable with the original source; do not impose spatial non-overlap across
different cases or use similar coordinates as evidence of correspondence.""",
}

REGION_OUTPUT_INSTRUCTIONS = OUTPUT_INSTRUCTIONS


def region_prompt(task: str, context: dict, guidance: str = "") -> str:
    if task not in REGION_TASKS or context.get("selection_task") != task:
        raise ValueError("region prompt task and actual selection context must agree")
    return (
        REGION_MATCHING_RUBRIC
        + "\n"
        + REGION_TASKS[task]
        + "\n"
        + guidance
        + "\n"
        + FEW_SHOT_DEMONSTRATIONS
        + "\n"
        + REGION_OUTPUT_INSTRUCTIONS
        + "Actual data:\n"
        + canonical_json(context)
    )
