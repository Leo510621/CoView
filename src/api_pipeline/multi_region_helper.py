"""Answer-blind 397B retrieval for native multi-crop and NONE/0 evaluation.

Original pixels are committed before the answer. Replacement selection does not
see that answer and never retries a semantic rejection or substitutes V0 pixels.
"""

from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collab_vlm.research_plan.evidence import load_image
from collab_vlm.research_plan.multi_local import (
    PROTOCOL_VERSION,
    compose_local_evidence,
    local_donor_translations,
    public_contract,
)
from .core import (
    Rect,
    canonical_json,
    candidate_sheet,
    crop,
    feasible_originals,
    grid_image,
    remote_candidates,
    save_image,
    write_json,
)
from .run import evidence_payload, helper_json_object as helper_json_object, image_part, text
from .selector_protocol import DONOR_EXAMPLE, ORIGINAL_EXAMPLE, choice_schema, parse_choice


ORIGINAL_PROMPT = """You are an expert in visual evidence selection for multi-UAV collaboration.
Evidence request:
{request}
Select an offered crop showing the requested detail and its identifying landmark.
Return only one JSON object with these fields:
think: one short sentence explaining the visible evidence supporting your choice, including any uncertainty.
subject: the requested target object and its identifying landmark.
choice: one of the offered candidate IDs.
"""

DONOR_PROMPT = """You are an expert in selecting visually matched replacement evidence for multi-UAV collaboration.
Evidence to replace:
{evidence_role}
Replacement source:
{source_rule}
Choose an offered legal candidate that excludes the evidence described above while matching the reference as closely as possible in subject category, color, texture and scene context.
Preserve non-critical appearance; do not preserve the specific detail being replaced merely to increase similarity.
Describe the reference and selected replacement using short feature phrases. In think, briefly explain their similarities, the evidence removed, and any uncertainty.
Return only JSON with think, reference:{{subject,color,texture}}, replacement:{{subject,color,texture}}, choice.
If no candidate clearly removes the evidence, select the best legal candidate and state that uncertainty in think.
"""

SOURCE_RULES = {
    "local_donor": "a disjoint same-shape translation of the same local source",
    "same_case": "a same-size disjoint crop of the same collaborator source",
    "cross_case": "a same-size crop of a different training source",
}

ROLE_GOALS = {
    "local_donor": "the selected local tile union",
    "same_case": "the selected remote evidence crop",
    "cross_case": "the selected remote evidence crop",
}


REMOTE_GEOMETRY_PROFILE = "rp_landscape_v3"
# Whole-image selector views keep the pixel area of the former 512x512 frame, so
# the selector's prompt size does not grow with the policy frame. Display only:
# crops returned to the policy and every candidate are cut from native pixels.
SELECTOR_VIEW_MAX_PIXELS = 512 * 512

_SOURCE_LABELS = {
    "remote": "REMOTE_SOURCE",
    "local_donor": "LOCAL_SOURCE",
    "same_case": "REMOTE_SOURCE",
    "cross_case": "CROSS_TRAIN_SOURCE",
}
_CANDIDATE_PREFIXES = {
    "remote": "REMOTE_",
    "local_donor": "LOCAL_DONOR_",
    "same_case": "SAME_REMOTE_",
    "cross_case": "CROSS_REMOTE_",
}
_REFERENCE_LABELS = {
    "SELECTED LOCAL EVIDENCE COMPOSITE": "LOCAL_REFERENCE_COMPOSITE",
    "LOCAL REFERENCE TO REPLACE": "LOCAL_REFERENCE_TO_REPLACE",
    "ALL SELECTED LOCAL REFERENCE CROPS": "LOCAL_REFERENCE_CROPS",
    "LOCAL REFERENCE CROPS": "LOCAL_REFERENCE_CROPS",
    "REMOTE REFERENCE TO REPLACE": "REMOTE_REFERENCE_TO_REPLACE",
}


def _selector_view(pixels):
    """Aspect-preserving downscale of a whole-image view to the selector cap."""
    height, width = pixels.shape[:2]
    if height * width <= SELECTOR_VIEW_MAX_PIXELS:
        return pixels
    scale = (SELECTOR_VIEW_MAX_PIXELS / (height * width)) ** 0.5
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return np.asarray(Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS))


def _label_outside(pixels, label):
    """Add a role header without painting, resizing or discarding source pixels."""
    tile = Image.fromarray(pixels).convert("RGB")
    font = ImageFont.load_default(size=18)
    label_width = ImageDraw.Draw(tile).textbbox((0, 0), label, font=font)[2]
    width = max(tile.width, label_width + 16)
    canvas = Image.new("RGB", (width, tile.height + 32), "#202020")
    canvas.paste(tile, (0, 32))
    ImageDraw.Draw(canvas).text((8, 5), label, font=font, fill="white")
    return np.asarray(canvas)


def _bound_candidate_sheet(source, candidates, candidate_crops=None):
    """Role and candidate ID share each tile's external header, never its pixels."""
    columns = min(4, len(candidates))
    rows = (len(candidates) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 256, rows * 208), "#202020")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=18)
    for i, (identifier, box) in enumerate(candidates.items()):
        x, y = i % columns * 256, i // columns * 208
        tile = Image.fromarray(
            crop(source, box) if candidate_crops is None else candidate_crops[identifier]
        )
        tile.thumbnail((240, 168), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x + (256 - tile.width) // 2, y + 32 + (168 - tile.height) // 2))
        draw.text((x + 8, y + 5), identifier, font=font, fill="white")
    return np.asarray(sheet)


def _reference_sheet(local_crops, local_boxes):
    """The same native spatial evidence composite used by the small model.

    The selector's role header is added separately; no labels, resizing or
    additional source pixels are inserted into the evidence itself.
    """
    return np.asarray(compose_local_evidence(local_crops, local_boxes))


def _shape_bounds(boxes):
    """Bounding rectangle is only a display frame, never extra evidence."""
    left, top = min(box["x"] for box in boxes), min(box["y"] for box in boxes)
    right = max(box["x"] + box["w"] for box in boxes)
    bottom = max(box["y"] + box["h"] for box in boxes)
    return Rect(left, top, right - left, bottom - top)


def _masked_shape_crop(source, boxes):
    """Native union preview, with every unselected pixel in its bounds blank."""
    bounds = _shape_bounds(boxes)
    left, top, right, bottom = bounds.pixels(source.shape)
    canvas = np.zeros((bottom - top, right - left, *source.shape[2:]), dtype=source.dtype)
    for box in boxes:
        x0, y0, x1, y1 = Rect.parse(box).pixels(source.shape)
        canvas[y0 - top : y1 - top, x0 - left : x1 - left] = source[y0:y1, x0:x1]
    return canvas


def call_stage_prefix(region_folder):
    """Selector stage prefix owned by one selection folder (and its group)."""
    region = Path(region_folder)
    return f"{region.parent.name}-{region.name}-"


class MultiRegionHelper:
    def __init__(self, client, train_episodes, root, *, image_binding=None, final_crop_audit=None):
        self.client, self.episodes, self.root = client, tuple(train_episodes), Path(root)
        options = getattr(client, "multi_region_options", {})
        self.image_binding = (
            options.get("image_binding", False) if image_binding is None else image_binding
        )
        # Deprecated keyword/config entries are accepted only so old callers
        # fail neither during import nor construction. This protocol has no
        # visibility-audit method or call, even if an old flag was True.
        self.final_crop_audit = False
        self.geometry_profile = REMOTE_GEOMETRY_PROFILE
        if type(self.image_binding) is not bool:
            raise ValueError("image_binding must be a boolean")
        self.originals = {}
        self.selection_count = 0
        import threading

        self._count_lock = threading.Lock()

    def _references(self, references):
        if not self.image_binding:
            return list(references)
        return [
            (label, _label_outside(pixels, label))
            for old_label, pixels in references
            for label in [_REFERENCE_LABELS[old_label]]
        ]

    @staticmethod
    def _binding(episode, parsed):
        # Public view identity via the shared resolver. This binding is local
        # provenance only; the wire payload carries no question or annotations.
        from collab_vlm.research_plan.view_identity import local_view_id

        return {
            "protocol_version": PROTOCOL_VERSION,
            "episode_id": episode.episode_id,
            "source_group": episode.source_group,
            "split": episode.split,
            "question": episode.question,
            "local_view_id": local_view_id(episode),
            "local_source": str(Path(episode.local_image).resolve()),
            "views": {v.id: str(Path(v.image).resolve()) for v in episode.collaborators},
            "contract": public_contract(parsed),
            "resolved_local_boxes": deepcopy(parsed["local_boxes"]),
        }

    def _choose(
        self,
        folder,
        name,
        role,
        source,
        candidates,
        references,
        context,
        meta,
        *,
        candidate_crops=None,
        candidate_geometry=None,
        save_progress=True,
    ):
        if not candidates:
            raise ValueError("no feasible candidates for " + name)
        if candidate_crops is not None and set(candidate_crops) != set(candidates):
            raise ValueError("candidate crop inventory differs from legal IDs")
        if candidate_geometry is not None and set(candidate_geometry) != set(candidates):
            raise ValueError("candidate geometry inventory differs from legal IDs")
        inputs = folder / "selector-inputs"
        content, files = [], []
        view = _selector_view(source)
        references = [(label, _selector_view(pixels)) for label, pixels in references]
        canonical_ids = {key: key for key in candidates}
        if self.image_binding:
            prefix = _CANDIDATE_PREFIXES[role]
            canonical_ids = {prefix + key: key for key in candidates}
            candidates = {prefix + key: box for key, box in candidates.items()}
            if candidate_crops is not None:
                candidate_crops = {prefix + key: pixels for key, pixels in candidate_crops.items()}
            if candidate_geometry is not None:
                candidate_geometry = {
                    prefix + key: geometry for key, geometry in candidate_geometry.items()
                }
            source_label = _SOURCE_LABELS[role]
            images = self._references(references) + [
                (source_label, _label_outside(view, source_label)),
                (
                    prefix + "CANDIDATE_CROPS",
                    _bound_candidate_sheet(source, candidates, candidate_crops),
                ),
            ]
        else:
            images = list(references) + [
                ("FULL SOURCE", view),
                ("FULL SOURCE GRID (coordinate aid only)", grid_image(view)),
                (
                    "CANDIDATE CROPS with printed IDs",
                    candidate_sheet(source, candidates)
                    if candidate_crops is None
                    else _bound_candidate_sheet(source, candidates, candidate_crops),
                ),
            ]
        for index, (label, pixels) in enumerate(images):
            path = inputs / f"{name}-{index}.png"
            save_image(path, pixels)
            files.append(str(path))
            content += [text(label), image_part(path)]
        actual = {
            **context,
            "selection_task": role,
            "candidates": candidate_geometry
            if candidate_geometry is not None
            else {key: box.public() for key, box in candidates.items()},
        }
        if role == "remote":
            prompt = ORIGINAL_PROMPT.format(request=context["request"])
            example = ORIGINAL_EXAMPLE
        else:
            prompt = DONOR_PROMPT.format(
                evidence_role=context["evidence_role"], source_rule=SOURCE_RULES[role]
            )
            example = DONOR_EXAMPLE
        if self.image_binding:
            prompt = (
                "Image headers identify each source, reference and candidate. "
                "Assess the pixels within the candidate's labelled region.\n" + prompt
            )
        content.append(
            text(prompt + "\n" + example + "\n\nActual data:\n" + canonical_json(actual))
        )
        schema = choice_schema(candidates, role)
        payload = evidence_payload(content, 256)
        payload.update(
            temperature=0,
            top_p=1,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "multi_region_choice", "strict": True, "schema": schema},
            },
        )
        write_json(inputs / f"{name}-context.json", actual)
        # Group-qualified: same-step question groups run concurrently and each
        # numbers its selections from 1, so the bare folder name is ambiguous.
        # Replacement (donor) selections are admitted before remaining original
        # selections: they unblock a finished trajectory's frozen scoring, so
        # scores can be read while the selector is still busy. Order only.
        response, call_record = self.client.complete_with_record(
            call_stage_prefix(folder) + "select-" + name,
            payload,
            priority=1 if role == "remote" else 0,
        )
        reply = parse_choice(response, candidates, role)
        box = candidates[reply["choice"]]
        meta["selections"][name] = {
            **reply,
            "rectangle": box.public(),
            "canonical_candidate_id": canonical_ids[reply["choice"]],
            "image_binding": self.image_binding,
            "candidate_count": len(candidates),
            "image_files": files,
            "call": call_record["folder"],
            "response_contract": "think_subject_choice_v1"
            if role == "remote"
            else "think_features_choice_v1",
            "self_description_is_model_claim": True,
            "used_as_acceptance_gate": False,
        }
        if save_progress:
            write_json(folder / "selection-progress.json", meta["selections"])
        return box

    def retrieve_original(self, episode, parsed):
        with self._count_lock:
            self.selection_count += 1
            number = self.selection_count
        folder = (self.root / f"selection-{number}").resolve()
        folder.mkdir(parents=True, exist_ok=False)
        local_source = load_image(episode.local_image)
        local_boxes = [Rect.parse(box) for box in parsed["local_boxes"]]
        local_crops = [crop(local_source, box) for box in local_boxes]
        save_image(folder / "local-source.png", local_source)
        paths = []
        for i, pixels in enumerate(local_crops):
            path = folder / f"V0-local-{i}.png"
            save_image(path, pixels)
            paths.append(str(path))
        binding = self._binding(episode, parsed)
        meta = {
            "region_folder": str(folder),
            "protocol": PROTOCOL_VERSION,
            "source_binding": binding,
            "local_ids": list(parsed["local_ids"]),
            "local_boxes": [box.public() for box in local_boxes],
            "local_cells": sum(box.blocks for box in local_boxes),
            "local_policy_selected": True,
            "no_collaboration": parsed["no_collaboration"],
            "selector_visual_config": {
                "image_binding": self.image_binding,
                "geometry_profile": self.geometry_profile,
                "local_reference_layout": "native_spatial_composite",
                "whole_image_view_max_pixels": SELECTOR_VIEW_MAX_PIXELS,
            },
            "original_local_paths": paths,
            "selections": {},
            "semantic_reviews": {},
            "semantic_review_performed": False,
            "semantic_certificate": False,
            "api_expected_logical_calls": 0 if parsed["no_collaboration"] else 4,
            "final_crop_audit": {
                "status": "not_applicable_no_collaboration"
                if parsed["no_collaboration"]
                else "removed_by_protocol",
                "audit_only": True,
                "used_for_reward": False,
            },
        }
        remote_source, remote_crop = None, None
        if not parsed["no_collaboration"]:
            remote_view = next(v for v in episode.collaborators if v.id == parsed["collaborator"])
            remote_source = load_image(remote_view.image)
            save_image(folder / "remote-source.png", remote_source)
            candidates = feasible_originals(
                remote_candidates(parsed["budget"], self.geometry_profile)
            )
            from collab_vlm.research_plan.view_identity import local_view_id

            context = {
                "request": parsed["request"],
                "missing_information": parsed["missing_information"],
                "local_view_id": local_view_id(episode),
                "collaborator_view_id": parsed["collaborator"],
                "question_projected": False,
            }
            box = self._choose(
                folder,
                "remote",
                "remote",
                remote_source,
                candidates,
                [
                    (
                        "SELECTED LOCAL EVIDENCE COMPOSITE",
                        _reference_sheet(local_crops, parsed["local_boxes"]),
                    )
                ],
                context,
                meta,
            )
            remote_crop = crop(remote_source, box)
            path = folder / "V0-remote.png"
            save_image(path, remote_crop)
            meta.update(
                remote_box=box.public(),
                remote_cells=box.blocks,
                original_remote_path=str(path),
                remote_budget_independent_of_local_area=True,
                remote_original_donor_feasibility="same-shape disjoint donor exists in bank",
            )
        else:
            meta.update(
                remote_box=None,
                remote_cells=0,
                original_remote_path=None,
                controls_valid=None,
                controls_status="not_applicable_no_collaboration",
            )
        write_json(folder / "original.json", meta)
        self.originals[str(folder)] = (
            deepcopy(binding),
            local_source.copy(),
            None if remote_source is None else remote_source.copy(),
            deepcopy(local_crops),
            None if remote_crop is None else remote_crop.copy(),
            deepcopy(meta),
        )
        return local_crops, remote_crop, meta

    def complete_replacements(self, episode, parsed, locals, remote, meta):
        folder = Path(meta["region_folder"])
        binding, local_source, remote_source, saved_locals, saved_remote, saved_meta = (
            self.originals[str(folder)]
        )
        if (
            binding != self._binding(episode, parsed)
            or meta != saved_meta
            or len(locals) != len(saved_locals)
            or any(not np.array_equal(a, b) for a, b in zip(locals, saved_locals))
            or not np.array_equal(remote, saved_remote)
            or not np.array_equal(load_image(episode.local_image), local_source)
        ):
            raise ValueError("committed original evidence or source binding changed")
        if parsed["no_collaboration"]:
            return {"original": (deepcopy(locals), None)}, deepcopy(meta)
        remote_view = next(v for v in episode.collaborators if v.id == parsed["collaborator"])
        if not np.array_equal(load_image(remote_view.image), remote_source):
            raise ValueError("committed collaborator source pixels changed")
        meta = deepcopy(meta)
        # evidence_role is the policy's own pre-answer public text: a model
        # claim, not certified truth. Remote donors use request/missing_information.
        from collab_vlm.research_plan.view_identity import local_view_id

        context = {
            "evidence_role": "%s (missing: %s)"
            % (parsed["request"], parsed["missing_information"]),
            "request": parsed["request"],
            "missing_information": parsed["missing_information"],
            "local_view_id": local_view_id(episode),
            "collaborator_view_id": parsed["collaborator"],
            "evidence_role_source": "public_pre_answer_contract_model_claim",
            "question_projected": False,
        }
        boxes = parsed["local_boxes"]
        translations = local_donor_translations(parsed["local_ids"])
        candidates = {
            key: _shape_bounds(list(value["assignment"].values()))
            for key, value in translations.items()
        }
        candidate_crops = {
            key: _masked_shape_crop(local_source, list(value["assignment"].values()))
            for key, value in translations.items()
        }
        shape_context = {
            **context,
            "evidence_role": parsed["local_observation"],
            "evidence_role_source": "public_pre_answer_local_observation_model_claim",
            "all_local_rectangles": boxes,
            "selection_unit": "one translated copy of the entire connected local tile shape",
            "blank_pixels": "unselected cells inside each display frame contain no evidence",
            "feasible_candidate_count": len(candidates),
            "candidate_truncation": False,
        }
        remote_box = Rect.parse(meta["remote_box"])
        bank = remote_candidates(parsed["budget"], self.geometry_profile)
        same_candidates = {
            key: box
            for key, box in bank.items()
            if (box.w, box.h) == (remote_box.w, remote_box.h) and box.disjoint(remote_box)
        }
        references = [("REMOTE REFERENCE TO REPLACE", remote)]

        anchors = [(Path(episode.local_image).resolve(), local_source)] + [
            (Path(view.image).resolve(), load_image(view.image)) for view in episode.collaborators
        ]
        donor = None
        for other in self.episodes:
            if (
                other.split != "train"
                or other.episode_id == episode.episode_id
                or other.source_group == episode.source_group
            ):
                continue
            for view in other.collaborators:
                path, pixels = Path(view.image).resolve(), load_image(view.image)
                if all(
                    path != source and not np.array_equal(pixels, original)
                    for source, original in anchors
                ):
                    donor = other, view, pixels
                    break
            if donor is not None:
                break
        if donor is None:
            raise ValueError("no independent TRAIN cross-case source outside all anchors")
        other, view, cross_source = donor
        meta["cross_source_binding"] = {
            "episode_id": other.episode_id,
            "source_group": other.source_group,
            "split": other.split,
            "view_id": view.id,
            "source": str(Path(view.image).resolve()),
        }
        save_image(folder / "cross-source.png", cross_source)
        cross_candidates = {
            key: box for key, box in bank.items() if (box.w, box.h) == (remote_box.w, remote_box.h)
        }
        # Once V0 is committed, these three semantic selections do not use
        # one another's results. Keep their inputs/prompts unchanged and merge
        # their independent metadata in a fixed order after bounded I/O overlap.
        selections = [
            (
                "local_donor_shape",
                "local_donor",
                local_source,
                candidates,
                [("LOCAL REFERENCE TO REPLACE", _masked_shape_crop(local_source, boxes))],
                shape_context,
                {"candidate_crops": candidate_crops, "candidate_geometry": translations},
            ),
            ("same_case", "same_case", remote_source, same_candidates, references, context, {}),
            ("cross_case", "cross_case", cross_source, cross_candidates, references, context, {}),
        ]
        # OPTIMIZE(O-2): derive the pool width from the actual selection list
        # instead of a hard-coded 3. Behaviour is unchanged while len==3; the
        # constant can no longer silently diverge from `selections`.
        workers = min(len(selections), self.client.config["max_concurrency"])
        selected, first_error = {}, None
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="coview-donor") as pool:
            pending = []
            for name, role, source, choices, refs, task_context, options in selections:
                isolated_meta = {"selections": {}}
                future = pool.submit(
                    copy_context().run,
                    self._choose,
                    folder,
                    name,
                    role,
                    source,
                    choices,
                    refs,
                    task_context,
                    isolated_meta,
                    save_progress=False,
                    **options,
                )
                pending.append((name, future, isolated_meta))
            for name, future, isolated_meta in pending:
                try:
                    selected[name] = future.result()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                finally:
                    # Join every launched request and preserve completed choices
                    # even when another donor fails. No fallback crop is inserted.
                    meta["selections"].update(isolated_meta["selections"])
                    write_json(folder / "selection-progress.json", meta["selections"])
        if first_error is not None:
            raise first_error
        chosen_bounds = selected["local_donor_shape"]
        selected_key = next(key for key, box in candidates.items() if box == chosen_bounds)
        chosen_translation = translations[selected_key]
        donor_boxes_chosen = [chosen_translation["assignment"][key] for key in parsed["local_ids"]]
        donor_locals = [crop(local_source, Rect.parse(box)) for box in donor_boxes_chosen]
        meta["local_donor_translation"] = {
            "candidate_id": selected_key,
            "offset_cells": chosen_translation["offset_cells"],
            "same_shape": True,
            "joint_selection_calls": 1,
        }
        for i, (original_box, donor_box) in enumerate(zip(boxes, donor_boxes_chosen)):
            meta["selections"][f"local_donor_{i}"] = {
                **deepcopy(meta["selections"]["local_donor_shape"]),
                "rectangle": donor_box,
                "joint_selection": "local_donor_shape",
                "local_reference_id": parsed["local_ids"][i],
                "target_rectangle": original_box,
                "provenance_only": True,
            }
        same_box, cross_box = selected["same_case"], selected["cross_case"]
        same = crop(remote_source, same_box)
        cross = crop(cross_source, cross_box)
        conditions = {
            "original": (deepcopy(locals), remote.copy()),
            "local": (donor_locals, remote.copy()),
            "cross": (deepcopy(locals), cross),
            "same": (deepcopy(locals), same),
        }
        meta["condition_paths"] = {}
        for label, (local_pixels, remote_pixels) in conditions.items():
            local_paths = []
            for i, pixels in enumerate(local_pixels):
                path = folder / label / f"local-{i}.png"
                save_image(path, pixels)
                local_paths.append(str(path))
            remote_path = folder / label / "remote.png"
            save_image(remote_path, remote_pixels)
            meta["condition_paths"][label] = {"local": local_paths, "remote": str(remote_path)}
        dx, dy = chosen_translation["offset_cells"]
        translated_shape_valid = all(
            donor_box == {**target, "x": target["x"] + dx, "y": target["y"] + dy}
            and all(Rect.parse(donor_box).disjoint(Rect.parse(other)) for other in boxes)
            for target, donor_box in zip(boxes, donor_boxes_chosen)
        )
        audit = {
            "V1_shape_is_one_disjoint_translation": translated_shape_valid,
            "V1_each_local_changed": [
                not np.array_equal(a, b) for a, b in zip(locals, donor_locals)
            ],
            "V1_remote_unchanged": np.array_equal(remote, conditions["local"][1]),
            "V2_local_unchanged": all(
                np.array_equal(a, b) for a, b in zip(locals, conditions["cross"][0])
            ),
            "V2_remote_changed": not np.array_equal(remote, cross),
            "V3_local_unchanged": all(
                np.array_equal(a, b) for a, b in zip(locals, conditions["same"][0])
            ),
            "V3_remote_changed": not np.array_equal(remote, same),
            "all_replacement_shapes_match": all(
                a.shape == b.shape for a, b in zip(locals, donor_locals)
            )
            and remote.shape == cross.shape == same.shape,
            "original_preserved": all(np.array_equal(a, b) for a, b in zip(locals, saved_locals))
            and np.array_equal(remote, saved_remote),
        }
        pixel_valid = all(all(v) if isinstance(v, list) else v for v in audit.values())
        # No routine donor review is performed. controls_valid is therefore a
        # deterministic geometry/pixel/source eligibility result ONLY; an empty
        # review mapping is never read as a semantic pass.
        meta.update(
            local_donor_boxes=donor_boxes_chosen,
            same_case_box=same_box.public(),
            cross_case_box=cross_box.public(),
            pixel_audit=audit,
            controls_valid=bool(pixel_valid),
            controls_status="complete" if pixel_valid else "invalid_controls_unmeasured_reward",
            controls_validation_basis="geometry_pixels_source_eligibility_only",
            semantic_review_performed=False,
            semantic_certificate=False,
            semantic_uncertainty_roles=[],
        )
        write_json(folder / "conditions.json", meta)
        return conditions, meta
