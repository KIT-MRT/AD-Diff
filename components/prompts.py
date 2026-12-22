# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

CLIP_FRIENDLY = """
    The following are the result of captioning two groups of images:

    {text}

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not talk about the caption, e.g., "caption with one word" and do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"

    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images (not captions) in group A compared to group B. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
"""

_VLM_PROMPT_FULL_IMAGE = """
    This image contains two groups of images. 20 images from Group A are shown in the first two rows, while 20 images from Group B are shown in the last two rows.

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in group A compared to group B. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
"""

# Keyed like CAPTIONING_PROMPT: "<context_mode>_patch" for the benchmark's own object-centered
# patches (where the centered/red_bbox/no_context-patch-specific claims below are actually true of
# the images), plus a "full_image" entry for anything else (e.g. the web-scraped split). Use
# get_context_prompt() with is_benchmark_patch, not a bare context_mode lookup.
VLM_PROMPT = {"full_image": _VLM_PROMPT_FULL_IMAGE,
    "no_context_patch": """
    This image contains two groups of images. 20 images from Group A are shown in the first two rows, while 20 images from Group B are shown in the last two rows.

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in group A compared to group B. These images are tight crops around a single object with little to no surrounding scene visible. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
""",
    "centered_patch": """
    This image contains two groups of images. 20 images from Group A are shown in the first two rows, while 20 images from Group B are shown in the last two rows.

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in group A compared to group B. The object of interest is centered in each image. Ignore blacked-out regions. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
""",
    "red_bbox_patch": """
    This image contains two groups of images. 20 images from Group A are shown in the first two rows, while 20 images from Group B are shown in the last two rows.

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in group A compared to group B. The object of interest is highlighted with a red bounding box in each image. This annotated object may be heavily occluded, with a different, larger object in the foreground -- if so, that foreground object is NOT the one to describe; describe the annotated object itself, even if only partially visible. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
"""}


VLM_SYSTEM_PROMPT = """
    You are an expert data scientist helping another machine learning researcher analyze two groups of images (Group A and Group B). Your task is to identify and summarize the major differences between these two groups of images based on their content.
    Provide concise and clear captions that capture the key concepts that distinguish Group A from Group B.

    Come up with 10 distinct concepts that are more likely to be true for Group A compared to Group B. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"
    * "a joyful atmosphere"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
"""

VLM_USER_PROMPT_GROUP_1 = """
    These are the images from Group A:
"""
VLM_USER_PROMPT_GROUP_2 = """
    These are the images from Group B:
"""
# See VLM_PROMPT above for why this is "<context_mode>_patch" + "full_image" rather than bare
# context_mode.
VLM_USER_PROMPT_RESPONSE = {"full_image": """
    Again, based on the two groups of images (Group A and Group B) from the above, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in Group A compared to Group B. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.
    Your response:
""",
    "no_context_patch": """
    Again, based on the two groups of images (Group A and Group B) from the above, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in Group A compared to Group B. These images are tight crops around a single object with little to no surrounding scene visible. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.
    Your response:
""",
    "centered_patch": """
    Again, based on the two groups of images (Group A and Group B) from the above, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in Group A compared to Group B. The object of interest is centered in each image. Ignore blacked-out regions. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.
    Your response:
""",
    "red_bbox_patch": """
    Again, based on the two groups of images (Group A and Group B) from the above, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images in Group A compared to Group B. The object of interest is highlighted with a red bounding box in each image. This annotated object may be heavily occluded, with a different, larger object in the foreground -- if so, that foreground object is NOT the one to describe; describe the annotated object itself, even if only partially visible. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.
    Your response:
"""}

VLM_SYSTEM_PROMPT_ZEROSHOT = """
    You are an expert data scientist helping another machine learning researcher analyze two groups of images (Group A and Group B). Your task is to identify and summarize the major differences between these two groups of images based on their content.
    Provide concise and clear captions that capture the key concepts that distinguish Group A from Group B.

    Come up with 5 distinct concepts that are more likely to be true for Group A compared to Group B. Sort the concepts in order of importance, with the most distinctive differences listed first.
    Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"

    Do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"
"""

# The caption-based single-stage prompt: CLIP_FRIENDLY with exactly the same minimal edit that
# VLM_SYSTEM_PROMPT_ZEROSHOT is of VLM_SYSTEM_PROMPT -- (1) 5 concepts instead of 10 plus the
# sort-by-importance sentence copied verbatim from that prompt, (2) the "a joyful atmosphere" example
# dropped, as the ZEROSHOT prompt drops it -- and nothing else, so the prompt stays in the family the
# judge was validated on. The sorting is what makes the proposer self-ranking under NullRanker.
CLIP_FRIENDLY_ZEROSHOT = """
    The following are the result of captioning two groups of images:

    {text}

    I am a machine learning researcher trying to figure out the major differences between these two groups so I can better understand my data.

    Come up with 5 distinct concepts that are more likely to be true for Group A compared to Group B. Sort the concepts in order of importance, with the most distinctive differences listed first. Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction. For example:
    * "a dog next to a horse"
    * "a car in the rain"
    * "low quality"
    * "cars from a side view"
    * "people in a intricate dress"

    Do not talk about the caption, e.g., "caption with one word" and do not list more than one concept. The hypothesis should be a caption, so hypotheses like "more of ...", "presence of ...", "images with ..." are incorrect. Also do not enumerate possibilities within parentheses. Here are examples of bad outputs and their corrections:
    * INCORRECT: "various nature environments like lakes, forests, and mountains" CORRECTED: "nature"
    * INCORRECT: "images of household object (e.g. bowl, vacuum, lamp)" CORRECTED: "household objects"
    * INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
    * INCORRECT: "Different types of vehicles including cars, trucks, boats, and RVs" CORRECTED: "vehicles"
    * INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
    * INCORRECT: "More realistic images" CORRECTED: "realistic images"
    * INCORRECT: "Insects (cockroach, dragonfly, grasshopper)" CORRECTED: "insects"

    Again, I want to figure out what kind of distribution shift are there. List properties that hold more often for the images (not captions) in group A compared to group B. Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction. Your response:
"""


# Autointerpretation system prompt for naming ONE feature detector of a vision model from images, not a
# set difference: Group A = the images that activate the detector most strongly, Group B = images that do
# not activate it at all, so the question is what single concept the detector encodes (the same
# high-vs-zero contrast HypotheSAEs' text autointerpretation uses). Used by the HypotheSAEs image tier to
# name a neuron.
#
# Deliberately EXAMPLE-FREE: example captions (as in VLM_SYSTEM_PROMPT_ZEROSHOT) would put concrete
# content words in front of the model. The register rules those examples encode are stated in prose
# instead. No vocabulary word and no group name appears here.
AUTOINTERP_SYSTEM_PROMPT = """
    You are an expert data scientist helping another machine learning researcher interpret one feature detector of a vision model.

    The images in Group A all activate this feature detector very strongly. The images in Group B do not activate it at all. Both groups are drawn from the same pool of images, so the feature detector -- not the source of the images -- is the only thing that separates them.

    Name the single visual concept that the Group A images share and the Group B images lack.

    Answer with up to 5 candidate captions for that ONE concept, best first, as a list separated by bullet points "*". Every line must be a candidate name for the SAME concept, not five different concepts.

    Write each line as a short caption in the register a person would use to caption a photograph: a bare noun phrase naming what is visible. Do not write propositional phrasings such as "more of ...", "presence of ...", "images with ...", "the feature relates to ...". Do not enumerate possibilities inside parentheses -- give the general category instead. Do not describe the captions, the images as images, or the feature detector itself. Do not explain your reasoning.
"""

INVERSION_PROMPT = """The following statement describes what is characteristic of a REFERENCE set of images in a comparison against a TARGET set of images. Rewrite it into a statement describing the TARGET set instead, in the same short caption style.

Prefer a natural complementary category or opposite when one clearly exists. Examples:
* "children" REWRITTEN: "adults"
* "a clear sky" REWRITTEN: "an overcast sky"
* "scenes at night" REWRITTEN: "scenes in daylight"

Only when no natural complement exists, express reduced presence explicitly. Examples:
* "bicycles" REWRITTEN: "fewer bicycles"
* "a person carrying an umbrella" REWRITTEN: "no umbrellas"

Do not add any object, attribute, or qualifier that is neither present in the statement nor required by the complement, and do not change parts of the statement unrelated to the inversion. Respond with only the rewritten statement and nothing else.

Statement: "{hypothesis}"
Rewritten statement:"""

REGISTER_NORMALIZATION_PROMPT = """Rewrite the following statement into a short image caption describing visual content only, in the same style as these examples:
* INCORRECT: "Presence of baby animals" CORRECTED: "baby animals"
* INCORRECT: "Images involving interaction between humans and animals" CORRECTED: "interaction between humans and animals"
* INCORRECT: "mentions a vehicle with commercial branding" CORRECTED: "a vehicle with commercial branding"
* INCORRECT: "the feature relates to pedestrians carrying umbrellas" CORRECTED: "pedestrians carrying umbrellas"

Do not add any object, attribute, or qualifier that is not already present in the statement below, and do not drop any that are -- only change its grammatical form (e.g. from a description of presence/mention/relation into a bare caption-like noun phrase), never its meaning or specificity. Do not enumerate possibilities within parentheses. Respond with only the rewritten caption and nothing else.

Statement: "{hypothesis}"
Rewritten caption:"""

# Keyed by (context_mode + "_patch") for the benchmark's own object-centered patches, where the
# context_mode-specific claims below (tight crop, centered, annotated bbox) are actually true of the
# image on disk -- plus a separate "full_image" entry for anything that isn't one of those patches
# (the web-scraped split, or any non-benchmark image passed to main.py directly), where none of
# those claims hold and asserting one would misdescribe the image to the captioner. Use
# get_context_prompt() (serve/utils_general.py) with is_benchmark_patch to select the right key -- a
# bare context_mode string is not enough to distinguish "benchmark patch" from "full image" on its
# own, since both can carry the same context_mode value (see infer_context_mode_from_path).
CAPTIONING_PROMPT = {
    "full_image": "Describe this image in detail.",
    "no_context_patch": "Describe this image in detail. This is a tight crop around a single object with little to no surrounding scene visible.",
    "centered_patch": "Describe the object in the center of this image in detail. Ignore blacked-out regions.",
    "red_bbox_patch": "Describe the object inside the red bounding box in this image in detail. This annotated object may be heavily occluded, with a different, larger object in the foreground -- if so, that foreground object is NOT the one to describe; describe the annotated object itself, even if only partially visible.",
}


# ==================================================================================================
# The patch variants added in AD-Diff Bench v0.8.1 (components/patch_views.py).
# The registers below complete the 2x2 {clipped at the border, centred with black fill} x {no box, red box} of the
# enlarged crops and add three COORDINATE registers, in which the object is not marked in the image but given by its
# bounding box in a text right before the image (one box per image; IMAGE_BBOX_LABEL for the set-difference requests,
# CAPTION_BBOX_LABEL for a single-image caption). Coordinate prompts carry one placeholder, {coordinate_format}, filled
# by get_context_prompt() (patch_views.COORDINATE_FORMAT_DESCRIPTIONS); the box itself is never inside a prompt: with
# the box inside the caption prompt, Qwen3.8 grounded the object far less reliably than with a label before the image
# and the question after it.
# ==================================================================================================
_OCCLUSION_SENTENCE = ("This annotated object may be heavily occluded, with a different, larger object in the foreground -- "
                   "if so, that foreground object is NOT the one to describe; describe the annotated object itself, even "
                   "if only partially visible.")   # verbatim the sentence of the red_bbox entries above
_COORDS_SPEC = "({coordinate_format}, given as [x_min, y_min, x_max, y_max])"
_GROUP_CONTEXT = {
    # what the set-difference prompts say about the images, per register (cf. the centered/red_bbox sentences above)
    "centered_red_bbox": ("The object of interest is centered in each image and highlighted with a red bounding box. "
                          "Ignore blacked-out regions. " + _OCCLUSION_SENTENCE),
    "clipped": ("The object of interest is in the center of each image, unless it was close to the edge of the original "
                "camera image: there the crop is cut off at that edge and the object is off-center."),
    # With a whole frame the image is mostly scene, and without the last sentence the top hypothesis can describe the
    # background ("a person walking near a building with a blue tiled wall"), a faithful answer to "properties of the
    # images". The last sentence keeps the view object-centred.
    "bbox_coords_full_image": ("Each image is a full camera image of a driving scene. The object of interest in each image "
                               "is the one inside the bounding box stated right before that image " + _COORDS_SPEC + ". "
                               + _OCCLUSION_SENTENCE + " Describe the annotated object and its immediate surroundings, not "
                               "the rest of the scene."),
    # The full frame with the object's box PAINTED in by the client (views.proposer.paint_bbox, the paper's red box). The
    # same frame sentence and the same closing sentence as bbox_coords_full_image, so the two full-frame registers differ
    # only in how the object is marked.
    "red_bbox_full_image": ("Each image is a full camera image of a driving scene. The object of interest in each image is "
                            "highlighted with a red bounding box. " + _OCCLUSION_SENTENCE + " Describe the annotated object "
                            "and its immediate surroundings, not the rest of the scene."),
    "bbox_coords_clipped": ("Each image is a crop around the object of interest that also shows some of its surroundings. "
                            "The object of interest in each image is the one inside the bounding box stated right before "
                            "that image " + _COORDS_SPEC + ". " + _OCCLUSION_SENTENCE),
    "bbox_coords_centered": ("Each image is a crop centered on the object of interest; ignore blacked-out regions. The "
                             "object of interest in each image is the one inside the bounding box stated right before that "
                             "image " + _COORDS_SPEC + ". " + _OCCLUSION_SENTENCE),
}
_CENTERED_SENTENCE = "The object of interest is centered in each image. Ignore blacked-out regions."


def _with_group_context(template: str, register: str) -> str:
    assert template.count(_CENTERED_SENTENCE) == 1, "the centered_patch template changed; update _with_group_context"
    return template.replace(_CENTERED_SENTENCE, _GROUP_CONTEXT[register])


for _reg in _GROUP_CONTEXT:
    VLM_USER_PROMPT_RESPONSE[f"{_reg}_patch"] = _with_group_context(VLM_USER_PROMPT_RESPONSE["centered_patch"], _reg)
    if not _reg.startswith("bbox_coords_"):
        # VLM_PROMPT is the single-grid-image VLMProposer: one image, no place for one box per patch -> no coordinates
        VLM_PROMPT[f"{_reg}_patch"] = _with_group_context(VLM_PROMPT["centered_patch"], _reg)

CAPTIONING_PROMPT.update({
    "centered_red_bbox_patch": ("Describe the object inside the red bounding box in the center of this image in detail. "
                                "Ignore blacked-out regions. " + _OCCLUSION_SENTENCE),
    "clipped_patch": ("Describe the object in the center of this image in detail. If the object was close to the edge of "
                      "the original camera image, the crop is cut off at that edge and the object is off-center."),
    # these three follow the image; the box is CAPTION_BBOX_LABEL right before it (caption_dataset).
    "bbox_coords_full_image_patch": ("Describe the object inside the bounding box stated right before this image in detail "
                                     + _COORDS_SPEC + ". " + _OCCLUSION_SENTENCE),
    "bbox_coords_clipped_patch": ("This image is a crop around an object that also shows some of its surroundings. Describe "
                                  "the object inside the bounding box stated right before this image in detail " + _COORDS_SPEC
                                  + ". " + _OCCLUSION_SENTENCE),
    "bbox_coords_centered_patch": ("This image is a crop centered on an object; ignore blacked-out regions. Describe the "
                                   "object inside the bounding box stated right before this image in detail " + _COORDS_SPEC
                                   + ". " + _OCCLUSION_SENTENCE),
    # the full frame with the box painted in by the client.
    "red_bbox_full_image_patch": ("This image is a full camera image of a driving scene. Describe the object inside the red "
                                  "bounding box in detail. " + _OCCLUSION_SENTENCE),
})

# The text placed right before each image of a set-difference request in a coordinate register
# (VLMMultipleImageProposer; {group} is A or B, {index} counts from 1 within the group).
IMAGE_BBOX_LABEL = "Group {group}, image {index}: the object of interest is inside the bounding box {bbox}."
# The text placed right before the image of a single-image caption in a coordinate register (caption_dataset); the caption
# instruction (CAPTIONING_PROMPT's bbox_coords_* entry) follows the image, so the request has the shape of the set-difference
# requests above: label, image, question.
CAPTION_BBOX_LABEL = "The object of interest is inside the bounding box {bbox}."


FEATURE_PROMPT = "Describe this image in 1-3 words."

# ---- crop captioning: the ProtoSim adapter (external/ProtoSim/addiff_proposer.py) -----------------------------------
# CROP_PROMPT is ProtoSim's caption prompt (the adapter keeps the name as an alias). It is inside every ProtoSim caption
# request, so a whitespace change would silently change the prompt and fork the VLM cache: its bytes are pinned by
# tests/test_protosim_separate_crops.py.
CROP_PROMPT = (
    "Each tile is a close-up crop of a region that strongly activates the same visual concept "
    "detector.\n\nWhat single visual concept do these crops have in common?\n\n"
    "Answer with one short noun phrase of at most 6 words, naming the concept itself. "
    "No explanation, no preamble, no bullet points, no markdown."
)
# The same question for `crop_layout: separate`: the crops go to the VLM as separate images at their
# native resolution instead of as 128 px tiles of one montage. Only the first clause differs ("Each tile is" ->
# "Each of the following images is"); the answer constraints are identical, so the two layouts differ in delivery only.
CROP_PROMPT_SEPARATE = (
    "Each of the following images is a close-up crop of a region that strongly activates the same visual concept "
    "detector.\n\nWhat single visual concept do these crops have in common?\n\n"
    "Answer with one short noun phrase of at most 6 words, naming the concept itself. "
    "No explanation, no preamble, no bullet points, no markdown."
)
CROP_LAYOUTS = ("montage", "separate")

# Two groups of SEPARATE crops (crop_layout: separate + ProtoSim `both_grids`). Phrased after the AD-Diff VLM
# proposer's prompts (VLM_USER_PROMPT_GROUP_1 / _GROUP_2 / VLM_USER_PROMPT_RESPONSE: "These are the images from
# Group A:", "Again, based on the two groups ... hold more often for the images in Group A compared to Group B"), with
# the crop captioner's answer constraint (ONE concept: one caption per prototype). Sent as
# get_vlm_output(A crops, CROP_GROUP_A_PROMPT, images2=B crops, prompt2=CROP_GROUP_B_PROMPT,
# prompt3=CROP_GROUPS_RESPONSE_PROMPT).
CROP_GROUP_A_PROMPT = """
    These are close-up crops of regions from the images of Group A:
"""

CROP_GROUP_B_PROMPT = """
    These are close-up crops of comparable regions from the images of Group B:
"""

CROP_GROUPS_RESPONSE_PROMPT = """
    Again, based on the two groups of crops (Group A and Group B) from the above, I want to figure out what distinguishes the regions in Group A from those in Group B. Name the single visual concept that holds more often for the crops in Group A compared to Group B. Answer with one short noun phrase of at most 6 words, naming the concept itself. No explanation, no preamble, no bullet points, no markdown.
    Your response:
"""

# --------------------------------------------------------------------------------------------------
# The single-stage arms' null- and multi-difference prompts (components/difference_modes.py). Each is its single-mode
# prompt above with exactly the sentences below replaced, so everything else -- the examples, the INCORRECT/CORRECTED
# pairs, the register sentences -- is word for word the prompt the judge was validated on. _mode_prompt refuses a
# sentence that is not in the prompt exactly once, so an edit of a base prompt cannot silently leave a mode prompt
# half-edited. At the END of the module, after the v0.8.1 registers are added to VLM_USER_PROMPT_RESPONSE, so its mode
# variants have every register the single-mode prompt has.
# --------------------------------------------------------------------------------------------------
NO_DIFFERENCE_ANSWER = "NO DIFFERENCE"     # the null-mode answer the grammar allows and the proposers parse as an empty list


def _mode_prompt(base, replacements):
    """base (a prompt string, or a register dict of them) with each (old, new) sentence replaced exactly once."""
    if isinstance(base, dict):
        return {k: _mode_prompt(v, replacements) for k, v in base.items()}
    for old, new in replacements:
        if base.count(old) != 1:
            raise ValueError(f"mode prompt: {old[:60]!r} occurs {base.count(old)} times in its base prompt, not once")
        base = base.replace(old, new)
    return base


_ZS_ASK = ("Come up with 5 distinct concepts that are more likely to be true for Group A compared to Group B. Sort the concepts in "
           "order of importance, with the most distinctive differences listed first.")
_ZS_FMT = 'Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction.'
_NULL_ASK = (_ZS_ASK + " Group A and Group B may also not differ at all, both drawn from the same distribution: if no concept is "
             "more likely to be true for Group A than for Group B, do not make one up, and answer with exactly "
             f"{NO_DIFFERENCE_ANSWER} instead of a list.")
_NULL_FMT = (f'Otherwise, please write a list of captions (separated by bullet points "*"). Answer with the list or '
             f"{NO_DIFFERENCE_ANSWER} only, no introduction.")
_MULTI_ASK = ("Group A and Group B differ in more than one way. Come up with one concept for each distinct difference: concepts "
              "that are more likely to be true for Group A compared to Group B, each describing a different difference. Never "
              "write two concepts for the same difference (no rewording, synonym, subset or superset of a concept already "
              "listed). Write as many concepts as there are distinct differences, at most 25, and stop when no further "
              "difference remains. Sort the concepts by confidence, with the differences you are most certain of listed first.")
_RESP_ASK = "List properties that hold more often for the images in Group A compared to Group B."
_RESP_FMT = 'Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.'
_RESP_NULL_FMT = f'Answer with a list (separated by bullet points "*") or with {NO_DIFFERENCE_ANSWER} only, no introduction.'
_CAP_ASK = "List properties that hold more often for the images (not captions) in group A compared to group B."

VLM_SYSTEM_PROMPT_ZEROSHOT_NULL = _mode_prompt(VLM_SYSTEM_PROMPT_ZEROSHOT, [(_ZS_ASK, _NULL_ASK), (_ZS_FMT, _NULL_FMT)])
VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI = _mode_prompt(VLM_SYSTEM_PROMPT_ZEROSHOT, [(_ZS_ASK, _MULTI_ASK)])
VLM_USER_PROMPT_RESPONSE_NULL = _mode_prompt(VLM_USER_PROMPT_RESPONSE, [
    (_RESP_ASK, _RESP_ASK[:-1] + f", or answer {NO_DIFFERENCE_ANSWER} if there is none."), (_RESP_FMT, _RESP_NULL_FMT)])
VLM_USER_PROMPT_RESPONSE_MULTI = _mode_prompt(VLM_USER_PROMPT_RESPONSE, [
    (_RESP_ASK, "List the distinct differences: for each one, a property that holds more often for the images in Group A compared "
                "to Group B, each difference only once, as many as there are (at most 25), the most certain first.")])
CLIP_FRIENDLY_ZEROSHOT_NULL = _mode_prompt(CLIP_FRIENDLY_ZEROSHOT, [
    (_ZS_ASK + " " + _ZS_FMT, _NULL_ASK + " " + _NULL_FMT),
    (_CAP_ASK, _CAP_ASK[:-1] + f", or answer {NO_DIFFERENCE_ANSWER} if there is none."), (_RESP_FMT, _RESP_NULL_FMT)])
CLIP_FRIENDLY_ZEROSHOT_MULTI = _mode_prompt(CLIP_FRIENDLY_ZEROSHOT, [
    (_ZS_ASK, _MULTI_ASK),
    (_CAP_ASK, "List the distinct differences: for each one, a property that holds more often for the images (not captions) in "
               "group A compared to group B, each difference only once, as many as there are (at most 25), the most certain first.")])


# The SHORT variant of the two-stage proposers' prompts -- image-based (VLM_SYSTEM_PROMPT + VLM_USER_PROMPT_RESPONSE) and
# caption-based (CLIP_FRIENDLY) -- asking for concepts of 1-3 words, as the feature-based proposer's FEATURE_PROMPT
# ("Describe this image in 1-3 words.") does. Why: Qwen3.8's two-stage proposers tend to propose longer, more specific
# variants of the right concept, which the ranker can put first and the judge scores as partial matches. The sentence
# below goes right before the LAST "Answer with the list only, no introduction." (the final ask), and the example
# captions of 4-5 words are shortened to 1-3 words (including the one 5-word CORRECTED example). Everything else is the
# parent prompt verbatim: built from it by exact replacements, each of which must match exactly once (fail at import
# otherwise). The parents are unchanged, so the variants are their own cache population.
SHORT_CONCEPTS_SENTENCE = "Keep each concept short: 1-3 words."
_SHORT_EXAMPLES = (
    ('* "a dog next to a horse"', '* "dog and horse"'),
    ('* "a car in the rain"', '* "car in rain"'),
    ('* "cars from a side view"', '* "side-view cars"'),
    ('* "people in a intricate dress"', '* "intricate dresses"'),
    ('CORRECTED: "interaction between humans and animals"', 'CORRECTED: "human-animal interaction"'),
)
_LIST_ONLY = "Answer with the list only, no introduction."


def _short_examples(text: str, where: str) -> str:
    for old, new in _SHORT_EXAMPLES:
        if text.count(old) != 1:
            raise RuntimeError(f"short prompt variant: {where} holds {text.count(old)} copies of {old!r}, expected exactly 1")
        text = text.replace(old, new)
    return text


def _short_ask(text: str, where: str) -> str:
    i = text.rfind(_LIST_ONLY)
    if i < 0 or SHORT_CONCEPTS_SENTENCE in text:
        raise RuntimeError(f"short prompt variant: {where} has no {_LIST_ONLY!r} to put the length sentence before (or already has it)")
    return text[:i] + SHORT_CONCEPTS_SENTENCE + " " + text[i:]


VLM_SYSTEM_PROMPT_SHORT = _short_examples(VLM_SYSTEM_PROMPT, "VLM_SYSTEM_PROMPT")
VLM_USER_PROMPT_RESPONSE_SHORT = {k: _short_ask(v, f"VLM_USER_PROMPT_RESPONSE[{k!r}]") for k, v in VLM_USER_PROMPT_RESPONSE.items()}
CLIP_FRIENDLY_SHORT = _short_ask(_short_examples(CLIP_FRIENDLY, "CLIP_FRIENDLY"), "CLIP_FRIENDLY")


# --------------------------------------------------------------------------------------------------
# The caption-based single-stage prompt of the arms that caption every image of both sets (the "max-caption" arms), told
# that the difference can be very sparse: with all captions in one prompt, the captions showing the difference may be a
# small minority. The arms with 100 + 100 captions keep CLIP_FRIENDLY_ZEROSHOT. CLIP_FRIENDLY_ZEROSHOT with exactly one
# sentence added after the researcher's sentence; nothing else changes.
# --------------------------------------------------------------------------------------------------
SPARSE_DIFFERENCE_NOTE = ("The difference between the two groups can be very sparse: it may show in only a few of the captions of "
                          "Group A, while most captions of both groups describe similar content.")
_SPARSE_ANCHOR = ("I am a machine learning researcher trying to figure out the major differences between these two groups so I "
                  "can better understand my data.")
if CLIP_FRIENDLY_ZEROSHOT.count(_SPARSE_ANCHOR) != 1:
    raise RuntimeError("CLIP_FRIENDLY_ZEROSHOT_SPARSE: the anchor sentence is not in CLIP_FRIENDLY_ZEROSHOT exactly once")
CLIP_FRIENDLY_ZEROSHOT_SPARSE = CLIP_FRIENDLY_ZEROSHOT.replace(_SPARSE_ANCHOR, _SPARSE_ANCHOR + " " + SPARSE_DIFFERENCE_NOTE)
