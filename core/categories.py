"""Stable annotation category keys and appearance-based brood labels."""

BASE_CATEGORIES = ('bee', 'hive', 'chamber', 'pollen')
STANDARD_BROOD_CATEGORIES = ('brood_early', 'brood_early_middle', 'brood_middle',
                             'brood_middle_late', 'brood_late')
# Menus, toolbars and documentation show queen brood in stage order.
QUEEN_BROOD_CATEGORIES = ('queen_brood_early', 'queen_brood_early_middle', 'queen_brood_middle',
                          'queen_brood_middle_late', 'queen_brood_late')
# Stored and model order: stages are appended in the order they were added, so saved category
# IDs, brood model class indices and existing checkpoints keep their numbers.
_FIRST_QUEEN_BROOD = ('queen_brood_middle', 'queen_brood_middle_late', 'queen_brood_late')
_ADDED_QUEEN_BROOD = ('queen_brood_early', 'queen_brood_early_middle')
BROOD_CATEGORIES = STANDARD_BROOD_CATEGORIES + _FIRST_QUEEN_BROOD + _ADDED_QUEEN_BROOD
# Earlier brood checkpoints: eight classes (queen brood from larvae on) and five (no queen brood).
LEGACY_BROOD_MODEL_CATEGORIES = (STANDARD_BROOD_CATEGORIES + _FIRST_QUEEN_BROOD, STANDARD_BROOD_CATEGORIES)
# "Not Clear": brood whose stage the annotator cannot make out. An annotation label only, never a
# brood model class: training_categories('brood') leaves it out, and brood training paints its pixels
# neutral grey in the training images, so they are taught neither as brood nor as background.
UNCLEAR_BROOD = 'brood_unclear'
# Every brood label an annotator can choose: the model's stages plus Not Clear.
BROOD_ANNOTATION_CATEGORIES = BROOD_CATEGORIES + (UNCLEAR_BROOD,)
# The Brood menu, toolbar group and assigned Brood task: ordinary stages, then Not Clear.
BROOD_GROUP_CATEGORIES = STANDARD_BROOD_CATEGORIES + (UNCLEAR_BROOD,)
# Append new categories so existing project/COCO category IDs remain stable.
CATEGORIES = (BASE_CATEGORIES + STANDARD_BROOD_CATEGORIES + _FIRST_QUEEN_BROOD + ('nectar',) + _ADDED_QUEEN_BROOD
              + (UNCLEAR_BROOD,))
# The same categories in the order people read them.
DISPLAY_CATEGORIES = BASE_CATEGORIES + BROOD_GROUP_CATEGORIES + QUEEN_BROOD_CATEGORIES + ('nectar',)
BROOD_MODEL_LABEL = f'Brood ({len(BROOD_CATEGORIES)} appearance classes)'
CATEGORY_MENU_GROUPS = ((None, BASE_CATEGORIES + ('nectar',)), ('Brood', BROOD_GROUP_CATEGORIES),
                        ('Queen brood', QUEEN_BROOD_CATEGORIES))
BROOD_SHORT_LABELS = {
    'brood_early': 'Early', 'brood_early_middle': 'Early/Mid', 'brood_middle': 'Middle',
    'brood_middle_late': 'Mid/Late', 'brood_late': 'Late', 'brood_unclear': 'Not Clear',
    'queen_brood_early': 'Queen Early', 'queen_brood_early_middle': 'Queen Early/Mid',
    'queen_brood_middle': 'Queen Mid', 'queen_brood_middle_late': 'Queen Mid/Late',
    'queen_brood_late': 'Queen Late',
}
CATEGORY_LABELS = {
    'bee': 'Bee', 'hive': 'Hive', 'chamber': 'Chamber', 'pollen': 'Pollen',
    'brood_early': 'Early brood: eggs',
    'brood_early_middle': 'Uncertain: eggs to larvae',
    'brood_middle': 'Middle brood: larvae',
    'brood_middle_late': 'Uncertain: larvae to pupae',
    'brood_late': 'Late brood: pupae',
    'brood_unclear': 'Brood: Not Clear',
    'queen_brood_early': 'Queen brood: eggs',
    'queen_brood_early_middle': 'Queen brood uncertain: eggs to larvae',
    'queen_brood_middle': 'Queen brood: larvae',
    'queen_brood_middle_late': 'Queen brood uncertain: larvae to pupae',
    'queen_brood_late': 'Queen brood: pupae',
    'nectar': 'Nectar source',
}
BROOD_DESCRIPTIONS = {
    'brood_early': 'Eggs',
    'brood_early_middle': 'Late-stage eggs to early-stage larvae',
    'brood_middle': 'Larvae',
    'brood_middle_late': 'Late-stage larvae to early-stage pupae',
    'brood_late': 'Pupae',
    'brood_unclear': 'Brood whose stage cannot be made out. Annotation only: '
                     'brood model training greys it out instead of learning it.',
    'queen_brood_early': 'Visually identified queen brood: eggs',
    'queen_brood_early_middle': 'Visually identified queen brood: late-stage eggs to early-stage larvae',
    'queen_brood_middle': 'Visually identified queen brood: larvae',
    'queen_brood_middle_late': 'Visually identified queen brood: late-stage larvae to early-stage pupae',
    'queen_brood_late': 'Visually identified queen brood: pupae',
}
CATEGORY_COLORS = {
    'chamber': (255, 0, 0), 'hive': (255, 255, 0), 'pollen': (255, 165, 0),
    'brood_early': (80, 205, 235), 'brood_early_middle': (90, 170, 125),
    'brood_middle': (65, 190, 80), 'brood_middle_late': (195, 130, 190),
    'brood_late': (210, 85, 165),
    'brood_unclear': (175, 175, 175),
    'queen_brood_early': (165, 185, 255),
    'queen_brood_early_middle': (25, 60, 160),
    'queen_brood_middle': (35, 120, 245),
    'queen_brood_middle_late': (155, 90, 235),
    'queen_brood_late': (245, 80, 100),
    'nectar': (0, 180, 160),
}
# Categories a video can store once for all its frames, one mask PNG each
# (video_annotations_<category>.png). Hive and brood are shared only in projects whose hive is
# shared; core.annotation_scope.frame_categories decides per project.
SHARED_MASK_CATEGORIES = ('chamber', 'hive', 'pollen') + BROOD_ANNOTATION_CATEGORIES
# Preserve the old compositing order. The combined image is only a display view.
MASK_CATEGORIES = ('bee', 'chamber', 'hive', 'pollen', 'nectar') + BROOD_ANNOTATION_CATEGORIES
MASK_ATTRIBUTES = tuple((category, f'{category}_mask') for category in MASK_CATEGORIES)

# Keep existing saved-map values, including unresolved=7, unchanged.
BROOD_UNRESOLVED_LABEL = 7
BROOD_MAP_LABELS = {
    'brood_early': 2, 'brood_early_middle': 3, 'brood_middle': 4, 'brood_middle_late': 5, 'brood_late': 6,
    'queen_brood_middle': 8, 'queen_brood_middle_late': 9, 'queen_brood_late': 10,
    'queen_brood_early': 11, 'queen_brood_early_middle': 12,
}

assert set(CATEGORIES) == set(DISPLAY_CATEGORIES) == set(CATEGORY_LABELS)
assert set(BROOD_CATEGORIES) == set(QUEEN_BROOD_CATEGORIES + STANDARD_BROOD_CATEGORIES) == set(BROOD_MAP_LABELS)
assert set(BROOD_ANNOTATION_CATEGORIES) == set(BROOD_GROUP_CATEGORIES + QUEEN_BROOD_CATEGORIES) \
    == set(BROOD_SHORT_LABELS) == set(BROOD_DESCRIPTIONS)


def category_label(category):
    return CATEGORY_LABELS.get(category, category)


def training_categories(model_type):
    if model_type == 'brood':
        return BROOD_CATEGORIES
    if model_type in CATEGORIES:
        return (model_type,)
    raise ValueError(f'Unknown model_type {model_type!r}')
