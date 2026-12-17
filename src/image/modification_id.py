from enum import Enum
from typing import List


class ModificationID(Enum):

    BLUR = "blur"
    CROP = "crop"
    INSTAGRAM_POST = "instagram"
    LABEL = "label"
    OPACITY = "opacity"
    ORIGINAL = "original"


def modifications_name_concatenated(modifications: List[ModificationID]) -> str:
    """
        For a list like [BLUR, CROPPED, OPACITY], returns
        a string like blur_cropped_opacity. For a single
        modification, returns the modification value
    """
    mod_names = [mod.value for mod in modifications]
    mod_names.sort()
    return "_".join(mod_names)
