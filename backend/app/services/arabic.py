import re

_DIACRITICS = re.compile(
    "[\u0610-\u061a"  # Arabic signs above
    "\u064b-\u065f"  # Arabic fathatan through wavy hamza below
    "\u0670"  # Arabic letter superscript alef
    "\u06d6-\u06dc"  # Arabic small ligatures
    "\u06df-\u06e4"  # Arabic small high signs
    "\u06e7-\u06e8"  # Arabic small high yeh/noon
    "\u06ea-\u06ed"  # Arabic small low signs
    "]"
)

def strip_diacritics(text: str) -> str:
    if not text:
        return ""

    return _DIACRITICS.sub("", text)
