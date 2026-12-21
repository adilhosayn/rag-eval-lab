import re

STOP = set("""a an the is are was were be been to of and or in on at for by with from as it this that these those
do does did can could would will shall should may might must i me my we our you your they their he she his her
what which who whom when where why how much many if than then there here into about after before up down over
under again get got has have had not no yes""".split())
WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def stem(w: str) -> str:
    for suf in ("ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def terms(text: str) -> list[str]:
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOP]


def sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        para = para.strip().lstrip("#").strip()
        if para:
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", para) if s.strip()]
    return out
