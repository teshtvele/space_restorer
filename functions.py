# functions.py
import re
from typing import List, Tuple, Set, Iterable
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from tqdm import tqdm
import pandas as pd

# Импортируем константы из отдельного файла
from constants import (
    RUS_VOWELS, RUS_LETTERS, LAT_LETTERS, DIGITS,
    PUNCT_NO_SPACE_BEFORE, PUNCT_SPACE_AFTER, DASHES, PUNCT,
    BRANDS_SORTED, RE_NUM_UNITS, RE_LET_DIG, RE_DIG_LET,
    RE_GPU, RE_IPHONE, RE_LG_NUM, RE_PS, RE_XBOX_SERIES
)

def ctype(ch: str) -> str:
    """Определяет тип символа (русский, латинский, цифра или другой)."""
    if ch in RUS_LETTERS: return "RU"
    if ch in LAT_LETTERS: return "EN"
    if ch in DIGITS:      return "DG"
    return "OT"

def is_vowel(ch: str) -> int:
    """Проверяет, является ли символ русской гласной."""
    return int(ch in RUS_VOWELS)

def feats_for_boundary(s: str, i: int) -> dict:
    """
    Генерирует признаки для границы между символами s[i] и s[i+1].
    Использует ограниченный контекст (s[i-1] и s[i+2]) и базовые признаки.
    """
    n = len(s)
    left, right = s[i], s[i+1]
    f = {
        "bigram": left + "|" + right,
        "lt": ctype(left),
        "rt": ctype(right),
        "type_change": int(ctype(left) != ctype(right)),
        "case_change": int(left.isupper() != right.isupper()),
        "digit_to_alpha": int(left in DIGITS and right not in DIGITS),
        "alpha_to_digit": int(left not in DIGITS and right in DIGITS),
        "vowel_to_cons": int(is_vowel(left) and (right in RUS_LETTERS and not is_vowel(right))),
        "cons_to_vowel": int((left in RUS_LETTERS and not is_vowel(left)) and is_vowel(right)),

        "c-1": s[i-1] if i > 0 else "<BOS>",
        "c1": s[i+2] if i+2 < n else "<EOS>",
        
        "lt_rt_types": ctype(left) + "_" + ctype(right),
        "camel_case": int(left.islower() and right.isupper()),
        "abbr": int(left.isupper() and right.isupper()),
        "digit_seq": int(left in DIGITS and right in DIGITS),
        "pos_norm": i / n, # Нормализованная позиция
    }
    return f

def remove_spaces_and_targets(s: str) -> Tuple[str, List[int]]:
    """
    Удаляет пробелы из строки и генерирует целевые метки (где должен быть пробел).
    Возвращает строку без пробелов и список бинарных меток.
    """
    chars, y = [], []
    for ch in s:
        if ch == " ":
            if y: y[-1] = 1 # Пробел находится *после* предыдущего символа
        else:
            chars.append(ch)
            y.append(0) # По умолчанию, нет пробела после текущего символа
    if y: y[-1] = 0 
    return "".join(chars), y

def _add(pos_set: set, i: int, n: int):
    """Вспомогательная функция для добавления позиции в набор, если она валидна."""
    if 1 <= i <= n-1:
        pos_set.add(i)

def _regex_split_positions(s: str, pat: re.Pattern, group_left: int, group_right: int) -> Iterable[int]:
    """Генерирует позиции для разделения на основе совпадений регулярных выражений."""
    for m in pat.finditer(s):
        i = m.start(group_right)
        yield i

def _brand_boundaries(s: str) -> List[int]:
    """Определяет позиции, связанные с границами брендов."""
    s_low = s.lower()
    n = len(s)
    pos = set()
    for start in range(n):
        ch = s_low[start]
        if not ch.isalnum():
            continue
        for b in BRANDS_SORTED:
            if s_low.startswith(b, start):
                if start > 0 and s[start-1].isalnum():
                    _add(pos, start, n)
                end = start + len(b)
                if end < n and s[end].isdigit():
                    _add(pos, end, n)
                break 
    return sorted(pos)

def _letter_digit_boundaries(s: str) -> List[int]:
    """Определяет позиции, связанные с переходами между буквами и цифрами (и единицами измерения)."""
    pos = set()
    n = len(s)
    for m in RE_LET_DIG.finditer(s):
        _add(pos, m.start(2), n)
    for m in RE_DIG_LET.finditer(s):
        _add(pos, m.start(2), n)
    for m in RE_NUM_UNITS.finditer(s):
        _add(pos, m.start(2), n)
    return sorted(pos)

def _model_specific_boundaries(s: str) -> List[int]:
    """Определяет позиции для специфических моделей (GPU, iPhone, LG, PlayStation, Xbox)."""
    pos = set()
    n = len(s)
    for i in _regex_split_positions(s, RE_GPU, 1, 2):
        _add(pos, i, n)
    for i in _regex_split_positions(s, RE_IPHONE, 1, 2):
        _add(pos, i, n)
    for i in _regex_split_positions(s, RE_LG_NUM, 1, 2):
        _add(pos, i, n)
    for i in _regex_split_positions(s, RE_PS, 1, 2):
        _add(pos, i, n)
    for m in RE_XBOX_SERIES.finditer(s):
        _add(pos, m.start(2), n)
        if m.group(3): # Обработка опциональной третьей группы (например, Xbox Series S)
            _add(pos, m.start(3), n)
    return sorted(pos)

def _clean_punct_positions(s: str, positions: Iterable[int]) -> List[int]:
    """
    Очищает и сортирует предсказанные позиции, удаляя пробелы после пунктуации
    и предотвращая создание последовательных пробелов.
    """
    n = len(s)
    # Отфильтровываем позиции, которые выходят за пределы строки
    pos = sorted(set(p for p in positions if 1 <= p <= n-1))
    cleaned = []
    last = -10 # Инициализация для предотвращения ложного срабатывания p == last + 1 для первого элемента
    for p in pos:
        if s[p-1] in PUNCT: # Если символ *перед* потенциальным пробелом - пунктуация, удаляем пробел
            continue
        if p == last + 1: # Избегаем последовательных пробелов
            continue
        cleaned.append(p)
        last = p
    return cleaned

def apply_domain_rules(s_no_spaces: str, positions: List[int]) -> List[int]:
    """
    Применяет дополнительные доменные правила для корректировки позиций пробелов.
    """
    n = len(s_no_spaces)
    base = set(positions)

    for i in _letter_digit_boundaries(s_no_spaces):
        _add(base, i, n)

    for i in _brand_boundaries(s_no_spaces):
        _add(base, i, n)

    for i in _model_specific_boundaries(s_no_spaces):
        _add(base, i, n)

    for i in list(base):
        if 0 <= i < n and s_no_spaces[i] in PUNCT_NO_SPACE_BEFORE:
            base.discard(i)

    for i, ch in enumerate(s_no_spaces):
        if ch in PUNCT_SPACE_AFTER and i+1 < n:
            if s_no_spaces[i+1].isalnum() or s_no_spaces[i+1] in "«(\"'[":
                _add(base, i+1, n)

    for i, ch in enumerate(s_no_spaces):
        if ch in DASHES:
            if i > 0 and s_no_spaces[i-1].isalnum():
                _add(base, i, n)
            if i+1 < n and s_no_spaces[i+1].isalnum():
                _add(base, i+1, n)

    # Правило для десятичных разделителей (чтобы не было пробела после запятой в числах)
    for i in list(base): # Итерируемся по копии, так как изменяем 'base'
        if 0 <= i-1 < n and 0 <= i < n:
            if s_no_spaces[i-1].isdigit() and s_no_spaces[i] == ',' and i+1 < n and s_no_spaces[i+1].isdigit():
                base.discard(i+1)

    out = _clean_punct_positions(s_no_spaces, base)
    return sorted(out)

def predict_positions_with_pp(model: Pipeline, s0: str, thr: float = 0.5) -> Set[int]:
    if len(s0) <= 1:
        return set()
    feats = [feats_for_boundary(s0, i) for i in range(len(s0)-1)]
    proba = model.predict_proba(feats)[:, 1]
    pos = {i+1 for i, p in enumerate(proba) if p >= thr}
    pos.discard(0) # Пробел не может быть в позиции 0 (перед первым символом)
    return set(sorted(pos))

def predict_positions_with_rules(model: Pipeline, s: str, thr: float = 0.55) -> List[int]:
    s0 = s
    base_pos = predict_positions_with_pp(model, s0, thr=thr)
    pos = apply_domain_rules(s0, list(base_pos))
    return pos

def build_model() -> Pipeline:
    vec = DictVectorizer(sparse=True)
    clf = LogisticRegression(
        solver="liblinear", penalty="l2", C=1.0,
        max_iter=200, class_weight="balanced", random_state=42
    )
    return Pipeline([("vec", vec), ("lr", clf)])

def to_str_list(indices: List[int]) -> str:
    return "[" + ", ".join(str(i) for i in indices) + "]"

def make_submission(df: pd.DataFrame, model: Pipeline, thr: float = 0.55) -> pd.DataFrame:
    preds_str = []
    for s in tqdm(df["text_no_spaces"].astype(str), desc="Генерация предсказаний"):
        s0 = s
        pos = predict_positions_with_rules(model, s0, thr=thr)
        preds_str.append("[" + ", ".join(map(str, pos)) + "]")
    sub = df.copy()
    sub["predicted_positions"] = preds_str
    return sub[["id", "predicted_positions"]]