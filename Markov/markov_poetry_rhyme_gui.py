
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    from PyQt5.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )
    PYQT_AVAILABLE = True
except Exception:
    QApplication = object
    QComboBox = object
    QFileDialog = object
    QGridLayout = object
    QHBoxLayout = object
    QLabel = object
    QLineEdit = object
    QMainWindow = object
    QMessageBox = object
    QPushButton = object
    QPlainTextEdit = object
    QSpinBox = object
    QVBoxLayout = object
    QWidget = object
    PYQT_AVAILABLE = False


START = "<s>"
END = "</s>"
VOWELS = "аеёиоуыэюяAEIOUYaeiouyАЕЁИОУЫЭЮЯ"

RU_STOPWORDS = {
    "и","в","во","не","что","он","на","я","с","со","как","а","то","все","она","так","его","но","да",
    "ты","к","у","же","вы","за","бы","по","ее","мне","было","вот","от","меня","еще","нет","о","из",
    "ему","теперь","когда","даже","ну","вдруг","ли","если","уже","или","ни","быть","был","него","до",
    "вас","нибудь","опять","уж","вам","ведь","там","потом","себя","ничего","ей","может","они","тут",
    "где","есть","надо","ней","для","мы","тебя","их","чем","была","сам","чтоб","без","будто","чего",
    "раз","тоже","себе","под","будет","ж","тогда","кто","этот","того","потому","этого","какой","совсем",
    "ним","здесь","этом","один","почти","мой","тем","чтобы","нее","сейчас","были","куда","зачем","всех",
    "можно","при","наконец","два","об","другой","хоть","после","над","больше","тот","через","эти","нас",
    "про","них","какая","много","разве","три","эту","моя","впрочем","хорошо","свою","этой","перед","иногда",
    "лучше","чуть","том","нельзя","такой","им","более","всегда","конечно","всю","между"
}


def clean_word(word: str) -> str:
    return re.sub(r"[^а-яА-ЯёЁa-zA-Z-]", "", word).strip("-").lower()


def tokenize_line(text: str) -> List[str]:
    tokens = re.findall(r"[а-яА-ЯёЁa-zA-Z-]+", text.lower())
    return [t.strip("-") for t in tokens if t.strip("-")]


def count_syllables_word(word: str) -> int:
    return sum(ch in VOWELS for ch in word)


def count_syllables(words: Iterable[str]) -> int:
    return sum(count_syllables_word(w) for w in words)


def rhyme_key(word: str) -> str:
    """
    Упрощенный ключ рифмы.
    Для демонстрационного генератора берем последние 2 буквы:
    это слабее фонетической рифмовки, но на русских поэтических корпусах
    работает удивительно устойчиво и дает много пригодных рифмовых групп.
    """
    w = clean_word(word).replace("ё", "е").replace("ь", "").replace("ъ", "")
    if not w:
        return ""
    return w[-2:] if len(w) >= 2 else w


def nice_capitalize(line: str) -> str:
    line = line.strip()
    if not line:
        return line
    return line[0].upper() + line[1:]


def weighted_choice(items: List[Tuple[str, float]], rng: random.Random) -> str:
    total = sum(max(0.0, w) for _, w in items)
    if total <= 0:
        return rng.choice([item for item, _ in items])
    r = rng.random() * total
    acc = 0.0
    for item, weight in items:
        acc += max(0.0, weight)
        if acc >= r:
            return item
    return items[-1][0]


@dataclass
class GeneratedLine:
    tokens: List[str]
    score: float
    end_word: str
    rhyme: str


class PoetryMarkovModel:
    """
    Поэтический генератор на цепях Маркова.

    Идея:
    1) Учим обычные forward-цепи по строкам.
    2) Учим reverse-цепи по тем же строкам, но в обратном порядке слов.
    3) Для рифмы заранее выбираем последнее слово строки из рифмовой группы.
    4) Затем генерируем строку СПРАВА НАЛЕВО обратной цепью Маркова.
    5) Для "смысла" добавляем мягкую эвристику:
       - единая тема строфы (опорные слова),
       - окно совместной встречаемости слов,
       - штраф за повторы,
       - длина строки в слогах/словах,
       - проверка правдоподобия прямой цепью.
    """

    def __init__(self) -> None:
        self.max_order = 2
        self.forward: Dict[int, Dict[Tuple[str, ...], Counter[str]]] = {}
        self.backward: Dict[int, Dict[Tuple[str, ...], Counter[str]]] = {}
        self.cooccur: Dict[str, Counter[str]] = defaultdict(Counter)
        self.word_freq: Counter[str] = Counter()
        self.lines_tokens: List[List[str]] = []
        self.line_set: set[Tuple[str, ...]] = set()
        self.lines_by_endword: Dict[str, List[List[str]]] = defaultdict(list)
        self.rhyme_groups: Dict[str, Counter[str]] = defaultdict(Counter)
        self._trained = False

    @property
    def trained(self) -> bool:
        return self._trained

    def train_from_text(self, text: str, max_order: int = 2) -> None:
        raw_lines = [line.strip() for line in text.splitlines()]
        lines_tokens = [tokenize_line(line) for line in raw_lines if line.strip()]
        lines_tokens = [line for line in lines_tokens if len(line) >= 3]
        if len(lines_tokens) < 20:
            raise ValueError(
                "Для устойчивой генерации нужно хотя бы 20 поэтических строк, лучше 80+."
            )

        self.max_order = max(1, int(max_order))
        self.forward = {k: defaultdict(Counter) for k in range(1, self.max_order + 1)}
        self.backward = {k: defaultdict(Counter) for k in range(1, self.max_order + 1)}
        self.cooccur = defaultdict(Counter)
        self.word_freq = Counter()
        self.lines_tokens = lines_tokens
        self.line_set = {tuple(line) for line in lines_tokens}
        self.lines_by_endword = defaultdict(list)
        self.rhyme_groups = defaultdict(Counter)

        for line in lines_tokens:
            self.word_freq.update(line)
            end_word = line[-1]
            self.lines_by_endword[end_word].append(line)

            rk = rhyme_key(end_word)
            if rk:
                self.rhyme_groups[rk][end_word] += 1


            window = 4
            for i, token in enumerate(line):
                lo = max(0, i - window)
                hi = min(len(line), i + window + 1)
                for j in range(lo, hi):
                    if i == j:
                        continue
                    self.cooccur[token][line[j]] += 1

            # Multi-order forward / backward chains.
            for k in range(1, self.max_order + 1):
                padded = [START] * k + line + [END]
                for i in range(len(padded) - k):
                    state = tuple(padded[i : i + k])
                    nxt = padded[i + k]
                    self.forward[k][state][nxt] += 1

                rev = list(reversed(line))
                padded_rev = [START] * k + rev + [END]
                for i in range(len(padded_rev) - k):
                    state = tuple(padded_rev[i : i + k])
                    nxt = padded_rev[i + k]
                    self.backward[k][state][nxt] += 1

        self._trained = True

    def corpus_stats(self) -> dict:
        good_groups = [k for k, counter in self.rhyme_groups.items() if len(counter) >= 2]
        return {
            "lines": len(self.lines_tokens),
            "vocab": len(self.word_freq),
            "rhyme_groups_2plus": len(good_groups),
            "top_rhymes": sorted(
                ((k, sum(v.values()), len(v)) for k, v in self.rhyme_groups.items()),
                key=lambda x: (-x[1], -x[2], x[0])
            )[:10],
        }

    def _transitions(
        self,
        model: Dict[int, Dict[Tuple[str, ...], Counter[str]]],
        context: List[str],
    ) -> Tuple[int, Counter[str]] | Tuple[None, None]:
        for k in range(min(self.max_order, len(context)), 0, -1):
            state = tuple(context[-k:])
            counter = model[k].get(state)
            if counter:
                return k, counter
        return None, None

    def _candidate_score(
        self,
        token: str,
        base_count: int,
        line_rev: List[str],
        theme_words: List[str],
        target_syllables: int,
        min_words: int,
        max_words: int,
    ) -> float:
        current_syllables = count_syllables(line_rev)
        score = float(base_count)
        anchors = set(theme_words)
        anchors.update(line_rev[-4:])

        if token == END:
            if len(line_rev) < min_words:
                return 0.0
            diff = abs(current_syllables - target_syllables)
            if diff <= 1:
                score *= 4.0
            elif diff <= 2:
                score *= 2.6
            elif diff <= 4:
                score *= 1.2
            else:
                score *= 0.15
            return score


        cohesion = 0
        co = self.cooccur.get(token)
        if co:
            for a in anchors:
                cohesion += co.get(a, 0)
        score *= 1.0 + 0.08 * min(cohesion, 20)


        repeats = line_rev.count(token)
        if repeats == 1:
            score *= 0.60
        elif repeats >= 2:
            score *= 0.25

        if line_rev and token == line_rev[-1]:
            score *= 0.20


        if len(token) <= 2 and len(line_rev) < max(2, min_words // 2):
            score *= 0.65

        syls = count_syllables_word(token)
        if current_syllables >= target_syllables + 1:
            if syls >= 3:
                score *= 0.75
            elif syls == 1:
                score *= 1.10

        if len(line_rev) >= max_words:
            score *= 0.35

        return score

    def _sample_next(
        self,
        counter: Counter[str],
        line_rev: List[str],
        theme_words: List[str],
        target_syllables: int,
        min_words: int,
        max_words: int,
        rng: random.Random,
        top_k: int = 8,
    ) -> str | None:
        scored = []
        for tok, c in counter.items():
            s = self._candidate_score(
                tok, c, line_rev, theme_words, target_syllables, min_words, max_words
            )
            if s > 0:
                scored.append((tok, s))
        if not scored:
            return None
        scored.sort(key=lambda x: x[1], reverse=True)
        return weighted_choice(scored[:top_k], rng)

    def _forward_plausibility(self, tokens: List[str]) -> float:
        seq = [START] * self.max_order + tokens + [END]
        total = 0.0
        steps = 0
        for i in range(self.max_order, len(seq)):
            target = seq[i]
            context = seq[:i]
            _, counter = self._transitions(self.forward, context)
            if not counter:
                total -= 6.0
                steps += 1
                continue

            denom = sum(counter.values())
            prob = (counter.get(target, 0) + 0.5) / (denom + 0.5 * (len(counter) + 1))
            total += math.log(prob)
            steps += 1
        return total / max(1, steps)

    def _line_quality(
        self,
        tokens: List[str],
        target_syllables: int,
        min_words: int,
        max_words: int,
        theme_words: List[str],
    ) -> float:
        if not tokens:
            return -1e9

        syl = count_syllables(tokens)
        diff = abs(syl - target_syllables)
        repetitions = sum(c - 1 for c in Counter(tokens).values() if c > 1)
        start_penalty = 0.0
        if tokens[0] in RU_STOPWORDS:
            start_penalty += 1.2
        if len(tokens) < min_words or len(tokens) > max_words:
            start_penalty += 1.5

        theme_bonus = 0.0
        if theme_words:
            for tok in tokens:
                co = self.cooccur.get(tok)
                if not co:
                    continue
                for tw in theme_words:
                    theme_bonus += min(2.5, co.get(tw, 0) * 0.08)

        corpus_copy_penalty = 2.5 if tuple(tokens) in self.line_set else 0.0

        return (
            9.0 * self._forward_plausibility(tokens)
            + theme_bonus
            - 1.1 * diff
            - 1.6 * repetitions
            - start_penalty
            - corpus_copy_penalty
        )

    def pick_theme_words(self, theme_text: str = "", seed_end_words: List[str] | None = None) -> List[str]:
        manual = [w for w in tokenize_line(theme_text) if w not in RU_STOPWORDS]
        if manual:
            return manual[:5]

        candidate_line = None
        if seed_end_words:
            for ew in seed_end_words:
                lines = self.lines_by_endword.get(ew)
                if lines:
                    candidate_line = random.choice(lines)
                    break
        if candidate_line is None:
            candidate_line = random.choice(self.lines_tokens)

        words = [w for w in candidate_line if w not in RU_STOPWORDS and len(w) >= 4]
        if not words:
            words = [w for w, _ in self.word_freq.most_common(20) if w not in RU_STOPWORDS and len(w) >= 4]

        result: List[str] = []
        for w in words:
            if w not in result:
                result.append(w)
            if len(result) >= 4:
                break
        return result

    def _weighted_group_choice(
        self,
        eligible: List[Tuple[str, Counter[str]]],
        rng: random.Random,
    ) -> Tuple[str, Counter[str]]:
        weighted_items = []
        for key, counter in eligible:
            uniq = len(counter)
            total = sum(counter.values())
            weight = uniq * 2 + total
            weighted_items.append(((key, counter), float(weight)))

        total = sum(w for _, w in weighted_items)
        r = rng.random() * total
        acc = 0.0
        for item, weight in weighted_items:
            acc += weight
            if acc >= r:
                return item
        return weighted_items[-1][0]

    def _pick_distinct_end_words(
        self,
        counter: Counter[str],
        need: int,
        rng: random.Random,
    ) -> List[str]:
        pool = list(counter.items())
        chosen = []

        available = pool[:]
        while available and len(chosen) < need:
            total = sum(c for _, c in available)
            r = rng.random() * total
            acc = 0
            for idx, (word, c) in enumerate(available):
                acc += c
                if acc >= r:
                    chosen.append(word)
                    available.pop(idx)
                    break

        while len(chosen) < need:
            chosen.append(rng.choice(list(counter.keys())))

        return chosen

    def pick_rhyme_plan(self, scheme: str, rng: random.Random | None = None) -> Tuple[List[str], List[str]]:
        if not self.trained:
            raise RuntimeError("Модель не обучена.")

        rng = rng or random.Random()
        scheme = re.sub(r"[^A-ZА-Я]", "", scheme.upper())
        scheme = scheme.replace("А", "A").replace("В", "B")
        if not scheme:
            scheme = "ABAB"

        letter_counts = Counter(scheme)
        eligible = []
        for rk, counter in self.rhyme_groups.items():
            if len(counter) >= 2:
                eligible.append((rk, counter))

        if not eligible:
            raise RuntimeError(
                "В корпусе не нашлось рифмовых групп. Нужен стихотворный корпус, а не проза."
            )

        chosen_groups: Dict[str, Tuple[str, Counter[str]]] = {}
        used_keys = set()

        for letter, need in sorted(letter_counts.items(), key=lambda x: (-x[1], x[0])):
            pool = [(k, c) for k, c in eligible if k not in used_keys and len(c) >= need]
            if not pool:
                pool = [(k, c) for k, c in eligible if len(c) >= need]
            if not pool:
                pool = eligible

            gk, gc = self._weighted_group_choice(pool, rng)
            chosen_groups[letter] = (gk, gc)
            used_keys.add(gk)

        per_letter_words = {}
        for letter in letter_counts:
            gk, gc = chosen_groups[letter]
            per_letter_words[letter] = self._pick_distinct_end_words(gc, letter_counts[letter], rng)

        usage = Counter()
        end_words = []
        rhyme_keys = []
        for letter in scheme:
            idx = usage[letter]
            usage[letter] += 1
            end_words.append(per_letter_words[letter][idx])
            rhyme_keys.append(chosen_groups[letter][0])

        return end_words, rhyme_keys

    def generate_line_with_end(
        self,
        end_word: str,
        rhyme: str,
        theme_words: List[str],
        target_syllables: int = 10,
        min_words: int = 5,
        max_words: int = 9,
        attempts: int = 30,
        rng: random.Random | None = None,
    ) -> GeneratedLine:
        if not self.trained:
            raise RuntimeError("Модель не обучена.")

        rng = rng or random.Random()
        best: GeneratedLine | None = None

        for _ in range(max(1, attempts)):
            line_rev = [clean_word(end_word)]
            if not line_rev[0]:
                continue

            success = False

            for _step in range(max_words + 8):
                context = [START] * self.max_order + line_rev
                _, counter = self._transitions(self.backward, context)
                if not counter:
                    break

                next_tok = self._sample_next(
                    counter=counter,
                    line_rev=line_rev,
                    theme_words=theme_words,
                    target_syllables=target_syllables,
                    min_words=min_words,
                    max_words=max_words,
                    rng=rng,
                    top_k=8,
                )
                if next_tok is None:
                    break

                if next_tok == END:
                    success = True
                    break

                line_rev.append(next_tok)

                if len(line_rev) > max_words + 2 or count_syllables(line_rev) > target_syllables + 5:
                    break

            if success:
                tokens = list(reversed(line_rev))
                candidate = GeneratedLine(
                    tokens=tokens,
                    score=self._line_quality(
                        tokens=tokens,
                        target_syllables=target_syllables,
                        min_words=min_words,
                        max_words=max_words,
                        theme_words=theme_words,
                    ),
                    end_word=end_word,
                    rhyme=rhyme,
                )
                if best is None or candidate.score > best.score:
                    best = candidate

        if best is not None:
            return best


        source_lines = self.lines_by_endword.get(clean_word(end_word), [])
        if source_lines:
            tokens = list(random.choice(source_lines))
        else:
            tokens = list(random.choice(self.lines_tokens))

        return GeneratedLine(
            tokens=tokens,
            score=self._line_quality(
                tokens=tokens,
                target_syllables=target_syllables,
                min_words=min_words,
                max_words=max_words,
                theme_words=theme_words,
            ),
            end_word=end_word,
            rhyme=rhyme,
        )

    def generate_poem(
        self,
        stanzas: int = 2,
        scheme: str = "ABAB",
        target_syllables: int = 10,
        min_words: int = 5,
        max_words: int = 9,
        theme_text: str = "",
        attempts_per_line: int = 30,
        seed: int | None = None,
    ) -> Tuple[str, dict]:
        if not self.trained:
            raise RuntimeError("Сначала обучите модель.")

        rng = random.Random(seed)
        scheme = re.sub(r"[^A-ZА-Я]", "", scheme.upper())
        scheme = scheme.replace("А", "A").replace("В", "B")
        if not scheme:
            scheme = "ABAB"

        blocks = []
        meta = {"scheme": scheme, "stanzas": []}

        for _stanza_idx in range(stanzas):
            end_words, rhyme_keys = self.pick_rhyme_plan(scheme=scheme, rng=rng)
            theme_words = self.pick_theme_words(theme_text=theme_text, seed_end_words=end_words)

            stanza_lines = []
            stanza_meta = {
                "theme_words": theme_words,
                "end_words": end_words,
                "rhyme_keys": rhyme_keys,
            }

            for end_word, rk in zip(end_words, rhyme_keys):
                gen = self.generate_line_with_end(
                    end_word=end_word,
                    rhyme=rk,
                    theme_words=theme_words,
                    target_syllables=target_syllables,
                    min_words=min_words,
                    max_words=max_words,
                    attempts=attempts_per_line,
                    rng=rng,
                )
                line = " ".join(gen.tokens)
                stanza_lines.append(nice_capitalize(line))

            blocks.append("\n".join(stanza_lines))
            meta["stanzas"].append(stanza_meta)

        return "\n\n".join(blocks), meta


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Поэтический генератор на цепях Маркова (рифма + строфы)")
        self.model = PoetryMarkovModel()

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)

        file_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("TXT-корпус: одна стихотворная строка = одна строка файла")
        self.browse_btn = QPushButton("Обзор…")
        self.browse_btn.clicked.connect(self.pick_file)
        self.train_btn = QPushButton("Обучить")
        self.train_btn.clicked.connect(self.train_model)
        file_row.addWidget(QLabel("Корпус:"))
        file_row.addWidget(self.path_edit, 1)
        file_row.addWidget(self.browse_btn)
        file_row.addWidget(self.train_btn)
        layout.addLayout(file_row)

        grid = QGridLayout()

        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 4)
        self.order_spin.setValue(2)

        self.stanzas_spin = QSpinBox()
        self.stanzas_spin.setRange(1, 8)
        self.stanzas_spin.setValue(2)

        self.scheme_combo = QComboBox()
        self.scheme_combo.addItems(["ABAB", "AABB", "ABBA", "AAAA"])

        self.syllables_spin = QSpinBox()
        self.syllables_spin.setRange(6, 16)
        self.syllables_spin.setValue(10)

        self.min_words_spin = QSpinBox()
        self.min_words_spin.setRange(3, 10)
        self.min_words_spin.setValue(5)

        self.max_words_spin = QSpinBox()
        self.max_words_spin.setRange(4, 14)
        self.max_words_spin.setValue(8)

        self.attempts_spin = QSpinBox()
        self.attempts_spin.setRange(5, 200)
        self.attempts_spin.setValue(40)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(0)
        self.seed_spin.setSpecialValueText("случайно")

        self.theme_edit = QLineEdit()
        self.theme_edit.setPlaceholderText("Опорные слова темы: ночь дождь память (необязательно)")

        grid.addWidget(QLabel("Порядок цепи:"), 0, 0)
        grid.addWidget(self.order_spin, 0, 1)
        grid.addWidget(QLabel("Строф:"), 0, 2)
        grid.addWidget(self.stanzas_spin, 0, 3)
        grid.addWidget(QLabel("Схема рифмы:"), 0, 4)
        grid.addWidget(self.scheme_combo, 0, 5)

        grid.addWidget(QLabel("Цель по слогам:"), 1, 0)
        grid.addWidget(self.syllables_spin, 1, 1)
        grid.addWidget(QLabel("Мин. слов:"), 1, 2)
        grid.addWidget(self.min_words_spin, 1, 3)
        grid.addWidget(QLabel("Макс. слов:"), 1, 4)
        grid.addWidget(self.max_words_spin, 1, 5)

        grid.addWidget(QLabel("Попыток на строку:"), 2, 0)
        grid.addWidget(self.attempts_spin, 2, 1)
        grid.addWidget(QLabel("Seed:"), 2, 2)
        grid.addWidget(self.seed_spin, 2, 3)
        grid.addWidget(QLabel("Тема:"), 2, 4)
        grid.addWidget(self.theme_edit, 2, 5)

        layout.addLayout(grid)

        btn_row = QHBoxLayout()
        self.generate_btn = QPushButton("Сгенерировать стихотворение")
        self.generate_btn.clicked.connect(self.generate_poem)
        btn_row.addWidget(self.generate_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        layout.addWidget(QLabel("Выходной текст:"))
        self.output = QPlainTextEdit()
        self.output.setPlaceholderText("После обучения здесь появится стихотворение.")
        layout.addWidget(self.output, 2)

        layout.addWidget(QLabel("Логи и диагностика:"))
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box, 1)

        self.log(
            "Подсказка: лучший вход — не проза, а TXT, где каждая строка уже является стихотворной строкой."
        )

    def log(self, message: str) -> None:
        self.log_box.appendPlainText(message)

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать TXT-корпус",
            "",
            "Text files (*.txt);;All files (*.*)"
        )
        if path:
            self.path_edit.setText(path)

    def train_model(self) -> None:
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "Нет файла", "Сначала выберите TXT-корпус.")
            return

        try:
            text = Path(path).read_text(encoding="utf-8")
            self.model.train_from_text(text, max_order=self.order_spin.value())
            stats = self.model.corpus_stats()

            self.log(f"Обучение завершено: строк={stats['lines']}, словарь={stats['vocab']}")
            self.log(f"Рифмовых групп (2+ уникальных концов): {stats['rhyme_groups_2plus']}")
            if stats["top_rhymes"]:
                preview = ", ".join(
                    f"{key} ({total} концов, {uniq} уник.)"
                    for key, total, uniq in stats["top_rhymes"][:8]
                )
                self.log("Топ рифмовых хвостов: " + preview)

        except Exception as e:
            QMessageBox.critical(self, "Ошибка обучения", str(e))

    def generate_poem(self) -> None:
        if not self.model.trained:
            QMessageBox.warning(self, "Модель не обучена", "Сначала обучите модель на корпусе.")
            return

        min_words = self.min_words_spin.value()
        max_words = self.max_words_spin.value()
        if min_words >= max_words:
            QMessageBox.warning(self, "Некорректные параметры", "Мин. слов должно быть меньше макс. слов.")
            return

        seed = self.seed_spin.value()
        seed_value = None if seed == 0 else seed

        try:
            poem, meta = self.model.generate_poem(
                stanzas=self.stanzas_spin.value(),
                scheme=self.scheme_combo.currentText(),
                target_syllables=self.syllables_spin.value(),
                min_words=min_words,
                max_words=max_words,
                theme_text=self.theme_edit.text().strip(),
                attempts_per_line=self.attempts_spin.value(),
                seed=seed_value,
            )

            self.output.setPlainText(poem)
            self.log("Сгенерировано.")
            for idx, stanza_meta in enumerate(meta["stanzas"], start=1):
                self.log(
                    f"Строфа {idx}: тема={', '.join(stanza_meta['theme_words'])} | "
                    f"концы строк={', '.join(stanza_meta['end_words'])}"
                )

        except Exception as e:
            QMessageBox.critical(self, "Ошибка генерации", str(e))


if __name__ == "__main__":
    if not PYQT_AVAILABLE:
        raise SystemExit("PyQt5 не установлен. Установите его командой: pip install PyQt5")

    app = QApplication([])
    window = MainWindow()
    window.resize(1100, 820)
    window.show()
    app.exec()
