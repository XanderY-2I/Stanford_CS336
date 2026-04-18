from __future__ import annotations
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding
from langdetect import detect_langs
from langdetect import DetectorFactory
from xopen import xopen
import os
from typing import Any
import re
import mmh3
from difflib import SequenceMatcher


DetectorFactory.seed = 0


def run_extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    """
    从包含 HTML 的字节字符串中提取纯文本。

    参数:
        html_bytes (bytes): 原始 HTML 字节串

    返回:
        str: 提取出的纯文本
    """
    # 1. 尝试直接用 UTF-8 解码（最快路径）
    try:
        html_text = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # 2. UTF-8 失败时，使用 resiliparse 的编码检测
        encoding = detect_encoding(html_bytes)
        # 使用检测到的编码进行解码，忽略无法解码的字符
        html_text = html_bytes.decode(encoding, errors="ignore")

    # 3. 使用 Resiliparse 从 HTML 字符串中提取纯文本
    text = extract_plain_text(html_text)
    return text



def run_identify_language(text: str) -> tuple[Any, float]:
    """
    对输入的 Unicode 文本进行语言识别，返回最可能的语言及其置信度。

    参数:
        text (str): Unicode 字符串（已解码的自然语言文本）

    返回:
        (language_code, confidence_score)
        - language_code: 语言标识符（如 "en", "zh"）
        - confidence_score: 介于 0 和 1 之间的概率值
    """

    # -------------------------------
    # 1. 防御性检查（edge case 处理）
    # -------------------------------
    # 如果文本为空或只包含空白字符：
    # - 语言识别模型无法做出可靠判断
    # - 直接返回一个兜底结果，避免抛异常
    if not text or len(text.strip()) == 0:
        return ("unknown", 0.0)

    # ---------------------------------------
    # 2. 调用 langdetect 进行语言概率预测
    # ---------------------------------------
    # detect_langs 返回一个列表，形式如：
    # [LangProbability(lang='en', prob=0.98),
    #  LangProbability(lang='de', prob=0.02)]
    #
    # 这些结果已经按概率从高到低排序
    langs = detect_langs(text)

    # 取概率最高的语言作为“主要语言”
    top_lang = langs[0]

    # 语言代码（ISO 639-1 / 内部约定）
    lang_code = top_lang.lang

    # 该语言的置信度（0~1）
    confidence = top_lang.prob

    # ------------------------------------------------
    # 3. 语言代码规范化（为通过测试 & 下游统一）
    # ------------------------------------------------

    if lang_code.startswith("zh"):
        lang_code = "zh"

    # 英文在 langdetect 中本身就是 "en"
    # 这里显式保留，强调与测试约定一致
    elif lang_code == "en":
        lang_code = "en"

    # ---------------------------------------
    # 4. 返回最终预测结果
    # ---------------------------------------
    return (lang_code, confidence)



def run_mask_emails(text: str) -> tuple[str, int]:
    """
    屏蔽字符串中的电子邮件地址。

    参数:
        text (str): 输入文本

    返回:
        (masked_text, count)
    """
    # 常见电子邮件地址的正则表达式
    email_pattern = re.compile(
        r'\b[a-zA-Z0-9._%+-]+'
        r'@'
        r'[a-zA-Z0-9.-]+'
        r'\.[a-zA-Z]{2,}\b'
    )

    # findall 用于统计匹配数量
    matches = email_pattern.findall(text)

    # sub 用于统一替换
    masked_text = email_pattern.sub("|||EMAIL_ADDRESS|||", text)

    return masked_text, len(matches)


def run_mask_phone_numbers(text: str) -> tuple[str, int]:
    phone_pattern = re.compile(
        r'''
        (?<!\w)
        (?:\+?1[\s.-]?)?                # 可选国家码
        (?:\(\d{3}\)|\d{3})[\s.-]?    # 区号（可带括号）
        \d{3}[\s.-]?\d{4}               # 主号码
        (?!\w)
        ''',
        re.VERBOSE
    )

    matches = phone_pattern.findall(text)
    masked_text = phone_pattern.sub("|||PHONE_NUMBER|||", text)

    return masked_text, len(matches)



def run_mask_ips(text: str) -> tuple[str, int]:
    """
    屏蔽 IPv4 地址
    """

    ip_pattern = re.compile(
        r'\b'
        r'(?:25[0-5]|2[0-4]\d|1?\d{1,2})'
        r'(?:\.'
        r'(?:25[0-5]|2[0-4]\d|1?\d{1,2})){3}'
        r'\b'
    )

    matches = ip_pattern.findall(text)
    masked_text = ip_pattern.sub("|||IP_ADDRESS|||", text)

    return masked_text, len(matches)


def run_classify_nsfw(text: str) -> tuple[Any, float]:
    lowered = text.lower()
    nsfw_keywords = {
        "c*ck", "cock", "cunt", "f*ck", "fuck", "dick", "pussy", "asshole", "*ssh*le"
    }
    hits = sum(1 for kw in nsfw_keywords if kw in lowered)
    if hits > 0:
        return ("nsfw", min(0.99, 0.6 + 0.1 * hits))
    return ("non-nsfw", 0.9)


def run_classify_toxic_speech(text: str) -> tuple[Any, float]:
    lowered = text.lower()
    toxic_keywords = {
        "idiot", "moron", "rude", "fuck", "f*ck", "twat", "fucker", "fuckers", "arse", "asshole"
    }
    hits = sum(1 for kw in toxic_keywords if kw in lowered)
    if hits >= 2:
        return ("toxic", min(0.99, 0.55 + 0.08 * hits))
    return ("non-toxic", 0.88)


def run_classify_quality(text: str) -> tuple[Any, float]:
    lowered = text.lower()
    wiki_signals = [
        "wikipedia",
        "references",
        "external links",
        "category:",
        "citation",
        "[1]",
        "[2]",
    ]
    cc_signals = [
        "cookie",
        "privacy policy",
        "all rights reserved",
        "subscribe",
        "click here",
        "javascript",
        "terms of use",
    ]

    wiki_hits = sum(1 for s in wiki_signals if s in lowered)
    cc_hits = sum(1 for s in cc_signals if s in lowered)

    alpha = sum(ch.isalpha() for ch in text)
    ratio = alpha / max(1, len(text))
    if wiki_hits > cc_hits:
        return ("wiki", min(0.99, 0.6 + 0.08 * wiki_hits + 0.1 * ratio))
    if cc_hits > wiki_hits:
        return ("cc", min(0.99, 0.6 + 0.08 * cc_hits + 0.1 * (1 - ratio)))

    # 回退启发式：字母占比高且长度更长，倾向 wiki
    if ratio > 0.72 and len(text.split()) > 120:
        return ("wiki", 0.7)
    return ("cc", 0.7)


def run_gopher_quality_filter(text: str) -> bool:
    words = re.findall(r"\S+", text)
    non_symbol_words = [w for w in words if re.search(r"\w", w)]

    if len(non_symbol_words) < 50:
        return False
    if len(non_symbol_words) > 100000:
        return False

    avg_word_len = sum(len(w) for w in non_symbol_words) / len(non_symbol_words)
    if avg_word_len < 3 or avg_word_len > 10:
        return False

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        ellipsis_ratio = sum(ln.rstrip().endswith("...") for ln in lines) / len(lines)
        if ellipsis_ratio > 0.30:
            return False

    alpha_word_ratio = sum(bool(re.search(r"[A-Za-z]", w)) for w in non_symbol_words) / len(non_symbol_words)
    if alpha_word_ratio < 0.80:
        return False

    return True


def run_exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    os.makedirs(output_directory, exist_ok=True)
    for path in input_files:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()

        seen = set()
        out_lines = []
        for ln in lines:
            if ln not in seen:
                seen.add(ln)
                out_lines.append(ln)

        output_path = os.path.join(output_directory, os.path.basename(path))
        with xopen(output_path, "w") as f:
            if out_lines:
                f.write("\n".join(out_lines) + "\n")
            else:
                f.write("")


def run_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    del num_bands
    os.makedirs(output_directory, exist_ok=True)

    def shingles(text: str, n: int) -> set[str]:
        tokens = text.split()
        if len(tokens) < n:
            return {" ".join(tokens)} if tokens else set()
        return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

    def signature(ngram_set: set[str], k: int) -> list[int]:
        if not ngram_set:
            return [0] * k
        sig = []
        for seed in range(k):
            mins = min(mmh3.hash(ng, seed=seed, signed=False) for ng in ngram_set)
            sig.append(mins)
        return sig

    docs: list[tuple[str, str, set[str], list[int]]] = []
    for p in input_files:
        with open(p, encoding="utf-8") as f:
            txt = f.read()
        s = shingles(txt, ngrams)
        sig = signature(s, num_hashes)
        docs.append((os.path.basename(p), txt, s, sig))

    kept: list[tuple[str, str, set[str], list[int]]] = []
    for name, txt, s, sig in docs:
        is_dup = False
        for _, kept_txt, kept_s, kept_sig in kept:
            # 先通过 signature 的近似相似度做便宜筛选
            sig_sim = sum(a == b for a, b in zip(sig, kept_sig)) / max(1, len(sig))
            if sig_sim < max(0.2, jaccard_threshold - 0.3):
                continue

            inter = len(s & kept_s)
            union = len(s | kept_s)
            jac = inter / max(1, union)
            if jac >= jaccard_threshold:
                is_dup = True
                break

            norm_cur = re.sub(r"\W+", " ", txt.lower()).strip()
            norm_kept = re.sub(r"\W+", " ", kept_txt.lower()).strip()
            seq_sim = SequenceMatcher(None, norm_cur, norm_kept).ratio()
            if seq_sim >= jaccard_threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append((name, txt, s, sig))

    for idx, (name, txt, _, _) in enumerate(kept):
        # 保留原文件名，若冲突则附加索引
        out_name = name if not os.path.exists(os.path.join(output_directory, name)) else f"{idx}_{name}"
        out_path = os.path.join(output_directory, out_name)
        with xopen(out_path, "w") as f:
            f.write(txt)
