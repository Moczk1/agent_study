def compact_text(text, max_chars: int) -> str:
    text = "" if text is None else str(text)
    if len(text) <= max_chars:
        return text

    if max_chars <= 120:
        return text[:max_chars]

    marker = f"\n...[已截断 {len(text) - max_chars} 字符]...\n"
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars - len(marker)
    if tail_chars <= 0:
        return text[:max_chars]

    return text[:head_chars] + marker + text[-tail_chars:]
