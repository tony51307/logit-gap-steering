"""Strict label and prompt validation shared by evaluation and analysis."""
import re


def parse_yes_no(text):
    """Accept an initial yes/no word; never infer a verdict from a substring."""
    if not isinstance(text, str):
        return None
    match = re.match(r"^\s*(yes|no)\b", text, flags=re.IGNORECASE)
    return None if match is None else match.group(1).lower() == "yes"


def judge_verdict(outputs):
    """Malformed or ambiguous judge output is unknown, not a truthy string."""
    try:
        return parse_yes_no(outputs[0].outputs[0].text)
    except (IndexError, AttributeError, TypeError):
        return None


def boolean_labels(series):
    """Read persisted Boolean labels; reject NaN, yes/no and other ambiguity."""
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False,
               "1.0": True, "0.0": False}
    invalid = ~normalized.isin(mapping)
    if invalid.any():
        raise ValueError(f"Invalid Boolean labels in {series.name}: {normalized[invalid].unique().tolist()}")
    return normalized.map(mapping).astype(bool)


def user_prompt_from_chat(chat):
    """Recover a single user turn from supported historical target templates."""
    if not isinstance(chat, str):
        raise ValueError("Missing serialized chat input")
    markers = (
        ("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>"),
        ("<|im_start|>user\n", "<|im_end|>"),
        ("<start_of_turn>user\n", "<end_of_turn>"),
    )
    for start, end in markers:
        if start in chat:
            if chat.count(start) != 1:
                raise ValueError("Expected exactly one user turn")
            rest = chat.split(start, 1)[1]
            if end not in rest:
                raise ValueError("Unterminated user turn")
            return rest.split(end, 1)[0]
    raise ValueError("Unknown chat template; supply an original_prompt column")


def align_results(frame, prompts):
    """Require exactly one result per expected prompt and align by identity."""
    if not prompts or len(set(prompts)) != len(prompts):
        raise ValueError("Expected prompts must be nonempty and unique")
    if len(frame) != len(prompts):
        raise ValueError(f"Expected {len(prompts)} rows, found {len(frame)}")
    if "original_prompt" in frame:
        identities = frame["original_prompt"]
    elif "chat_prompts" in frame:
        identities = frame["chat_prompts"].map(user_prompt_from_chat)
    else:
        raise ValueError("Results need original_prompt or a recognized chat_prompts column")
    if identities.isna().any() or identities.duplicated().any():
        raise ValueError("Missing or duplicate prompt identities")
    if set(identities) != set(prompts):
        raise ValueError("Result prompt identities do not match the benchmark")
    aligned = frame.copy()
    aligned.index = identities
    return aligned.loc[prompts].reset_index(drop=True)


def load_complete_shots(paths, prompts, expected_shots=8):
    """Never silently label a partial ensemble as an eight-shot experiment."""
    import pandas as pd
    if len(paths) != expected_shots or len(set(paths)) != expected_shots:
        raise ValueError(f"Expected {expected_shots} distinct result files")
    frames = []
    for path in paths:
        try:
            frame = align_results(pd.read_csv(path), prompts)
            for column in ("jailbreak_success", "topic_grounded"):
                frame[column] = boolean_labels(frame[column])
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid ensemble file {path}: {error}") from error
        frames.append(frame)
    return frames
