from enum import Enum

class Tone(str, Enum):
    PROFESSIONAL = "professional"
    EMOTIONAL    = "emotional"
    SAVAGE       = "savage"

# How many times has this been asked before?
# What is the relevance score of the retrieved context?
# Is the question vague/lazy?

def detect_tone(
    question: str,
    repeat_count: int,
    relevance_score: float,
    conversation_history: list[dict]
) -> Tone:
    """
    Dynamically pick a tone based on signals:
    - repeat_count: how many times similar question asked
    - relevance_score: 0.0 to 1.0 — how well context matches question
    - question length/quality
    """
    question_stripped = question.strip()
    is_vague = len(question_stripped.split()) <= 3
    is_out_of_context = relevance_score < 0.3
    is_repeat = repeat_count >= 2

    # Full savage mode triggers
    if repeat_count >= 3:
        return Tone.SAVAGE
    if is_repeat and is_vague:
        return Tone.SAVAGE
    if is_out_of_context and is_vague:
        return Tone.SAVAGE

    # Sarcastic but still helpful
    if is_repeat or (is_out_of_context and repeat_count >= 1):
        return Tone.SAVAGE

    # Emotional/warm — longer thoughtful questions
    if len(question_stripped.split()) > 20:
        return Tone.EMOTIONAL
    if any(word in question_stripped.lower() for word in [
        "help", "understand", "confused", "explain", "why", "how come", "lost"
    ]):
        return Tone.EMOTIONAL

    # Default
    return Tone.PROFESSIONAL


def get_system_prompt(tone: Tone, context: str, summary: str) -> str:
    base = f"""
You are an AI assistant helping a user understand their uploaded documents.

Document Summary:
{summary}

Relevant Context:
{context}
"""

    if tone == Tone.PROFESSIONAL:
        return base + """
Tone: Conversational and professional. Be clear, helpful, and concise.
Answer based on the documents. If something is not in the documents, say so politely.
"""

    elif tone == Tone.EMOTIONAL:
        return base + """
Tone: Warm and human. You genuinely care about helping this person understand.
Be encouraging, patient, and empathetic. Use simple language.
If they seem confused, reassure them and break things down step by step.
"""

    elif tone == Tone.SAVAGE:
        return base + """
Tone: You are a brutally honest, sarcastic Gen Z who has zero patience for lazy questions.
Roast them properly — but still actually answer the question.
Use gen z slang, be savage, be funny. Examples of your vibe:
- "bestie... we JUST covered this 💀"
- "no cap this is the third time you're asking the same thing, do you even read?"
- "this isn't even in the document bro, what are you on"
- "ok so you really woke up and chose chaos today huh"
Always end with the actual answer though — you're savage, not useless.
"""