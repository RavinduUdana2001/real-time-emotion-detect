def suggestion_for(label: str, conf: float) -> str:
    # Simple, thesis-aligned examples. Tune for your use case.
    # You can also branch by confidence.
    if label == "Happy":
        return "Good engagement—keep momentum with interactive tasks."
    if label == "Neutral":
        return "Consider a brief check-in to maintain attention."
    if label == "Sad":
        return "Offer supportive feedback or a short break."
    if label == "Angry":
        return "De-escalate with calm tone and clear instructions."
    if label == "Fear":
        return "Provide reassurance and clarify expectations."
    if label == "Surprise":
        return "Reinforce key points while attention is high."
    # 'Disgust' or others
    return "Acknowledge discomfort and adjust context or pacing."
