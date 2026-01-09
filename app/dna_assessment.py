# app/dna_assessment.py

def run_dna_quality_assessment(input_text: str, llm):
    """
    Phase-2 DNA Quality Assessment
    Ollama-compatible version
    """
    prompt = f"""
    You are a DNA quality assessment expert.

    Analyze the following content and return:
    - Clarity score (1–10)
    - Scientific rigor (1–10)
    - Gaps
    - Suggestions

    Content:
    {input_text}
    """

    return llm.invoke(prompt)
