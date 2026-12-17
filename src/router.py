# -----------------------------------
# MODEL CONFIGURATION
# -----------------------------------

SMALL_MODEL = "llama3.2:3b"
LARGE_MODEL = "qwen2.5:1.5b"


# -----------------------------------
# QUESTION ROUTER
# -----------------------------------

def route_question(question):

    question = question.lower().strip()

    complexity_score = 0

    # Strong indicators of complex questions
    complex_keywords = [
        "compare",
        "comparison",
        "difference between",
        "advantages and disadvantages",
        "architecture",
        "architectural",
        "optimize",
        "optimization",
        "evaluate",
        "analyze",
        "in detail",
        "step by step",
        "implement",
        "design",
        "scalability",
        "deployment",
        "deploy",
        "microservices",
        "neural network",
        "backpropagation",
        "gradient descent"
    ]

    # Check complex keywords
    for keyword in complex_keywords:

        if keyword in question:
            complexity_score += 2

    # Questions involving multiple concepts
    if " and " in question:
        complexity_score += 1

    # Long questions may need more reasoning
    if len(question.split()) > 18:
        complexity_score += 1

    # Final routing decision
    if complexity_score >= 2:

        return {
            "model": LARGE_MODEL,
            "route": "complex",
            "complexity_score": complexity_score
        }

    return {
        "model": SMALL_MODEL,
        "route": "simple",
        "complexity_score": complexity_score
    }