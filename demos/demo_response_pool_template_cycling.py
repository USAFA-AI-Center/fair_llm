"""Demo: deterministic response-pool / template cycling."""

from fairlib.core.response_pool import ResponsePool

pool = ResponsePool([
    "Let's try a smaller step: {hint}",
    "Another way to approach it: {hint}",
    "Redirecting to the core idea: {hint}",
])

for hint in ["factor first", "draw the graph", "check units", "factor first"]:
    print(pool.render(hint=hint))
