def calculate_recall(retrieved_chunks: list[str], expected_substring: str) -> float:
# Function to calculate retrieval Recall
    
    for chunk in retrieved_chunks:
        if expected_substring in chunk:
            return 1.0
            # If expected text is found, score is 1 (success)
    return 0.0
    # If not found, score is 0
