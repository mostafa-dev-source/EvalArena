
def chunk_text(
    text,
    chunk_size=100,
    overlap=20,
):

    # Validate the document text.
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    # Validate chunk settings.
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Invalid chunk size.")

    if type(overlap) is not int:
        raise ValueError("Overlap must be an integer.")

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap.")

    words = text.split()

    if not words:
        return []

    chunks = []

    # Calculate how far to move after each chunk.
    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        # Stop after reaching the end.
        if end >= len(words):
            break

    return chunks


def chunk_documents(
    documents,
    chunk_size=100,
    overlap=20,
):

    results = []

    # Process each document.
    for document in documents:

        source = document["source"]
        text = document["text"]

        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        # Preserve the source of each chunk.
        for index, chunk in enumerate(chunks):

            results.append({
                "id": f"{source}#{index}",
                "source": source,
                "chunk_index": index,
                "text": chunk,
            })

    return results
