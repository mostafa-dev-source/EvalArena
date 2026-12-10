
from pathlib import Path


def load_documents(directory):

    # Convert the directory into a Path object.
    directory = Path(directory)

    # Check that the directory exists.
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    directory = directory.resolve()
    documents = []
    total_bytes = 0

    # Find all text files recursively.
    for file_path in sorted(directory.rglob("*.txt")):
        if file_path.is_symlink() or not file_path.resolve().is_relative_to(directory):
            raise ValueError("Document is outside the indexed directory")
        if not file_path.is_file():
            continue
        # Bound reads before passing document text to embedding or generation.
        with file_path.open("rb") as document:
            raw = document.read(1024 * 1024 + 1)
        total_bytes += len(raw)
        if len(raw) > 1024 * 1024 or total_bytes > 20 * 1024 * 1024:
            raise ValueError("Document collection exceeds indexing limits")

        # Read the document.
        content = raw.decode("utf-8").strip()

        # Ignore empty documents.
        if not content:
            continue

        # Store the content and source.
        documents.append({
            "source": file_path.relative_to(
                directory
            ).as_posix(),
            "text": content,
        })

    return documents
