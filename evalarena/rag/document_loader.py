
from pathlib import Path


def load_documents(directory):

    # Convert the directory into a Path object.
    directory = Path(directory)

    # Check that the directory exists.
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    documents = []

    # Find all text files recursively.
    for file_path in sorted(directory.rglob("*.txt")):

        # Read the document.
        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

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
