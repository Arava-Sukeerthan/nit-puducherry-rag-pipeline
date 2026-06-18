from pathlib import Path
from typing import List, Any
import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    JSONLoader,
    Docx2txtLoader
)

from langchain_community.document_loaders.excel import (
    UnstructuredExcelLoader
)

def load_all_documents(data_dir: str) -> List[Any]:

    data_path = Path(data_dir).resolve()

    documents = []

    file_loaders = {

        "*.pdf": PyPDFLoader,
        "*.txt": TextLoader,
        "*.csv": CSVLoader,
        "*.docx": Docx2txtLoader,
        "*.xlsx": UnstructuredExcelLoader

    }

    for pattern, loader_class in file_loaders.items():

        files = list(data_path.glob(f"**/{pattern}"))

        print(f"\nFound {len(files)} files for {pattern}")

        for file in files:

            try:

                print(f"Loading: {file.name}")

                loader = loader_class(str(file))

                docs = loader.load()

                documents.extend(docs)

            except Exception as e:

                print(f"Error loading {file}: {e}")

    # JSON Handling
    json_files = list(data_path.glob("**/*.json"))

    for json_file in json_files:

        try:

            print(f"Loading JSON: {json_file.name}")

            loader = JSONLoader(

                file_path=str(json_file),
                jq_schema=".[]",
                text_content=False

            )

            docs = loader.load()

            documents.extend(docs)

        except Exception as e:

            print(f"Error loading JSON {json_file}: {e}")

    print(f"\nTotal Documents Loaded: {len(documents)}")

    return documents


if __name__ == "__main__":

    docs = load_all_documents("../data")

    print("\nSample Document:\n")

    print(docs[0])