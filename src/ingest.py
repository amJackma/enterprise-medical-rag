import pandas as pd


class DataIngestor:
    def __init__(self, hf_path: str):
        """
        hf_path example:
        hf://datasets/lavita/ChatDoctor-HealthCareMagic-100k/data/train-00000-of-00001-5e7cb295b9cff0bf.parquet
        """
        self.hf_path = hf_path

    def load_data(self, max_rows: int = None):
        """
        Load dataset from HuggingFace or local parquet.
        Optionally limit number of rows for faster development.
        """
        try:
            df = pd.read_parquet(self.hf_path)

            if max_rows is not None:
                df = df.head(max_rows)

            return df

        except Exception as e:
            raise RuntimeError(f"Failed to load dataset: {e}")


    def prepare_documents(self, df: pd.DataFrame) -> list[str]:
        """
        Convert dataset into documents for embedding.
        Automatically detects relevant text columns.
        """

        # Print columns once for debugging (optional remove later)
        # print(df.columns)

        if "question" in df.columns and "answer" in df.columns:
            documents = [
                f"Question: {row['question']}\nAnswer: {row['answer']}"
                for _, row in df.iterrows()
            ]
        else:
            # Fallback: combine all text-like columns
            text_columns = df.select_dtypes(include="object").columns
            documents = [
                " ".join(str(row[col]) for col in text_columns)
                for _, row in df.iterrows()
            ]

        return documents
