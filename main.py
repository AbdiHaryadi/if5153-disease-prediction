import os

from app import App
from io_handler import StandardIOHandler
from utils import load_doc_df, load_entities_dict

if __name__ == "__main__":
    doc_df = load_doc_df(os.environ["DATA_PATH"])
    entities = load_entities_dict(os.environ["ENTITY_PATH"])
    app = App(doc_df, entities, use_ner=False, io_handler=StandardIOHandler())
    app.start()
